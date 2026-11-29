"""Turn a Hugging Face audio dataset into an F5-TTS-ready Swahili/Sheng corpus.

    python scripts/prepare_kenyan_voices.py \
        --dataset lyle-mlengineer/kenyan-voices \
        --out data/kenyan_voices \
        --val-ratio 0.1

What it produces in --out:

    wavs/            24 kHz mono PCM-16, silence-trimmed, loudness-normalised
    metadata.csv     audio_file|text        (training rows only, absolute paths)
    metadata.all.csv audio_file|text        (every row, for evaluation)
    split.json       {"train": [...], "val": [...]}
    stats.json       counts, durations, what was dropped and why
    refs/            reference clips for zero-shot conditioning
    refs/speakers.json

Then run the upstream preparation step (the script does it for you with --f5-dir):

    python F5-TTS/src/f5_tts/train/datasets/prepare_csv_wavs.py \
        data/kenyan_voices/metadata.csv F5-TTS/data/kenyan_voices_char

Design notes
------------
* Clips outside 0.5 - 30.0 s are dropped. F5-TTS silently filters anything
  outside 0.3 - 30 s at load time; dropping them here keeps the numbers honest.
* Transcripts go through scripts/normalize_text.py, because unknown characters
  become token 0 (a space) and quietly destroy a word.
* Reference clips are chosen by a cleanliness heuristic rather than a speaker
  column, because this dataset has none.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_text import is_sheng, normalise  # noqa: E402

MIN_DUR = 0.5
MAX_DUR = 30.0
TARGET_SR = 24_000
PEAK = 0.95
RMS_DBFS = -20.0


@dataclass
class Clip:
    idx: int
    raw_text: str
    text: str
    duration: float
    db: float
    silence_ratio: float
    sheng: bool
    path: str


# ------------------------------------------------------------------ audio ---
def load_audio(item) -> tuple[np.ndarray, int]:
    """Decode a datasets Audio item into a float32 mono array."""
    if isinstance(item, dict) and item.get("array") is not None:
        arr = np.asarray(item["array"], dtype=np.float32)
        sr = int(item["sampling_rate"])
    else:
        import soundfile as sf

        path = item["path"] if isinstance(item, dict) else item
        arr, sr = sf.read(path, dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def resample(arr: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return arr
    try:
        import librosa

        return librosa.resample(arr, orig_sr=sr, target_sr=target, res_type="soxr_hq")
    except Exception:
        pass
    try:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(sr), int(target))
        return resample_poly(arr, target // g, sr // g).astype(np.float32)
    except Exception:
        # last resort: linear interpolation (good enough for 16k -> 24k)
        n = int(round(len(arr) * target / sr))
        return np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)


def trim_silence(arr: np.ndarray, sr: int, thresh_db: float = -45.0, pad_ms: int = 60) -> np.ndarray:
    if arr.size == 0:
        return arr
    win = max(1, int(sr * 0.02))
    frames = arr[: len(arr) // win * win].reshape(-1, win)
    if frames.size == 0:
        return arr
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    keep = np.where(db > thresh_db)[0]
    if keep.size == 0:
        return arr
    start = max(0, keep[0] * win - int(sr * pad_ms / 1000))
    end = min(len(arr), (keep[-1] + 1) * win + int(sr * pad_ms / 1000))
    return arr[start:end]


def silence_ratio(arr: np.ndarray, sr: int, thresh_db: float = -45.0) -> float:
    win = max(1, int(sr * 0.02))
    frames = arr[: len(arr) // win * win].reshape(-1, win)
    if frames.size == 0:
        return 1.0
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    return float(np.mean(db <= thresh_db))


def normalise_loudness(arr: np.ndarray, sr: int, target_dbfs: float = RMS_DBFS) -> np.ndarray:
    rms = np.sqrt(np.mean(arr**2) + 1e-12)
    target = 10 ** (target_dbfs / 20)
    gain = target / max(rms, 1e-6)
    out = arr * gain
    peak = np.max(np.abs(out)) + 1e-9
    if peak > PEAK:
        out *= PEAK / peak
    return out.astype(np.float32)


def save_wav(path: Path, arr: np.ndarray, sr: int):
    import soundfile as sf

    sf.write(path, np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description="Prepare kenyan-voices for F5-TTS fine-tuning")
    ap.add_argument("--dataset", default="lyle-mlengineer/kenyan-voices")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/kenyan_voices")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="fraction held out for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-dur", type=float, default=MIN_DUR)
    ap.add_argument("--max-dur", type=float, default=MAX_DUR)
    ap.add_argument("--min-chars", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=320)
    ap.add_argument("--n-refs", type=int, default=3, help="how many reference clips to keep")
    ap.add_argument("--f5-dir", default="", help="path to a cloned F5-TTS repo; runs the upstream prep step")
    ap.add_argument("--keep-silence", action="store_true", help="do not trim leading/trailing silence")
    args = ap.parse_args()

    out = Path(args.out)
    wavs = out / "wavs"
    refs = out / "refs"
    wavs.mkdir(parents=True, exist_ok=True)
    refs.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.dataset} [{args.split}] ...")
    from datasets import Audio, load_dataset

    ds = load_dataset(args.dataset, split=args.split)
    ds = ds.cast_column("audio", Audio(decode=True))
    print(f"  {len(ds)} rows, columns: {ds.column_names}")

    clips: list[Clip] = []
    dropped = {"too_short": 0, "too_long": 0, "bad_text": 0, "decode_error": 0}

    for i, row in enumerate(ds):
        try:
            arr, sr = load_audio(row["audio"])
        except Exception as exc:
            dropped["decode_error"] += 1
            print(f"  [{i:03d}] decode error: {exc}")
            continue

        raw = (row.get("text") or "").strip()
        text = normalise(raw)
        if len(text) < args.min_chars or len(text) > args.max_chars:
            dropped["bad_text"] += 1
            continue

        arr = resample(arr, sr, TARGET_SR)
        if not args.keep_silence:
            arr = trim_silence(arr, TARGET_SR)
        dur = len(arr) / TARGET_SR
        if dur < args.min_dur:
            dropped["too_short"] += 1
            continue
        if dur > args.max_dur:
            dropped["too_long"] += 1
            continue

        arr = normalise_loudness(arr, TARGET_SR)
        name = f"kv_{i:04d}.wav"
        save_wav(wavs / name, arr, TARGET_SR)
        clips.append(
            Clip(
                idx=i,
                raw_text=raw,
                text=text,
                duration=round(dur, 3),
                db=round(float(20 * np.log10(np.sqrt(np.mean(arr**2)) + 1e-12)), 1),
                silence_ratio=round(silence_ratio(arr, TARGET_SR), 3),
                sheng=is_sheng(text),
                path=str((wavs / name).resolve()),
            )
        )

    if not clips:
        raise SystemExit("No usable clips. Loosen --min-dur/--max-dur or check the dataset.")

    # ---- split ----------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(clips))
    n_val = max(1, int(round(len(clips) * args.val_ratio))) if args.val_ratio > 0 else 0
    val_idx = set(order[:n_val].tolist())
    train = [c for i, c in enumerate(clips) if i not in val_idx]
    val = [c for i, c in enumerate(clips) if i in val_idx]

    # ---- csv ------------------------------------------------------------
    def write_csv(path: Path, rows: list[Clip]):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="|")
            w.writerow(["audio_file", "text"])
            for c in rows:
                w.writerow([c.path, c.text])

    write_csv(out / "metadata.csv", train)
    write_csv(out / "metadata.all.csv", clips + [])
    write_csv(out / "metadata.val.csv", val)
    # one csv that includes everything, for the upstream preparation step
    write_csv(out / "metadata_train_and_val.csv", clips)

    (out / "split.json").write_text(
        json.dumps(
            {
                "train": [c.path for c in train],
                "val": [c.path for c in val],
                "seed": args.seed,
                "val_ratio": args.val_ratio,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---- reference clips -------------------------------------------------
    # heuristic: 7-15 s, low silence, believable transcript length
    scored = sorted(
        clips,
        key=lambda c: (
            abs(c.duration - 11.0),          # prefer ~11 s
            c.silence_ratio,                  # then cleanliness
        ),
    )
    chosen, seen_text = [], set()
    for c in scored:
        if len(chosen) >= args.n_refs:
            break
        if not (6.0 <= c.duration <= 18.0):
            continue
        if c.text[:60] in seen_text:
            continue
        seen_text.add(c.text[:60])
        chosen.append(c)

    speakers = []
    for n, c in enumerate(chosen, start=1):
        dst = refs / f"speaker_{n}.wav"
        dst.write_bytes(Path(c.path).read_bytes())
        speakers.append(
            {
                "label": f"Speaker {n}",
                "reference_wav": dst.name,
                "ref_text": c.text,
                "source_wav": Path(c.path).name,
                "duration_s": c.duration,
                "sheng": c.sheng,
            }
        )
    (refs / "speakers.json").write_text(
        json.dumps(
            {
                "sample_rate_hz": TARGET_SR,
                "speaker_count": len(speakers),
                "note": "Reference clips for zero-shot conditioning. Generated by prepare_kenyan_voices.py.",
                "speakers": speakers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---- stats ----------------------------------------------------------
    durs = [c.duration for c in clips]
    stats = {
        "dataset": args.dataset,
        "rows_total": len(ds),
        "clips_kept": len(clips),
        "clips_dropped": dropped,
        "train": len(train),
        "val": len(val),
        "hours_total": round(sum(durs) / 3600, 3),
        "hours_train": round(sum(c.duration for c in train) / 3600, 3),
        "duration_mean_s": round(float(np.mean(durs)), 2),
        "duration_min_s": round(float(np.min(durs)), 2),
        "duration_max_s": round(float(np.max(durs)), 2),
        "sheng_clips": sum(c.sheng for c in clips),
        "target_sample_rate": TARGET_SR,
        "chars_vocab": len({ch for c in clips for ch in c.text}),
        "config": vars(args),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n--- summary ---")
    for k in ("rows_total", "clips_kept", "train", "val", "hours_total", "duration_mean_s", "sheng_clips"):
        print(f"  {k:20s} {stats[k]}")
    print(f"  dropped              {dropped}")
    print(f"  reference clips      {len(speakers)} -> {refs}")

    # ---- upstream F5-TTS preparation ------------------------------------
    if args.f5_dir:
        f5 = Path(args.f5_dir)
        if not (f5 / "src" / "f5_tts").is_dir():
            print(f"\n! {f5} does not look like an F5-TTS checkout - skipping the upstream prep step")
            return
        target = f5 / "data" / "kenyan_voices_char"
        cmd = [
            sys.executable,
            str(f5 / "src" / "f5_tts" / "train" / "datasets" / "prepare_csv_wavs.py"),
            str((out / "metadata_train_and_val.csv").resolve()),
            str(target.resolve()),
        ]
        print("\nrunning:", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(f5))
        print(f"done -> {target}")


if __name__ == "__main__":
    main()
