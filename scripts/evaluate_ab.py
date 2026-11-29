"""Compare the base Sauti model with a fine-tuned checkpoint, with numbers.

    python scripts/evaluate_ab.py \
        --base  msingiai/sauti-tts-sm \
        --tuned ckpts/kenyan_voices_char/model_winner.pt \
        --prompts configs/sheng_prompts.txt \
        --ref   data/kenyan_voices/refs/speaker_1.wav \
        --ref-text "Wakati wa asubuhi jua huonekana..." \
        --out   reports/ab_report.md

Outputs
-------
reports/ab_report.md      readable table + verdict, paste this into a model card
reports/ab_report.json    machine readable
reports/audio/base/*.wav   every generated clip, for listening
reports/audio/tuned/*.wav

Metrics
-------
WER / CER  whisper transcribes the generated audio, compare against the prompt
SPK-SIM    ECAPA-TDNN cosine similarity against the reference clip (voice drift)
UTMOS      neural MOS proxy (quality)
RTF        wall seconds / audio seconds (deployability)

Both models use the same text, reference clip, seed and solver steps, so every
difference you hear or measure comes from the fine-tune.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))


# ----------------------------------------------------------------- metrics --
def load_asr(name: str, device: str):
    import torch
    from transformers import pipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    return pipeline(
        "automatic-speech-recognition",
        model=name,
        device=0 if device == "cuda" else -1,
        torch_dtype=dtype,
        chunk_length_s=30,
    )


def transcribe_batch(asr, wavs: list[np.ndarray], sr: int) -> list[str]:
    if asr is None:
        return ["" for _ in wavs]
    out = []
    for w in wavs:
        try:
            res = asr({"raw": w.astype(np.float32), "sampling_rate": sr}, generate_kwargs={"language": "sw"})
            out.append((res.get("text") or "").strip())
        except TypeError:
            res = asr({"raw": w.astype(np.float32), "sampling_rate": sr})
            out.append((res.get("text") or "").strip())
    return out


def text_scores(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps) if h]
    if not pairs:
        return float("nan"), float("nan")
    tr = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
            jiwer.RemovePunctuation(),
        ]
    )
    r = [tr(x[0]) for x in pairs]
    h = [tr(x[1]) for x in pairs]
    return float(jiwer.wer(r, h)), float(jiwer.cer(r, h))


def load_ecapa(device: str):
    try:
        from speechbrain.inference.speaker import EncoderClassifier

        return EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="/tmp/spkrec-ecapa",
            run_opts={"device": device},
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] speaker similarity disabled: {exc}")
        return None


def embed(ecapa, wav: np.ndarray, sr: int) -> np.ndarray | None:
    if ecapa is None:
        return None
    import torch
    import torchaudio

    t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    if sr != 16_000:
        t = torchaudio.functional.resample(t, sr, 16_000)
    with torch.no_grad():
        e = ecapa.encode_batch(t).squeeze().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def load_utmos(device: str):
    try:
        import torch

        model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        return model.to(device).eval()
    except Exception as exc:  # pragma: no cover
        print(f"[warn] UTMOS disabled: {exc}")
        return None


def utmos_score(model, wav: np.ndarray, sr: int) -> float:
    if model is None:
        return float("nan")
    import torch
    import torchaudio

    t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    if sr != 16_000:
        t = torchaudio.functional.resample(t, sr, 16_000)
    with torch.no_grad():
        return float(model(t, 16_000).item())


# -------------------------------------------------------------------- main --
def read_prompts(path: str) -> list[str]:
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    if not lines:
        raise SystemExit(f"no prompts found in {path}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="msingiai/sauti-tts-sm", help="base checkpoint (Hub id or path)")
    ap.add_argument("--tuned", default="", help="fine-tuned checkpoint; omit to evaluate the base only")
    ap.add_argument("--vocab", default="", help="vocab.txt for the fine-tuned model")
    ap.add_argument("--prompts", default="configs/sheng_prompts.txt")
    ap.add_argument("--ref", required=True, help="reference clip used for every generation")
    ap.add_argument("--ref-text", default="", help="transcript of the reference clip (reads speakers.json if omitted)")
    ap.add_argument("--asr", default="openai/whisper-small")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-spk", action="store_true")
    ap.add_argument("--no-utmos", action="store_true")
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/ab_report.md")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from engine import SautiEngine

    # reference transcript
    ref_text = (args.ref_text or "").strip()
    if not ref_text:
        spk = Path(args.ref).parent / "speakers.json"
        if spk.exists():
            data = json.loads(spk.read_text(encoding="utf-8"))
            for s in data.get("speakers", []):
                if s["reference_wav"] == Path(args.ref).name:
                    ref_text = s["ref_text"]
                    break
    if not ref_text:
        raise SystemExit("Pass --ref-text (or use a refs/ folder that has speakers.json)")

    prompts = read_prompts(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]

    print("loading models ...")
    base = SautiEngine(args.base, label="base")
    tuned = SautiEngine(args.tuned, args.vocab, label="tuned") if args.tuned else None
    _ = base.model
    if tuned:
        _ = tuned.model

    device = base.device
    asr = None if args.no_asr else load_asr(args.asr, device)
    ecapa = None if args.no_spk else load_ecapa(device if device == "cuda" else "cpu")
    utmos = None if args.no_utmos else load_utmos(device)

    ref_emb = embed(ecapa, *load_ref(args.ref))

    out_dir = Path(args.out).parent
    audio_dirs = {"base": out_dir / "audio" / "base", "tuned": out_dir / "audio" / "tuned"}
    for d in audio_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, text in enumerate(prompts):
        record = {"i": i, "text": text}
        for key, eng in (("base", base), ("tuned", tuned)):
            if eng is None:
                continue
            print(f"[{i + 1}/{len(prompts)}] {key}: {text[:60]}...")
            res = eng.speak(
                text=text,
                ref_file=args.ref,
                ref_text=ref_text,
                nfe=args.nfe,
                cfg=args.cfg,
                seed=args.seed,
            )
            wav_path = audio_dirs[key] / f"{i:02d}.wav"
            wav_path.write_bytes(res.to_wav_bytes())
            hyp = transcribe_batch(asr, [res.audio], res.sample_rate)[0] if asr else ""
            emb = embed(ecapa, res.audio, res.sample_rate)
            sim = float(np.dot(ref_emb, emb)) if (ref_emb is not None and emb is not None) else float("nan")
            record[key] = {
                "hyp": hyp,
                "audio_s": round(res.seconds_audio, 2),
                "wall_s": round(res.seconds_wall, 2),
                "rtf": round(res.rtf, 3),
                "spk_sim": round(sim, 4),
                "utmos": round(utmos_score(utmos, res.audio, res.sample_rate), 3),
                "wav": str(wav_path),
            }
        rows.append(record)

    # ------------------------------------------------------------- scores --
    summary = {}
    for key in ("base", "tuned"):
        hyps = [r[key]["hyp"] for r in rows if key in r]
        if not hyps:
            continue
        refs = [r["text"] for r in rows if key in r]
        wer, cer = text_scores(refs, hyps)
        summary[key] = {
            "wer": round(wer, 4) if wer == wer else None,
            "cer": round(cer, 4) if cer == cer else None,
            "spk_sim": round(float(np.nanmean([r[key]["spk_sim"] for r in rows if key in r])), 4),
            "utmos": round(float(np.nanmean([r[key]["utmos"] for r in rows if key in r])), 3),
            "rtf": round(float(np.nanmean([r[key]["rtf"] for r in rows if key in r])), 3),
        }

    payload = {
        "when": time.strftime("%Y-%m-%d %H:%M"),
        "base": args.base,
        "tuned": args.tuned or None,
        "reference": args.ref,
        "reference_text": ref_text,
        "settings": {"nfe": args.nfe, "cfg": args.cfg, "seed": args.seed},
        "asr_judge": None if args.no_asr else args.asr,
        "summary": summary,
        "rows": rows,
    }
    json_path = Path(args.out).with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # --------------------------------------------------------------- write --
    md = []
    md.append("# Sauti · base vs fine-tuned\n")
    md.append(f"Generated {payload['when']} · judge: `{payload['asr_judge']}` · "
              f"nfe {args.nfe} · cfg {args.cfg} · seed {args.seed}\n")
    md.append(f"- base: `{args.base}`")
    if args.tuned:
        md.append(f"- fine-tuned: `{args.tuned}`")
    md.append(f"- reference: `{args.ref}`")
    md.append(f"- prompts: `{args.prompts}` ({len(prompts)})\n")

    md.append("## Summary\n")
    md.append("| Model | CER ↓ | WER ↓ | Speaker sim ↑ | UTMOS ↑ | RTF ↓ |")
    md.append("|---|---|---|---|---|---|")
    for key, label in (("base", "base · Sauti"), ("tuned", "fine-tuned · Sheng")):
        if key not in summary:
            continue
        s = summary[key]
        md.append(f"| {label} | {fmt(s['cer'])} | {fmt(s['wer'])} | {fmt(s['spk_sim'])} | "
                  f"{fmt(s['utmos'])} | {fmt(s['rtf'])} |")
    md.append("")

    verdict = verdict_text(summary)
    if verdict:
        md.append("## Verdict\n")
        md.append(verdict + "\n")

    md.append("## Per prompt\n")
    md.append("| # | Prompt | base CER | tuned CER | base sim | tuned sim |")
    md.append("|---|---|---|---|---|---|")
    for r in rows:
        b, t = r.get("base", {}), r.get("tuned", {})
        md.append(
            f"| {r['i'] + 1} | {r['text'][:48]}… | "
            f"{fmt(per_prompt_cer(r['text'], b.get('hyp', '')), 3)} | "
            f"{fmt(per_prompt_cer(r['text'], t.get('hyp', '')), 3)} | "
            f"{fmt(b.get('spk_sim'), 3)} | {fmt(t.get('spk_sim'), 3)} |"
        )
    md.append("")

    if not args.no_asr:
        md.append("## Transcripts\n")
        for r in rows:
            md.append(f"**{r['i'] + 1}. {r['text']}**\n")
            for key, label in (("base", "base"), ("tuned", "tuned")):
                if key in r:
                    md.append(f"- *{label}*: {r[key]['hyp'] or '—'}")
            md.append("")

    md.append("## Audio\n")
    md.append(f"Listen: `{audio_dirs['base']}` and `{audio_dirs['tuned']}`\n")
    md.append("Same text, same reference clip, same seed. Any difference is the fine-tune.\n")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote {args.out}")
    print(f"wrote {json_path}")
    for key, s in summary.items():
        print(f"  {key:6s} CER={s['cer']} WER={s['wer']} sim={s['spk_sim']} utmos={s['utmos']} rtf={s['rtf']}")


def load_ref(path: str):
    import soundfile as sf

    arr, sr = sf.read(path, dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def per_prompt_cer(ref: str, hyp: str) -> float:
    if not hyp:
        return float("nan")
    import jiwer

    try:
        return float(jiwer.cer(ref.lower(), hyp.lower()))
    except Exception:
        return float("nan")


def fmt(v, nd=4):
    if v is None:
        return "—"
    try:
        if v != v:  # NaN
            return "—"
    except Exception:
        pass
    return f"{v:.{nd}f}"


def verdict_text(summary: dict) -> str:
    if "tuned" not in summary or "base" not in summary:
        return ""
    b, t = summary["base"], summary["tuned"]
    lines = []
    if b["cer"] and t["cer"]:
        delta = (b["cer"] - t["cer"]) / b["cer"] * 100
        if delta > 5:
            lines.append(f"- **Intelligibility improved**: CER {fmt(b['cer'])} → {fmt(t['cer'])} ({delta:+.1f}%).")
        elif delta < -5:
            lines.append(f"- **Intelligibility got worse**: CER {fmt(b['cer'])} → {fmt(t['cer'])} ({delta:+.1f}%). "
                         "Check that the checkpoint loaded, that the vocab matches, and that you are not measuring on "
                         "training transcripts.")
        else:
            lines.append(f"- **Intelligibility flat**: CER {fmt(b['cer'])} → {fmt(t['cer'])}. "
                         "The fine-tune has not moved the acoustic model far enough — more data or a slightly "
                         "higher learning rate.")
    if b["spk_sim"] and t["spk_sim"] and t["spk_sim"] == t["spk_sim"]:
        d = t["spk_sim"] - b["spk_sim"]
        if d < -0.05:
            lines.append(f"- **Speaker drift**: similarity fell {d:+.3f}. Lower the learning rate, train fewer "
                         "epochs, or keep the reference clip identical between the two runs.")
        else:
            lines.append(f"- **Voice preserved**: similarity {d:+.3f}.")
    if b["utmos"] == b["utmos"] and t["utmos"] == t["utmos"]:
        d = t["utmos"] - b["utmos"]
        lines.append(f"- **Quality**: UTMOS {d:+.2f}.")
    lines.append("- **Now listen.** Numbers decide between candidates; your ears decide whether to ship.")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
