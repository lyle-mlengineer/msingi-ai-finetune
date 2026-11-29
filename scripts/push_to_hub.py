"""Publish a fine-tuned Sauti checkpoint: weights + a useful model card.

    python scripts/push_to_hub.py \
        --checkpoint F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
        --repo  <you>/sauti-sheng \
        --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \
        --refs  data/kenyan_voices/refs \
        --report reports/ab_report.md

    # and/or push the demo Space (uses app/app.py + app/engine.py)
    python scripts/push_to_hub.py --checkpoint ... --repo <you>/sauti-sheng --space sauti-sheng

What ends up on the Hub
-----------------------
model.safetensors   EMA weights, "ema_model." prefix stripped, mel buffers dropped
vocab.txt           the character vocabulary the checkpoint was trained with
config.json         the architecture, so nobody has to guess
speakers.json       reference voices for zero-shot conditioning
references/*.wav    the reference clips themselves
README.md           a model card with provenance, metrics and a working snippet

Every generated file is plain and inspectable. Nothing here needs a special SDK.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

MEL_BUFFER_KEYS = {
    "mel_spec.mel_stft.mel_scale.fb",
    "mel_spec.mel_stft.spectrogram.window",
    "ema_model.mel_spec.mel_stft.mel_scale.fb",
    "ema_model.mel_spec.mel_stft.spectrogram.window",
}

MODEL_CARD = """---
license: other
language:
  - sw
  - en
library_name: f5-tts
pipeline_tag: text-to-speech
base_model: msingiai/sauti-tts-sm
tags:
  - text-to-speech
  - tts
  - f5-tts
  - swahili
  - sheng
  - code-switching
  - kenya
datasets:
  - lyle-mlengineer/kenyan-voices
---

# {repo_name}

A Sheng / Swahili–English code-switching text-to-speech checkpoint, fine-tuned from
[`msingiai/sauti-tts-sm`](https://huggingface.co/msingiai/sauti-tts-sm) on
[`lyle-mlengineer/kenyan-voices`](https://huggingface.co/datasets/lyle-mlengineer/kenyan-voices).

* **Base:** Sauti TTS (F5-TTS v1 Base, DiT 337M, Vocos 24 kHz)
* **Method:** {method}
* **Steps:** {steps}
* **Created:** {when}

## What it is

Sauti already speaks Swahili well. This checkpoint nudges its accent, rhythm and
pronunciation towards **Sheng** — the Swahili/English register spoken in Nairobi
and much of urban Kenya — including hyphenated English verbs inside Swahili
sentences (*ku-charge*, *i-charge-iwe*) and English clauses inside Swahili turns.

It is a *voice-and-register shift*, not a new language model.

## Results

{metrics_table}

Read CER before WER: Swahili is agglutinative, so one wrong prefix breaks a whole
word and inflates WER. Both models used the same text, reference clip, seed and
solver steps, so the differences are attributable to the fine-tune.

## How to use

```bash
pip install "f5-tts" soundfile
```

```python
from f5_tts.api import F5TTS

tts = F5TTS(
    model="F5TTS_v1_Base",
    ckpt_file="model.safetensors",     # this repo
    vocab_file="vocab.txt",            # this repo
    device="cuda",                     # or "cpu"
)

wav, sr, _ = tts.infer(
    ref_file="references/speaker_1.wav",
    ref_text=SPEAKER_1_TRANSCRIPT,     # see speakers.json
    gen_text="Niaje, uko sawa? Mi niko poa, nimeku-miss sana.",
    nfe_step=32,
    cfg_strength=2.0,
    seed=42,
)
```

Anything the model says is conditioned on the reference clip **and its transcript**.
A wrong transcript produces noise, not speech. See `speakers.json` for three
ready-made voices with matching transcripts.

## Intended use

* Sheng and Kenyan-language TTS research.
* Voice-and-register experiments for East African speech technology.
* Benchmarks and reproducibility work around F5-TTS fine-tuning.

## Out of scope

* Impersonating a real person, or any use without the speaker's documented consent.
* Fraud, scams, or “emergency” audio of a family member.
* Biometric identification or identity claims.
* Political or journalistic audio presented as real.

## Limitations

* **Small data.** {n_clips} clips can shift an accent; they cannot cover Sheng, which
  varies by estate, age and year.
* **One-ish voice.** The dataset has no speaker metadata; treat this as a single
  voice family.
* **Sheng only.** Other Kenyan languages need their own data and their own
  evaluation set.
* Clips longer than ~30 s are outside the model's stable range; chunk text at
  sentence boundaries.
* Quality depends on reference audio quality and transcript accuracy.

## Provenance and licensing

Base checkpoint: MsingiAI Sauti (`msingiai/sauti-tts-sm`), which derives from
[F5-TTS](https://github.com/SWivid/F5-TTS) and Google WaxalNLP. Training data:
`lyle-mlengineer/kenyan-voices`. **Check the dataset and upstream licences before
redistributing or using commercially** — this card states provenance so that a
reviewer can; it does not grant rights that the upstreams do not.

## Reproduce it

The full recipe, notebook, evaluation harness and deployment live in
[`lyle-mlengineer/msingi-ai-finetune`](https://github.com/lyle-mlengineer/msingi-ai-finetune).

```bash
python scripts/prepare_kenyan_voices.py --dataset lyle-mlengineer/kenyan-voices --out data/kenyan_voices
python scripts/evaluate_ab.py --base msingiai/sauti-tts-sm --tuned <checkpoint> \\
    --prompts configs/sheng_prompts.txt --ref data/kenyan_voices/refs/speaker_1.wav
```

*Generated with the MsingiAI Sauti fine-tuning recipe.*
"""


def extract_ema_state(checkpoint: str, use_ema: bool = True) -> dict:
    """Pull a clean inference state dict out of a training checkpoint."""
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "ema_model_state_dict" in ckpt and use_ema:
        sd, kind = ckpt["ema_model_state_dict"], "ema"
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd, kind = ckpt["model_state_dict"], "raw"
    else:
        sd, kind = ckpt, "bare"

    out = {}
    for k, v in sd.items():
        if k in ("initted", "step"):
            continue
        if k in MEL_BUFFER_KEYS:
            continue
        out[k.replace("ema_model.", "")] = v
    return out, kind


def write_config(path: Path, info: dict):
    cfg = {
        "model_type": "f5_tts_dit",
        "architecture": "DiT",
        "model_cfg": {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "conv_layers": 4},
        "mel_spec_type": "vocos",
        "target_sample_rate": 24000,
        "inference_weight_file": "model.safetensors",
        "use_ema": True,
        "notes": "EMA inference weights, 'ema_model.' prefix stripped, mel buffer keys dropped. "
                 "Matches F5-TTS load_checkpoint(use_ema=True).",
    }
    cfg.update(info)
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def metrics_from_report(report: str) -> tuple[str, dict]:
    """Pull the Summary table out of reports/ab_report.md if it exists."""
    p = Path(report) if report else None
    if not p or not p.exists():
        return ("_No evaluation report attached. Run `scripts/evaluate_ab.py` and re-publish._", {})
    text = p.read_text(encoding="utf-8")
    table, summary = [], {}
    grab = False
    for line in text.splitlines():
        if line.startswith("## Summary"):
            grab = True
            continue
        if grab:
            if line.startswith("## "):
                break
            if line.strip().startswith("|"):
                table.append(line)
    if not table:
        return ("_Evaluation report had no summary table._", {})
    for line in table[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) >= 6:
            try:
                summary[cells[0]] = {
                    "cer": float(cells[1]),
                    "wer": float(cells[2]),
                    "spk_sim": float(cells[3]),
                    "utmos": float(cells[4]),
                    "rtf": float(cells[5]),
                }
            except ValueError:
                pass
    return ("\n".join(table), summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repo", required=True, help="<org-or-user>/<model-name>")
    ap.add_argument("--vocab", default="", help="vocab.txt used during training")
    ap.add_argument("--refs", default="data/kenyan_voices/refs", help="folder with speakers.json + wavs")
    ap.add_argument("--report", default="reports/ab_report.md")
    ap.add_argument("--stats", default="data/kenyan_voices/stats.json")
    ap.add_argument("--method", default="Full fine-tune of the DiT (upstream finetune_cli.py), fp16 on a T4")
    ap.add_argument("--steps", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--space", default="", help="also create/update a Gradio Space with this name")
    ap.add_argument("--dry-run", action="store_true", help="prepare the folder, upload nothing")
    args = ap.parse_args()

    import time

    from huggingface_hub import HfApi

    api = HfApi()
    staging = Path(tempfile.mkdtemp(prefix="sauti_hub_"))

    # ---- weights ---------------------------------------------------------
    print(f"reading {args.checkpoint} ...")
    sd, kind = extract_ema_state(args.checkpoint)
    n_params = sum(v.numel() for v in sd.values())
    print(f"  {len(sd)} tensors · {n_params:,} parameters · weights = {kind}")

    from safetensors.torch import save_file

    save_file(sd, str(staging / "model.safetensors"), metadata={"format": "pt"})
    print(f"  wrote model.safetensors ({kind} weights)")

    # ---- side files ------------------------------------------------------
    if args.vocab and Path(args.vocab).exists():
        shutil.copy2(args.vocab, staging / "vocab.txt")
        print("  wrote vocab.txt")
    else:
        print("  ! no vocab passed - the model will fall back to the Emilia vocab and lose tokens")

    refs = Path(args.refs)
    if refs.is_dir():
        (staging / "references").mkdir(exist_ok=True)
        for f in refs.iterdir():
            if f.is_file() and f.suffix in (".wav", ".json"):
                shutil.copy2(f, staging / ("speakers.json" if f.name == "speakers.json" else f"references/{f.name}"))
        print("  wrote speakers.json + references/")

    stats = {}
    if Path(args.stats).exists():
        stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))

    write_config(
        staging / "config.json",
        {
            "source_checkpoint": Path(args.checkpoint).name,
            "weights_kind": kind,
            "num_parameters": n_params,
            "dataset": stats.get("dataset", "lyle-mlengineer/kenyan-voices"),
            "clips_kept": stats.get("clips_kept"),
            "hours": stats.get("hours_total"),
        },
    )
    print("  wrote config.json")

    # ---- model card ------------------------------------------------------
    metrics_table, _ = metrics_from_report(args.report)
    card = MODEL_CARD.format(
        repo_name=args.repo.split("/")[-1],
        method=args.method,
        steps=args.steps or "see config.json",
        when=time.strftime("%Y-%m-%d"),
        metrics_table=metrics_table,
        n_clips=stats.get("clips_kept", "75"),
    )
    # make the reference transcript copy-paste friendly
    spk_path = staging / "speakers.json"
    if spk_path.exists():
        data = json.loads(spk_path.read_text(encoding="utf-8"))
        first = data.get("speakers", [{}])[0]
        card = card.replace(
            "SPEAKER_1_TRANSCRIPT",
            json.dumps(first.get("ref_text", ""), ensure_ascii=False),
        )
    (staging / "README.md").write_text(card, encoding="utf-8")
    print("  wrote README.md (model card)")

    if args.dry_run:
        print(f"\ndry run - files staged in {staging}")
        return

    # ---- upload ----------------------------------------------------------
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Sauti Sheng fine-tune: weights, vocab, voices and model card",
    )
    print(f"\nuploaded -> https://huggingface.co/{args.repo}")

    # ---- optional Space --------------------------------------------------
    if args.space:
        space_id = f"{args.repo.split('/')[0]}/{args.space}"
        app_dir = Path(__file__).resolve().parent.parent / "app"
        sstage = Path(tempfile.mkdtemp(prefix="sauti_space_"))
        for f in ("app.py", "engine.py"):
            shutil.copy2(app_dir / f, sstage / f)
        shutil.copy2(app_dir / "space_requirements.txt", sstage / "requirements.txt")
        shutil.copy2(app_dir / "space_README.md", sstage / "README.md")
        if refs.is_dir():
            (sstage / "refs").mkdir(exist_ok=True)
            for f in refs.iterdir():
                if f.is_file() and f.suffix in (".wav", ".json"):
                    shutil.copy2(f, sstage / "refs" / f.name)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=str(sstage), repo_id=space_id, repo_type="space",
                          commit_message="Sauti Sheng demo UI")
        print(f"space    -> https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
