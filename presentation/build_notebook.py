"""Generate the Colab notebook (valid ipynb JSON, no hand-edited JSON).

python presentation/build_notebook.py
-> notebooks/sauti_sheng_finetune_t4.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[dict] = []


def _lines(src: str) -> list[str]:
    """An ipynb source is a list of lines that keep their newlines."""
    lines = src.strip("\n").split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def md(src: str):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": _lines(src)})


def code(src: str):
    CELLS.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(src),
        }
    )


# ---------------------------------------------------------------- 0. intro --
md(
    """
# Sauti ya Sheng — fine-tune MsingiAI's TTS for Sheng on a free T4

This notebook takes you from an empty Colab runtime to a checkpoint that speaks
Sheng, a side-by-side comparison of the base and fine-tuned models, a Gradio UI you
can use right here, and (optionally) a model on the Hugging Face Hub.

**Runtime → Change runtime type → T4 GPU** before you start.

| | |
|---|---|
| Base model | [`msingiai/sauti-tts-sm`](https://huggingface.co/msingiai/sauti-tts-sm) — F5-TTS v1 Base, DiT, 337M params |
| Dataset | [`lyle-mlengineer/kenyan-voices`](https://huggingface.co/datasets/lyle-mlengineer/kenyan-voices) — 75 clips of Sheng |
| Time | ~10 min setup · ~25 min training · ~10 min evaluation |
| Disk | you need ~12 GB free; Colab gives you ~110 GB |

### What is happening, in one paragraph

Sauti is a **flow-matching Diffusion Transformer** that turns text into a
mel-spectrogram conditioned on a short reference clip. It already speaks Swahili.
We continue training it on 75 clips of Sheng — Swahili with English verbs and
clauses mixed in — with a low learning rate, so its pronunciation and rhythm drift
towards Sheng without forgetting Swahili. Then we measure whether it actually got
better, using Whisper as a judge.
"""
)

md("## 0 · Check the runtime")
code(
    """
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import shutil, sys, torch
free = shutil.disk_usage('/').free / 1e9
print(f"torch {torch.__version__} · cuda {torch.cuda.is_available()} · disk free {free:.0f} GB")
assert torch.cuda.is_available(), "No GPU. Runtime → Change runtime type → T4 GPU, then re-run."
name = torch.cuda.get_device_name(0)
print("GPU:", name)
if "T4" in name:
    print("T4 detected — fp16 only, bf16 is NOT supported on Turing.")
"""
)

md("## 1 · Install")
code(
    """
import os, pathlib
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO   = "https://github.com/lyle-mlengineer/msingi-ai-finetune.git"
F5_REPO = "https://github.com/SWivid/F5-TTS.git"
ROOT = pathlib.Path("/content")
"""
)

code(
    """
%%capture
!apt-get -qq install -y ffmpeg libsndfile1
!pip install -q "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu121
!pip install -q numpy'<2.1' soundfile librosa datasets "huggingface_hub[hf_transfer]" \\
    safetensors cached_path vocos ema_pytorch jiwer transformers accelerate \\
    "gradio>=5.9,<6" pydub
print("base packages installed")
"""
)

code(
    """
# F5-TTS from source: the trainer resolves data/ and ckpts/ relative to the package
if not (ROOT / "F5-TTS").exists():
    !git clone --depth 1 {F5_REPO} {ROOT}/F5-TTS
%cd {ROOT}/F5-TTS
!pip install -q -e .
%cd {ROOT}
import f5_tts; print("f5_tts ->", f5_tts.__file__)
"""
)

code(
    """
# this repository (scripts, configs, app)
if not (ROOT / "msingi-ai-finetune").exists():
    !git clone --depth 1 {REPO} {ROOT}/msingi-ai-finetune
%cd {ROOT}/msingi-ai-finetune
!git log --oneline -1
!ls scripts configs app
"""
)

md(
    """
## 2 · Prepare the dataset

Three things happen here, and each one matters:

1. **Audio hygiene** — decode at 24 kHz mono, trim silence, normalise loudness, drop
   clips under 0.5 s or over 30 s. F5-TTS silently ignores anything outside
   0.3–30 s at load time, so dropping them here keeps the counts honest.
2. **Text normalisation** — digits become Swahili words, unicode dashes and quotes
   are folded, bracket noise is removed, and hyphenated Sheng verbs like
   `ku-charge` survive intact. Unknown characters map to token 0 (a space) and would
   quietly corrupt a word, which is why this step is not optional.
3. **Splitting and reference clips** — 10% held out for validation, plus three
   reference voices (clip + exact transcript) for zero-shot conditioning.
"""
)

code(
    """
os.chdir(ROOT / "msingi-ai-finetune")
!python scripts/prepare_kenyan_voices.py \\
    --dataset lyle-mlengineer/kenyan-voices \\
    --out data/kenyan_voices \\
    --val-ratio 0.1 --seed 42 \\
    --f5-dir /content/F5-TTS
"""
)

md("### Look at what you got — always inspect before training")
code(
    """
import json, pandas as pd
stats = json.load(open("data/kenyan_voices/stats.json"))
print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=2))

df = pd.read_csv("data/kenyan_voices/metadata.all.csv", sep="|")
print(df.shape)
df.head(5)[["text"]]
"""
)

code(
    """
# listen to a few clips — if these sound bad, the model will sound bad
from IPython.display import Audio, display
import soundfile as sf

for name in ["speaker_1", "speaker_2", "speaker_3"]:
    p = f"data/kenyan_voices/refs/{name}.wav"
    try:
        audio, sr = sf.read(p)
        print(f"{name}: {len(audio)/sr:.1f} s @ {sr} Hz")
        display(Audio(audio, rate=sr))
    except FileNotFoundError:
        print(f"{name}: missing - the dataset may have had too few usable clips")
"""
)

md(
    """
## 3 · Get the Sauti checkpoint

`msingiai/sauti-tts` publishes a **full training checkpoint** (`model_last.pt`, 5.4 GB:
weights + EMA + optimizer state) which is exactly what a fine-tune wants to start
from — optimizer state included, so the first steps are stable.

If disk space is tight, use `msingiai/sauti-tts-sm` instead (1.3 GB, inference
weights only, `model.safetensors`). The fine-tune still works; it just starts from
EMA weights with a fresh optimizer.
"""
)

code(
    """
from huggingface_hub import hf_hub_download
os.makedirs("ckpts/sauti", exist_ok=True)

CKPT_HUB = "msingiai/sauti-tts"
CKPT_FILE = "model_last.pt"

path = hf_hub_download(repo_id=CKPT_HUB, filename=CKPT_FILE, local_dir="ckpts/sauti")
print("checkpoint ->", path)
!du -h ckpts/sauti/{CKPT_FILE}
"""
)

code(
    """
# sanity check: the state dict should contain the DiT and EMA weights
import torch
ckpt = torch.load("ckpts/sauti/model_last.pt", map_location="cpu", weights_only=True)
print("keys:", [k for k in ckpt.keys()][:8])
sd = ckpt.get("ema_model_state_dict") or ckpt.get("model_state_dict")
n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
print(f"{len(sd)} tensors · {n:,} parameters · step={ckpt.get('step')}")
del ckpt, sd
import gc; gc.collect()
"""
)

md(
    """
## 4 · Fine-tune

The numbers, and why each one is what it is:

| Setting | Value | Why |
|---|---|---|
| `learning_rate` | `1e-5` | Sauti used `2e-5` on 4.2 h / 7 speakers; 75 clips need a gentler push |
| `batch_size_per_gpu` | 1200 frames | ≈12.8 s of audio — the largest that fits a 16 GB T4 with optimizer state |
| `grad_accumulation_steps` | 2 | Effective 2400 frames, matching the published recipe |
| `epochs` | 30 | ~40 steps/epoch → ~1200 updates |
| `save_per_updates` | 25 | Enough checkpoints to pick a mid-run winner by ear |
| mixed precision | `fp16` | Turing has no bf16 |

**OOM?** Set `BATCH=800 ACCUM=3`, and `BNB=1` to switch to 8-bit Adam.
"""
)

code(
    """
os.chdir(ROOT / "msingi-ai-finetune")
PRETRAIN = "ckpts/sauti/model_last.pt"
!BATCH=1200 ACCUM=2 EPOCHS=30 LR=1e-5 BNB=0 bash scripts/finetune_t4.sh
"""
)

md(
    """
### If you would rather run it by hand

The cell above is a thin wrapper. The real command looks like this:

```bash
cd /content/F5-TTS
accelerate launch --mixed_precision=fp16 src/f5_tts/train/finetune_cli.py \\
  --exp_name F5TTS_v1_Base --dataset_name kenyan_voices_char --tokenizer char \\
  --pretrain ../ckpts/sauti/model_last.pt --finetune \\
  --learning_rate 1e-5 --batch_size_per_gpu 1200 --batch_size_type frame \\
  --max_samples 32 --grad_accumulation_steps 2 --epochs 30 \\
  --num_warmup_updates 60 --save_per_updates 25 --last_per_updates 100
```
"""
)

md("## 5 · Pick a checkpoint")
code(
    """
import glob, os
ckpts = sorted(glob.glob("/content/F5-TTS/ckpts/kenyan_voices_char/model_*.pt"),
               key=os.path.getmtime)
for c in ckpts:
    print(f"{os.path.basename(c):24s} {os.path.getsize(c)/1e9:.2f} GB")
print("\\nlast ->", ckpts[-1] if ckpts else "none")
"""
)

md(
    """
Do not assume the last checkpoint is the best one. On 75 clips the model starts
memorising well before update 1200. The next two cells generate the same sentence
from several checkpoints so you can listen and decide, then lock in a winner.
"""
)

code(
    """
import sys, os
sys.path.insert(0, "/content/msingi-ai-finetune/app")
from engine import SautiEngine
from IPython.display import Audio, display
import json

ref = json.load(open("data/kenyan_voices/refs/speakers.json"))
voice = ref["speakers"][0]
REF_FILE, REF_TEXT = f"data/kenyan_voices/refs/{voice['reference_wav']}", voice["ref_text"]
TEXT = "Niaje, uko sawa? Mi niko poa, nimeku-miss sana."
print(voice["label"], "·", REF_TEXT[:90], "...")
"""
)

code(
    """
CANDIDATES = [c for c in ckpts if c.endswith(("model_25.pt","model_50.pt","model_75.pt",
                                              "model_100.pt","model_200.pt","model_last.pt"))]
CANDIDATES = CANDIDATES or ckpts[-1:]

for c in CANDIDATES:
    eng = SautiEngine(c, "F5-TTS/data/kenyan_voices_char/vocab.txt", label=os.path.basename(c))
    res = eng.speak(TEXT, REF_FILE, REF_TEXT, nfe=32, cfg=2.0, seed=42)
    print(f"{os.path.basename(c):20s} {res.seconds_audio:.1f}s audio in {res.seconds_wall:.1f}s  RTF {res.rtf:.2f}")
    display(Audio(res.audio, rate=res.sample_rate))
    del eng
    import torch, gc; torch.cuda.empty_cache(); gc.collect()
"""
)

code(
    """
import shutil
# set this to the checkpoint that sounded best
WINNER = "/content/F5-TTS/ckpts/kenyan_voices_char/model_last.pt"
shutil.copy2(WINNER, "/content/F5-TTS/ckpts/kenyan_voices_char/model_winner.pt")
print("winner ->", WINNER)
"""
)

md(
    """
## 6 · Base vs fine-tuned, with numbers

Same text, same reference clip, same seed, same solver steps. Whisper transcribes
both outputs, and we compare against the prompt. **CER is the headline** — Swahili is
agglutinative, so a single wrong prefix breaks a whole word and inflates WER.
"""
)

code(
    """
os.chdir(ROOT / "msingi-ai-finetune")
!python scripts/evaluate_ab.py \\
    --base msingiai/sauti-tts-sm \\
    --tuned F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \\
    --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \\
    --prompts configs/sheng_prompts.txt \\
    --ref data/kenyan_voices/refs/speaker_1.wav \\
    --asr openai/whisper-small \\
    --nfe 32 --seed 42 \\
    --out reports/ab_report.md
"""
)

code(
    """
from IPython.display import Markdown
Markdown(open("reports/ab_report.md").read())
"""
)

md(
    """
### Listen to the A/B pairs

The report above stores every clip. Compare them pair by pair — the fine-tune
should handle *ku-charge*, *tu-charge* and the English clauses better, without
losing the speaker.
"""
)

code(
    """
import glob
from IPython.display import Audio, display
for i in range(3):
    try:
        b = glob.glob(f"reports/audio/base/{i:02d}.wav")[0]
        t = glob.glob(f"reports/audio/tuned/{i:02d}.wav")[0]
    except IndexError:
        break
    print(f"--- prompt {i+1} ---")
    print("base :"); display(Audio(b))
    print("tuned:"); display(Audio(t))
"""
)

md(
    """
## 7 · Test it in a UI

The same Gradio app that runs in Colab is the one that runs on a Hugging Face Space
and on Modal. `share=True` gives a public link that lives for a few hours.
"""
)

code(
    """
import os, json
os.environ["SAUTI_TUNED_CKPT"] = "/content/F5-TTS/ckpts/kenyan_voices_char/model_winner.pt"
os.environ["SAUTI_TUNED_VOCAB"] = "/content/F5-TTS/data/kenyan_voices_char/vocab.txt"
os.environ["SAUTI_BASE_CKPT"] = "msingiai/sauti-tts-sm"
os.environ["SAUTI_REFS_DIR"] = "/content/msingi-ai-finetune/data/kenyan_voices/refs"

import sys
sys.path.insert(0, "/content/msingi-ai-finetune/app")
import importlib, app, engine
importlib.reload(engine); importlib.reload(app)

demo = app.build_ui()
demo.queue(max_size=8).launch(share=True, debug=False)
"""
)

md(
    """
## 8 · Publish (optional)

Push weights, the vocab, the reference voices and a model card to the Hub. Log in
first: `huggingface-cli login`, or set `HF_TOKEN` as a Colab secret.
"""
)

code(
    """
YOUR_HF_USER = "your-username"   # <-- change me
os.chdir(ROOT / "msingi-ai-finetune")
!python scripts/push_to_hub.py \\
    --checkpoint F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \\
    --repo {YOUR_HF_USER}/sauti-sheng \\
    --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \\
    --refs data/kenyan_voices/refs \\
    --report reports/ab_report.md
"""
)

md(
    """
## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: f5_tts` | installed without `-e` | `cd /content/F5-TTS && pip install -e .` |
| `data/kenyan_voices_char not found` | upstream prep skipped | re-run section 2 with `--f5-dir /content/F5-TTS` |
| `CUDA out of memory` | batch too big | `BATCH=800 ACCUM=3`, then `BNB=1` |
| `bf16 not supported` | T4 is Turing | `PRECISION=fp16` (the default) |
| Loss goes to 0 fast, audio is mush | learning rate too high / too many epochs | `LR=5e-6 EPOCHS=12` |
| Output sounds identical to base | EMA is still dominated by pre-trained weights | evaluate a later checkpoint, or compare with `use_ema=False` |
| Output is noise | reference transcript does not match the clip | fix `refs/speakers.json` |
| Words loop or stretch | text too long | chunk at sentence boundaries (`normalize_text.split_for_tts`) |
| Everything sounds American | reference clip is doing the talking | use a Sheng/Kenyan reference clip |

### Where to go next

* **More data.** 75 clips is a shift, not a language. Mix 2–5 h of WaxalNLP Swahili
  with the Sheng clips (keep Sheng at 20–30%).
* **A real test set.** 50 hand-checked Sheng sentences across five categories, and
  your report starts meaning something.
* **Ship it.** `modal deploy app/modal_app.py` for a GPU API with its own UI, and a
  HF Space for a public link. Both are described in the repository README.
"""
)


def main():
    root = Path(__file__).resolve().parent.parent
    nb = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = root / "notebooks" / "sauti_sheng_finetune_t4.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
