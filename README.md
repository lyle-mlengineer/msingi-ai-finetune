# Sauti ya Sheng

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lyle-mlengineer/msingi-ai-finetune/blob/main/notebooks/sauti_sheng_finetune_t4.ipynb)
[![Guide PDF](https://img.shields.io/badge/guide-PDF%2031%20pages-0a3a34)](pdf/sauti-sheng-finetune-guide.pdf)
[![Slides](https://img.shields.io/badge/slides-53-3ed9a4)](slides/sauti-sheng-finetune.pptx)

**Fine-tune MsingiAI's Sauti text-to-speech model to speak Sheng — Swahili with English mixed in — on a free Colab T4.**

A complete, beginner-friendly kit: the theory, the recipe, the notebook, the evaluation
harness, a Gradio UI, and two ways to put the result online. Everything here has been
written against the real checkpoints and the real dataset.

```
base model   msingiai/sauti-tts-sm          F5-TTS v1 Base · DiT · 337M params · Vocos 24 kHz
dataset      lyle-mlengineer/kenyan-voices  75 clips of Sheng, 16 kHz, ~52 minutes
hardware     one Tesla T4 (16 GB), free Colab
time         ~10 min setup · ~25 min training · ~10 min evaluation
```

---

## Contents

| Path | What it is |
|---|---|
| [`notebooks/sauti_sheng_finetune_t4.ipynb`](notebooks/sauti_sheng_finetune_t4.ipynb) | **Start here.** End-to-end Colab notebook: data → train → A/B test → UI → Hub |
| [`slides/sauti-sheng-finetune.pptx`](slides/sauti-sheng-finetune.pptx) | 53-slide deck: AI/ML basics → transformers → TTS families → fine-tuning → recipe → deploy |
| [`pdf/sauti-sheng-finetune-guide.pdf`](pdf/sauti-sheng-finetune-guide.pdf) | The same material as a styled 31-page guide |
| [`docx/sauti-sheng-finetune-guide.docx`](docx/sauti-sheng-finetune-guide.docx) | Editable Word version of the guide |
| [`docs/`](docs/) | The guide as markdown, one file per part |
| [`scripts/prepare_kenyan_voices.py`](scripts/prepare_kenyan_voices.py) | Dataset → clean 24 kHz wavs + `metadata.csv` + reference voices + stats |
| [`scripts/normalize_text.py`](scripts/normalize_text.py) | Sheng-aware text normalisation (digits → Swahili, `ku-charge` preserved) |
| [`scripts/finetune_t4.sh`](scripts/finetune_t4.sh) | One-command training wrapper with T4-safe defaults |
| [`scripts/evaluate_ab.py`](scripts/evaluate_ab.py) | Base vs fine-tuned: WER, CER, speaker similarity, UTMOS, RTF |
| [`scripts/push_to_hub.py`](scripts/push_to_hub.py) | Weights + vocab + voices + a real model card → Hugging Face Hub |
| [`app/engine.py`](app/engine.py) | Model loading and generation, shared by every UI |
| [`app/app.py`](app/app.py) | Gradio UI — the same file runs in Colab, on a Space and on Modal |
| [`app/modal_app.py`](app/modal_app.py) | Modal deployment: GPU API + hosted UI + weight upload |
| [`configs/`](configs/) | `finetune_t4.json` (the recipe, annotated) and `sheng_prompts.txt` (test set) |
| [`presentation/`](presentation/) | The generators for the deck, PDF, DOCX and docs — edit once, rebuild all |

---

## What you will actually have at the end

1. A checkpoint that pronounces Sheng better than the base model.
2. A report that **proves** it: CER, WER, speaker similarity and UTMOS, base vs fine-tuned, on prompts the model never saw.
3. A UI where you can type a sentence and hear both models back to back.
4. A model on the Hub with a card someone else can follow.
5. A Modal endpoint with a GPU behind it, and a public URL.

---

## Before you start

**You need**

* A Google account (for Colab) — free.
* About 12 GB of Colab disk and 25–40 minutes of T4 time.
* No ML experience. If you want the background first, read [`docs/part-01-foundations.md`](docs/part-01-foundations.md) and [`docs/part-02-transformers.md`](docs/part-02-transformers.md). If you want the whole story, open the PDF.

**What the model is, in three sentences.** Sauti is a **flow-matching Diffusion
Transformer** that turns text into a mel-spectrogram. It is *conditioned* on a short
reference clip plus that clip's transcript, which is what gives it zero-shot voice
cloning. We continue training it — gently — on 75 clips of Sheng so its accent,
rhythm and pronunciation drift towards the register people actually speak.

> **Why "Sheng" and not just Swahili?** Sheng is Swahili with English verbs and clauses
> folded in: *"Onjiri unataka **ku-charge**? By the way nimebaki na moto kidogo."* A
> Swahili model reads `ku-charge` as unknown characters. That is exactly the failure a
> fine-tune fixes.

---

## Quickstart

### Path A — the notebook (recommended)

1. **[Open the notebook in Colab](https://colab.research.google.com/github/lyle-mlengineer/msingi-ai-finetune/blob/main/notebooks/sauti_sheng_finetune_t4.ipynb)**
   (or open [`notebooks/sauti_sheng_finetune_t4.ipynb`](notebooks/sauti_sheng_finetune_t4.ipynb) from a local checkout).
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all.**
4. At section 5, listen to the checkpoint candidates and set `WINNER` to the one that sounds best.
5. Section 7 launches the Gradio UI with a shareable link.

### Path B — a terminal, or any 16 GB GPU

```bash
git clone https://github.com/lyle-mlengineer/msingi-ai-finetune.git
cd msingi-ai-finetune
git clone https://github.com/SWivid/F5-TTS.git
pip install -e F5-TTS
pip install -r requirements.txt

# 1 · data
python scripts/prepare_kenyan_voices.py \
    --dataset lyle-mlengineer/kenyan-voices \
    --out data/kenyan_voices --val-ratio 0.1 --f5-dir F5-TTS

# 2 · the Sauti starting point
mkdir -p ckpts/sauti
huggingface-cli download msingiai/sauti-tts model_last.pt --local-dir ckpts/sauti

# 3 · train
bash scripts/finetune_t4.sh

# 4 · judge
python scripts/evaluate_ab.py \
    --base  msingiai/sauti-tts-sm \
    --tuned F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
    --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \
    --prompts configs/sheng_prompts.txt \
    --ref data/kenyan_voices/refs/speaker_1.wav \
    --out reports/ab_report.md

# 5 · try it
cp F5-TTS/ckpts/kenyan_voices_char/model_last.pt \
   F5-TTS/ckpts/kenyan_voices_char/model_winner.pt
SAUTI_TUNED_CKPT=F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
SAUTI_TUNED_VOCAB=F5-TTS/data/kenyan_voices_char/vocab.txt \
python app/app.py           # -> http://127.0.0.1:7860
```

---

## Step by step, with the reasoning

### 1 · Environment

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
```

You are looking for `Tesla T4, 15360MiB`. Two consequences follow immediately:

* **`fp16`, never `bf16`.** The T4 is Turing (compute capability 7.5). bf16 needs
  Ampere or newer.
* **A 1200-frame batch.** F5-TTS batches by mel frames, not samples. At 93.75
  frames/second, 1200 frames ≈ 12.8 seconds of audio, which is the largest that
  leaves room for Adam's state on a 16 GB card.

### 2 · Data

```bash
python scripts/prepare_kenyan_voices.py --dataset lyle-mlengineer/kenyan-voices \
    --out data/kenyan_voices --val-ratio 0.1 --f5-dir F5-TTS
```

It writes:

```
data/kenyan_voices/
├── wavs/                 24 kHz mono PCM-16, silence-trimmed, −20 dBFS RMS
├── metadata.csv          audio_file|text   (train rows, absolute paths)
├── metadata.all.csv      every row
├── metadata.val.csv      held-out rows
├── split.json            train / val lists and the seed
├── stats.json            counts, durations, dropped clips and why
└── refs/                 speaker_1..3.wav + speakers.json (with transcripts)
```

Three decisions in there are worth understanding:

| Decision | Why |
|---|---|
| Drop clips outside 0.5–30 s | F5-TTS silently filters `0.3 <= duration <= 30` at load time. Dropping them up-front keeps your counts honest. |
| Normalise text | Unknown characters become token **0**, which is the space character. A stray digit does not crash training — it quietly corrupts a word. See [`scripts/normalize_text.py`](scripts/normalize_text.py). |
| Pre-resample to 24 kHz | Saves CPU per epoch and removes a class of sampler bugs. |

Then the upstream preparation step (the `--f5-dir` flag above already ran it):

```bash
python F5-TTS/src/f5_tts/train/datasets/prepare_csv_wavs.py \
    data/kenyan_voices/metadata_train_and_val.csv \
    F5-TTS/data/kenyan_voices_char
```

> **Note the name.** `--dataset_name kenyan_voices_char` + `--tokenizer char` makes
> F5-TTS look in `data/kenyan_voices_char/`. The directory name is load-bearing.

### 3 · The starting checkpoint

| Checkpoint | Size | Use it when |
|---|---|---|
| `msingiai/sauti-tts` → `model_last.pt` | 5.4 GB | **Default.** Full training checkpoint: weights + EMA + optimizer state |
| `msingiai/sauti-tts-sm` → `model.safetensors` | 1.3 GB | Disk-constrained. EMA weights only, fresh optimizer |

Both work as `--pretrain`. The published Sauti run used `lr = 2e-5`, 2000 frames per
GPU, 300 warm-up updates, bf16, EMA on, cosine schedule, at update 15,350. We halve
the learning rate because we have 75 clips instead of 4.2 hours.

### 4 · Training

```bash
bash scripts/finetune_t4.sh
# equivalently:
BATCH=1200 ACCUM=2 EPOCHS=30 LR=1e-5 bash scripts/finetune_t4.sh
```

| Setting | Value | Reason |
|---|---|---|
| `learning_rate` | `1e-5` | Gentle. The model already speaks Swahili. |
| `batch_size_per_gpu` | `1200` frames | ≈12.8 s of audio; ~11 GB peak with optimizer state |
| `grad_accumulation_steps` | `2` | Effective 2400 frames, matching the published recipe |
| `epochs` | `30` | ~40 steps/epoch → ~1200 updates |
| `num_warmup_updates` | `60` | Soft start, avoids a first-batch shock |
| `save_per_updates` | `25` | Enough checkpoints to choose by ear |
| `mixed_precision` | `fp16` | Turing has no bf16 |

**If CUDA runs out of memory:** `BATCH=800 ACCUM=3`, and if it still happens
`BNB=1` to switch to 8-bit Adam (~2 GB saved). The effective batch stays the same,
so the loss curve barely moves.

### 5 · Choose the checkpoint by ear, then confirm with numbers

With 75 clips, the last checkpoint is rarely the best one. The notebook's section 5
generates the same sentence from every saved checkpoint.

```bash
# listen, then lock in a winner
cp F5-TTS/ckpts/kenyan_voices_char/model_55.pt \
   F5-TTS/ckpts/kenyan_voices_char/model_winner.pt
```

Then measure:

```bash
python scripts/evaluate_ab.py \
    --base  msingiai/sauti-tts-sm \
    --tuned F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
    --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \
    --prompts configs/sheng_prompts.txt \
    --ref   data/kenyan_voices/refs/speaker_1.wav \
    --asr   openai/whisper-small \
    --nfe 32 --seed 42 \
    --out reports/ab_report.md
```

```
reports/
├── ab_report.md      the table you paste into a model card
├── ab_report.json    machine readable
└── audio/base/…  audio/tuned/…   same prompt, same seed, both models
```

| Metric | Question | Target |
|---|---|---|
| **CER** | Did the *sounds* come out? | lower than base (headline — Swahili inflates WER) |
| **WER** | Did the *words* come out? | lower than base |
| **Speaker sim** | Is it still the same voice? | ≥ base − 0.05 |
| **UTMOS** | Does it sound clean? | ≥ base |
| **RTF** | Is it deployable? | < 1.0 on a T4 |

**Reading the verdict honestly:**

* CER down + similarity held → ship it.
* CER down + similarity collapsed → you taught an accent and lost the voice. Lower the LR, fewer epochs.
* Both flat → check the checkpoint actually loaded, and check `use_ema`. A short fine-tune's EMA is still dominated by pre-trained weights.
* CER up but it sounds clear → Whisper may simply dislike Sheng. Look at the transcripts.

### 6 · Use the model

```python
from f5_tts.api import F5TTS

tts = F5TTS(model="F5TTS_v1_Base", ckpt_file="model_winner.pt",
            vocab_file="vocab.txt", device="cuda")

wav, sr, _ = tts.infer(
    ref_file="data/kenyan_voices/refs/speaker_1.wav",
    ref_text="Wakati wa asubuhi jua huonekana likiwa na rangi ya manjano...",
    gen_text="Niaje, uko sawa? Mi niko poa, nimeku-miss sana.",
    nfe_step=32, cfg_strength=2.0, seed=42,
)
```

Or through the shared engine, which handles Hub ids, voices and timings:

```python
import sys; sys.path.insert(0, "app")
from engine import SautiEngine

eng = SautiEngine("<you>/sauti-sheng", vocab_file="<you>/sauti-sheng", label="sheng")
res = eng.speak("Weka hiyo dishi kwa speaker, alafu tu-charge gari mbio mbio.",
                ref_file="data/kenyan_voices/refs/speaker_1.wav",
                ref_text=open("ref.txt").read(), nfe=32, cfg=2.0, seed=42)
open("out.wav", "wb").write(res.to_wav_bytes())
print(res.summary())        # {'model': 'sheng', 'audio_s': 5.1, 'rtf': 0.31, ...}
```

**Knobs that matter:** `nfe_step` (16–48; more = cleaner and slower), `cfg_strength`
(1.5–3.0; higher = clearer, more robotic), `speed`, and `seed` (fix it when comparing).
Text beyond ~25 seconds drifts — chunk at sentence boundaries with
`normalize_text.split_for_tts`.

---

## Hosting on Hugging Face

### The model

```bash
huggingface-cli login
python scripts/push_to_hub.py \
    --checkpoint F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
    --repo <you>/sauti-sheng \
    --vocab F5-TTS/data/kenyan_voices_char/vocab.txt \
    --refs  data/kenyan_voices/refs \
    --report reports/ab_report.md
```

Uploads `model.safetensors` (EMA weights, prefix stripped, mel buffers dropped),
`vocab.txt`, `config.json`, `speakers.json`, `references/` and a README that is an
actual model card: provenance, the metrics table from your report, a working usage
snippet, intended use, out-of-scope use and limitations.

### The demo Space

```bash
python scripts/push_to_hub.py --checkpoint <winner>.pt --repo <you>/sauti-sheng \
    --space sauti-sheng
```

Then in the Space's **Settings → Variables**: `SAUTI_TUNED_CKPT=<you>/sauti-sheng`,
`SAUTI_TUNED_VOCAB=<you>/sauti-sheng`, `SAUTI_REFS_DIR=/app/refs`. Leave
`SAUTI_TUNED_CKPT` unset to publish only the base model.

CPU basic is free and runs at roughly 1× real time; a T4 small instance brings that to
about 0.2×.

---

## Deploying on Modal

```bash
pip install modal
modal setup                                  # one-time, opens the browser
modal run app/modal_app.py::upload --src F5-TTS/ckpts/kenyan_voices_char
modal serve app/modal_app.py                 # temporary, hot-reloading URL
modal deploy app/modal_app.py                # permanent
```

You get three things:

| Endpoint | What |
|---|---|
| `https://<you>--sauti-sheng-ui.modal.run` | The same Gradio UI, GPU behind it |
| `https://<you>--sauti-sheng-api-speak.modal.run` | JSON API: `POST {"text": "...", "which": "both"}` → base64 wavs + timings |
| `Sauti().speak.remote(...)` | Python-to-Python calls from another Modal app |

How it is built, and why:

* **Weights live on a Volume, not in the image.** 5.4 GB of checkpoints in an image
  means every deploy re-uploads them and every cold start pays for it.
* **`@modal.enter()`** loads the model once per container instead of once per request.
  That is the difference between a 40-second request and a 0.4-second one.
* **`scaledown_window=300`** keeps a warm container for five idle minutes, so a demo
  stays warm through a whole meeting.
* **`gpu="T4"`** is enough: the model is 337M parameters and inference is not the
  bottleneck. Change to `A10G` or `L4` with `SAUTI_GPU=...` if you need throughput.
* **Secrets go in `modal.Secret`.** Never in the image.

`modal serve` while you iterate on the UI, `modal deploy` when it is good.

---

## Repository layout

```
msingi-ai-finetune/
├── README.md                     you are here
├── notebooks/                    the Colab notebook (start here)
├── scripts/
│   ├── prepare_kenyan_voices.py  dataset → wavs, csv, refs, stats
│   ├── normalize_text.py         Sheng-aware normalisation
│   ├── finetune_t4.sh            one-command training
│   ├── evaluate_ab.py            base vs fine-tuned, with numbers
│   └── push_to_hub.py            weights + model card (+ Space)
├── app/
│   ├── engine.py                 load + generate (shared by every UI)
│   ├── app.py                    Gradio UI
│   ├── modal_app.py              Modal deployment
│   ├── space_requirements.txt    for the HF Space
│   └── space_README.md           the Space card
├── configs/
│   ├── finetune_t4.json          the recipe, annotated
│   └── sheng_prompts.txt         20 evaluation prompts, five categories
├── docs/                         the guide as markdown (9 parts)
├── slides/ pdf/ docx/            the presentation artefacts
└── presentation/                 generators for those artefacts
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: f5_tts` | installed without `-e` | `cd F5-TTS && pip install -e .` |
| `data/kenyan_voices_char not found` | upstream prep skipped | re-run prep with `--f5-dir F5-TTS` |
| `CUDA out of memory` | batch too large | `BATCH=800 ACCUM=3`, then `BNB=1` |
| `bf16` unsupported | T4 is Turing | `PRECISION=fp16` (default) |
| Loss crashes to ~0, audio is mush | LR too high / too many epochs | `LR=5e-6 EPOCHS=12` |
| Output identical to the base model | EMA still dominated by pre-trained weights | try a later checkpoint, or compare with `use_ema=False` |
| Output is noise | reference transcript does not match the clip | fix `refs/speakers.json` |
| Words loop or stretch | text too long | chunk with `split_for_tts` |
| Accent sounds American | the reference clip is doing the talking | use a Sheng/Kenyan reference clip |
| Similarity collapsed after fine-tuning | too much training on one speaker | lower LR, fewer epochs, mix in general Swahili |

---

## FAQ

**Can I use this for Kikuyu / Dholuo / Luhya / Kamba / Somali?**
Yes — the architecture does not change. You need: a dataset for that language, its own
text normaliser, its own evaluation prompts, and realistically 2–5 hours of clean,
consented speech per language.

**Why not just use a bigger model?**
You can — but the constraint here is the free T4 and the point is the method. The same
recipe scales: swap `--exp_name`, the batch size and the GPU.

**Why 75 clips? Can I add more?**
Please do. Mix 2–5 hours of WaxalNLP Swahili with the Sheng clips, keeping Sheng at
20–30% so the model does not forget plain Swahili.

**Will it sound exactly like the person in the reference clip?**
No. F5-TTS copies *timbre* from the reference clip. The fine-tune shifts *accent and
register*. If you want a specific person's voice, you need their consent and a lot
more of their audio — see the ethics section.

**Do I need a GPU to use the model?**
No. Inference runs on CPU at roughly 3–5× real time for a single sentence. Training is
what needs the T4.

---

## Ethics, licensing and limits

* **Consent.** Do not clone a voice without documented, revocable permission.
* **No impersonation, fraud, or political audio.** If a deployment cannot rule this out, it is not ready.
* **Say it is synthetic.** Label generated audio in the UI and in API responses.
* **Licensing.** The base checkpoint derives from F5-TTS and Google WaxalNLP; the dataset
  is `lyle-mlengineer/kenyan-voices`. Check both before publishing derived weights or
  using them commercially. The model card this repo generates states provenance so a
  reviewer can check it — it does not grant rights the upstreams do not.
* **Known limit.** 75 clips cover a slice of one register of Sheng. Nairobi Sheng shifts
  by estate, by age and by year. Treat this as a research artefact.

---

## Rebuilding the presentation

The deck, PDF, DOCX and docs are all generated from one content module, so they cannot
drift apart.

```bash
python presentation/build_pptx.py      # slides/…pptx
python presentation/build_html.py      # pdf/…pdf  +  docs/*.md
python presentation/build_docx.py      # docx/…docx
python presentation/build_notebook.py  # notebooks/…ipynb
```

Requires `python-pptx`, `python-docx`, `playwright` (uses your installed Chrome for
print-to-PDF) and `pypdfium2` if you want to render page previews.

---

## Credits

* **MsingiAI** — [Sauti](https://huggingface.co/msingiai/sauti-tts-sm) TTS checkpoints and the Swahili WaxalNLP recipe this builds on.
* **SWivid** — [F5-TTS](https://github.com/SWivid/F5-TTS), the flow-matching DiT and the finetune CLI.
* **Google** — [WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP), the Swahili speech corpus behind Sauti.
* **Vocos** — the mel-to-waveform vocoder.

## Licence

Code: Apache-2.0 (see [`LICENSE`](LICENSE)). Model weights inherit the upstream
obligations described above.
