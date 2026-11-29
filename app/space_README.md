---
title: Sauti ya Sheng
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: other
short_description: Sheng / Swahili TTS - base vs fine-tuned, side by side
---

# Sauti ya Sheng

A Sheng (Swahili + English) text-to-speech demo built on
[MsingiAI Sauti](https://huggingface.co/msingiai/sauti-tts-sm) — an F5-TTS v1 Base
checkpoint — next to a version fine-tuned on
[`lyle-mlengineer/kenyan-voices`](https://huggingface.co/datasets/lyle-mlengineer/kenyan-voices).

The UI generates the same sentence with both models using the same reference clip
and the same seed, so you can hear exactly what the fine-tune changed.

## Space settings

Set these in **Settings → Variables and secrets** after uploading:

| Variable | Value |
|---|---|
| `SAUTI_BASE_CKPT` | `msingiai/sauti-tts-sm` |
| `SAUTI_TUNED_CKPT` | `<your-username>/sauti-sheng` |
| `SAUTI_TUNED_VOCAB` | `<your-username>/sauti-sheng` |
| `SAUTI_REFS_DIR` | `/app/refs` |

Leaving `SAUTI_TUNED_CKPT` unset makes the Space show only the base model.

## Files

* `app.py` — the Gradio UI (`build_ui`)
* `engine.py` — model loading and generation
* `refs/` — reference clips plus `speakers.json` with their transcripts

## Hardware

CPU basic runs fine and is free; a 337M DiT takes roughly 1× real time on 2 vCPU.
A T4 small instance brings that to ~0.2× real time.

## Notes

* F5-TTS conditions on the reference clip **and its transcript**. Both are in `refs/`.
* Generated audio is synthetic. Do not use it to impersonate anyone.
* 75 training clips shift an accent; they do not cover Sheng. Treat this as a
  research demo, not a product voice.
