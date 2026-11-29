# 09 · Limits, ethics and what next

*The honest closing section, plus a one-page cheat sheet.*

Speech cloning is dual-use, and Kenyan language technology has a history of being built by outsiders with data that was not quite given. This short part says plainly what this model should not be used for, what it still cannot do, and what the next three concrete improvements are.

## What this model must not be used for

- **Impersonation.** No voice conversion of a real person without documented, revocable consent.
- **Fraud and impersonation scams**, including “family emergency” audio. If a deployment cannot rule this out, it is not ready.
- **Biometric identity claims.** A TTS voice is not authentication evidence.
- **Political audio.** Synthesised speech of a real politician, in Sheng or otherwise, is disinformation by default.

> **RISK — Practical safeguard**
>
> Label generated audio in the UI, keep a watermark or provenance note in the API response, and keep generation logs. All three cost nothing and change the liability profile.

Data provenance matters too: `kenyan-voices` is a small research set. Confirm the terms before you publish derived weights, and state in the model card exactly which data produced them.

## What it still cannot do

- **Broad Sheng coverage** — 75 clips cover a slice of one register. Nairobi Sheng shifts by estate, by age, by year.
- **Many voices** — One or two speakers. Not a voice marketplace.
- **Other Kenyan languages** — The recipe transfers to Kikuyu, Dholuo, Luhya, Kamba, Somali, Kalenjin — but each needs its own dataset and its own evaluation set.
- **Long-form stability** — Chunking helps, but prosody drifts past a paragraph.
- **Emotion control** — No explicit emotion conditioning in F5-TTS. Tone follows the reference clip.

> **NOTE — Extending to other Kenyan languages**
>
> The architecture does not change. What changes is the text normaliser, the evaluation prompt set, and the amount of data - budget 2-5 hours of clean, consented speech per language as a realistic floor.

## The next three moves

1. **Add data.** Mix 2-5 hours of WaxalNLP Swahili with the Sheng clips, keeping the Sheng portion ~20-30%. This is the single biggest quality jump available.
2. **Build a real test set.** 50 hand-checked Sheng sentences across five categories (greetings, money, music, transport, tech) with consenting speakers reading them. Then your report means something.
3. **Ship the loop.** Gradio Space for people to try, Modal endpoint for apps, and a weekly script that re-runs the A/B report so regressions are caught automatically.

`More data` → `Real test set` → `Public Space` → `Monitored endpoint` → `Community feedback`

- **2-5 h** — next data target
- **50** — test sentences
- **3** — deploy targets
- **1** — week per iteration

## Cheat sheet

```bash
# 1 environment
pip install -e F5-TTS && pip install soundfile librosa gradio jiwer transformers

# 2 data
python scripts/prepare_kenyan_voices.py --dataset lyle-mlengineer/kenyan-voices \
       --out data/kenyan_voices --val-ratio 0.1
python F5-TTS/src/f5_tts/train/datasets/prepare_csv_wavs.py \
       data/kenyan_voices/metadata.csv F5-TTS/data/kenyan_voices_char

# 3 train (T4, fp16)
accelerate launch --mixed_precision=fp16 F5-TTS/src/f5_tts/train/finetune_cli.py \
  --exp_name F5TTS_v1_Base --dataset_name kenyan_voices_char --tokenizer char \
  --pretrain ckpts/sauti/model_last.pt --finetune --learning_rate 1e-5 \
  --batch_size_per_gpu 1200 --batch_size_type frame --max_samples 32 \
  --grad_accumulation_steps 2 --epochs 30 --num_warmup_updates 60 \
  --save_per_updates 25 --last_per_updates 100

# 4 judge
python scripts/evaluate_ab.py --base msingiai/sauti-tts-sm \
  --tuned F5-TTS/ckpts/kenyan_voices_char/model_winner.pt \
  --prompts configs/sheng_prompts.txt --ref data/kenyan_voices/refs/speaker_1.wav \
  --out reports/ab_report.md

# 5 publish
python scripts/push_to_hub.py --checkpoint <winner>.pt --repo <you>/sauti-sheng
modal deploy app/modal_app.py
```

> *Sheng is the language of the matatu, the group chat and the studio. Making a model speak it well is not a novelty - it is the difference between technology that reaches people and technology that does not.*
>
> — Why this matters
