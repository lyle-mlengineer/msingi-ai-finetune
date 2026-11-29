"""Part 06 - the T4 recipe."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, steps, table

PART = part(
    "recipe",
    "06",
    "The T4 recipe",
    "Six steps from a fresh Colab notebook to a checkpoint that speaks Sheng.",
    doc_intro=[
        p(
            "This is the whole recipe, numbered. The companion notebook does all of it in one Run-All; the repository "
            "scripts do the same thing from a terminal. Every number below was chosen for a 16 GB Tesla T4 with no "
            "bf16 support, which is the constraint that shapes the rest."
        )
    ],
    slides=[
        slide(
            "Step 0 - the environment",
            code(
                """# Colab: Runtime -> Change runtime type -> T4 GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv

!git clone https://github.com/SWivid/F5-TTS.git
%cd F5-TTS
!pip install -q -e .
!pip install -q soundfile librosa hf_transfer gradio jiwer transformers accelerate ema-pytorch
%cd ..

# 5.4 GB checkpoint + 100 MB dataset + 1 GB of weights in flight:
# keep at least 12 GB of the free Colab disk.""",
                "bash",
            ),
            bullets(
                "`pip install -e .` inside F5-TTS matters: the trainer resolves data at `F5-TTS/data/<name>_char` and checkpoints at `F5-TTS/ckpts/<name>`.",
                "T4 is Turing (compute capability 7.5): **fp16 works, bf16 does not**. Use `mixed_precision=fp16`.",
                "Set `HF_HUB_ENABLE_HF_TRANSFER=1` for faster dataset and weight downloads.",
            ),
            callout("warn", "Colab + F5-TTS gotcha", "Run every training command from inside the `F5-TTS` directory. "
                       "Paths are resolved relative to the installed package, not your notebook's cwd."),
        ),
        slide(
            "Step 1 - prepare the data",
            numbered(
                "Download `lyle-mlengineer/kenyan-voices` and write every clip to `wavs/` as 24 kHz mono PCM-16.",
                "Normalise the transcript (numbers to words, hyphenated Sheng verbs preserved, fillers cleaned).",
                "Drop clips shorter than 0.3 s or longer than 30 s, and anything with a silent or corrupt decode.",
                "Write `metadata.csv` with the required header `audio_file|text` and **absolute** audio paths.",
                "Run the upstream preparation step, which converts everything into F5-TTS's `raw.arrow` + `duration.json` + `vocab.txt`.",
            ),
            code(
                """python scripts/prepare_kenyan_voices.py \\
    --dataset lyle-mlengineer/kenyan-voices \\
    --out   data/kenyan_voices \\
    --val-ratio 0.1 --seed 42

# -> wavs/*.wav            24 kHz mono, trimmed, loudness-normalised
# -> metadata.csv          audio_file|text   (train rows only)
# -> metadata.all.csv      every row, for evaluation
# -> split.json            train / val lists
# -> stats.json            durations, clips dropped and why

cd F5-TTS
python src/f5_tts/train/datasets/prepare_csv_wavs.py \\
    ../data/kenyan_voices/metadata.csv \\
    data/kenyan_voices_char""",
                "bash",
            ),
            callout(
                "tip",
                "Why 24 kHz here",
                "F5-TTS resamples on load anyway, but pre-resampling once saves minutes of CPU per epoch and removes "
                "a class of sampler bugs. 16 kHz source upsampled to 24 kHz is lossless in the sense that matters: no "
                "information is invented unexpectedly at train time.",
            ),
        ),
        slide(
            "Step 2 - the numbers, and why",
            table(
                ["Setting", "Value", "Reason"],
                ("exp_name", "F5TTS_v1_Base", "Matches Sauti's DiT shape exactly"),
                ("pretrain", "model_last.pt or model.safetensors", "Sauti, not the original base"),
                ("tokenizer", "char + custom vocab", "Latin script; keeps Sauti's token ids aligned"),
                ("learning_rate", "1e-5", "Sauti used 2e-5 on 4.2 h; 75 clips need a gentler push"),
                ("batch_size_per_gpu", "1200 frames", "≈ 12.8 s of audio — fits a T4 next to optimizer state"),
                ("grad_accumulation_steps", "2", "Effective 2400 frames, matching the published recipe"),
                ("epochs", "30", "≈ 40 steps/epoch → ~1200 updates"),
                ("num_warmup_updates", "60", "Soft start; avoids the first-batch shock"),
                ("save_per_updates", "25", "Lets you pick a mid-training winner by ear"),
                ("mixed_precision", "fp16", "T4 has no bf16"),
            ),
            spark(
                ("~40", "steps per epoch"),
                ("~1200", "total updates"),
                ("~25 min", "wall-clock on T4"),
                ("~11 GB", "peak VRAM"),
            ),
        ),
        slide(
            "Step 3 - launch the fine-tune",
            code(
                """cd F5-TTS

accelerate launch --mixed_precision=fp16 \\
  src/f5_tts/train/finetune_cli.py \\
  --exp_name F5TTS_v1_Base \\
  --dataset_name kenyan_voices_char \\
  --tokenizer char \\
  --pretrain ../ckpts/sauti/model_last.pt \\
  --finetune \\
  --learning_rate 1e-5 \\
  --batch_size_per_gpu 1200 \\
  --batch_size_type frame \\
  --max_samples 32 \\
  --grad_accumulation_steps 2 \\
  --epochs 30 \\
  --num_warmup_updates 60 \\
  --save_per_updates 25 \\
  --last_per_updates 100 \\
  --keep_last_n_checkpoints 4 \\
  --max_grad_norm 1.0 \\
  --log_samples

# checkpoints land in F5-TTS/ckpts/kenyan_voices_char/
#   model_25.pt  model_50.pt ...  model_last.pt""",
                "bash",
            ),
            callout(
                "warn",
                "If CUDA runs out of memory",
                "Drop `--batch_size_per_gpu` to 800 and raise `--grad_accumulation_steps` to 3 — the effective batch "
                "stays ~2400 frames and the loss curve barely changes. If it still OOMs, add `--bnb_optimizer` "
                "(8-bit Adam, saves ~2 GB).",
            ),
        ),
        slide(
            "Step 4 - pick the winning checkpoint",
            numbered(
                "Generate the same five Sheng sentences from *every* saved checkpoint and from the base model, same seed, same reference clip.",
                "Listen for: correct Sheng vowels (*ng'* nasal, *ch*), code-switch transitions, and whether the speaker identity survived.",
                "Run the objective comparison (WER/CER and speaker similarity) and keep it beside your notes.",
                "Choose the earliest checkpoint that sounds right, not the latest. Later is usually more overfitted on 75 clips.",
                "Rename the winner to `model_winner.pt` and never regenerate over it.",
            ),
            callout(
                "win",
                "What good looks like",
                "Finetuned WER on Sheng below the base model's, speaker similarity within ~0.05 of the base, and no "
                "regression on plain Swahili regression sentences. If only the first is true, you have overcooked it.",
            ),
            p(
                "A note on EMA. Sauti's `model_last.pt` carries both raw and EMA weights. For a short fine-tune the EMA "
                "is still dominated by pre-trained values, which can make the result sound almost unchanged — so "
                "evaluate both (`use_ema=True` and `use_ema=False`) before you conclude the fine-tune did nothing."
            ),
        ),
        slide(
            "Step 5 - test raw vs finetuned, then publish",
            flow(
                "Base model + Sheng text",
                "Finetuned + same text",
                "ASR both outputs",
                "WER / CER vs input",
                "Speaker similarity",
                "Listen and decide",
            ),
            code(
                """python scripts/evaluate_ab.py \\
    --base  msingiai/sauti-tts-sm \\
    --tuned ckpts/kenyan_voices_char/model_winner.pt \\
    --prompts configs/sheng_prompts.txt \\
    --ref   data/kenyan_voices/refs/speaker_1.wav \\
    --out   reports/ab_report.md"""
                ,
                "bash",
            ),
            bullets(
                "The report lands in `reports/ab_report.md` (and `.json`) with per-sentence audio next to it.",
                "Then: push weights + model card to the Hub, open the Gradio UI, and deploy to Modal — Parts 07 and 08.",
            ),
        ),
    ],
)
