"""Part 05 - MsingiAI's Sauti family and the kenyan-voices dataset."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "sauti",
    "05",
    "MsingiAI Sauti and the data",
    "Four checkpoints, one architecture, and a very honest look at 75 clips of Sheng.",
    doc_intro=[
        p(
            "MsingiAI has released four speech-synthesis checkpoints under the Sauti name, plus ASR models. They are "
            "built on different upstream families, which matters enormously: the fine-tuning recipe, the code and the "
            "hardware budget all follow from which one you pick. We pick `sauti-tts-sm`, the F5-TTS DiT checkpoint, "
            "because it is the only one that trains comfortably on a free T4."
        )
    ],
    slides=[
        slide(
            "The Sauti releases",
            table(
                ["Checkpoint", "Upstream family", "Swahili", "Size", "T4-friendly?"],
                ("msingiai/sauti-tts", "F5-TTS v1 Base (full FT)", "yes", "337M", "yes"),
                ("msingiai/sauti-tts-sm", "F5-TTS v1 Base (EMA, safetensors)", "yes", "337M", "yes — our choice"),
                ("msingiai/sauti_tts_v2", "Chatterbox + LoRA adapter", "yes", "~500M backbone", "inference yes, training no"),
                ("msingiai/dia", "Dia-1.6B + DAC codec", "yes, code-switching", "1.6B", "inference only on 24 GB+"),
                ("msingiai/sauti-asr", "Whisper-family ASR", "yes", "—", "useful for evaluation"),
            ),
            bullets(
                "**sauti-tts** was trained on the Swahili TTS subset of Google WaxalNLP: 1,245 utterances, 4.2 hours, 7 speakers.",
                "Its published recipe: `lr = 2e-5`, 2,000 frames per GPU, 300 warm-up updates, bf16, EMA on, cosine schedule.",
                "**sauti-tts-sm** is the inference-ready export of the same run at update 15,350: EMA weights only, prefix stripped, mel buffers dropped — 337,096,836 parameters.",
            ),
        ),
        slide(
            "Sauti's architecture, exactly",
            kv(
                ("Model type", "F5-TTS v1 Base — conditional flow matching (CFM) over a DiT backbone"),
                ("DiT config", "dim 1024 · depth 22 layers · 16 attention heads · ff_mult 2 · text_dim 512 · 4 conv layers"),
                ("Text side", "Character vocabulary + pinyin entries, `vocab.txt`, token id 0 = space"),
                ("Audio side", "24 kHz target, 100 mel channels, hop 256, win 1024, n_fft 1024 → 93.75 frames/s"),
                ("Vocoder", "Vocos (mel → waveform), shipped with the F5-TTS stack"),
                ("Conditioning", "text tokens + a reference clip and its transcript (zero-shot cloning)"),
                ("Files", "model.safetensors · vocab.txt · speakers.json · references/*.wav · config.json"),
            ),
            code(
                """# what config.json in sauti-tts-sm says, decoded
{"model_type": "f5_tts_dit",
 "model_cfg": {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2,
               "text_dim": 512, "conv_layers": 4},
 "mel_spec_type": "vocos", "target_sample_rate": 24000,
 "use_ema": true, "inference_weight_file": "model.safetensors"}
# 337,096,836 parameters — exactly the F5TTS_v1_Base shape,
# so upstream finetune_cli.py --exp_name F5TTS_v1_Base just works.""",
                "json",
            ),
        ),
        slide(
            "The dataset: 75 clips of real Sheng",
            table(
                ["Field", "Value"],
                ("Repository", "huggingface.co/datasets/lyle-mlengineer/kenyan-voices"),
                ("Rows", "75"),
                ("Columns", "`audio` (16 kHz) · `text` (transcript)"),
                ("Size", "≈ 97 MB down / 100 MB unpacked (≈ 52 minutes of audio)"),
                ("Format", "single parquet file, `data/train-00000-of-00001.parquet`"),
                ("Content", "podcast-style code-switched Swahili/English — i.e. Sheng"),
            ),
            code(
                """# three real transcripts from the dataset
"Onjiri unataka ku-charge? Simu? By the way nimebaki na moto kidogo,
 naona ni kama inafaa i-charge-iwe. Hmm. Mhhm. Tuende nikaku-charge-ie."

"It is better to ask for forgiveness than to ask for permission.
 Unanielewa tuko sawa? Acha ni-repeat tena."

"But najua akili yenu imeenda huko kwingine. Huko kwingine pia
 it is better to ask for forgiveness." """,
                "text",
            ),
            callout(
                "note",
                "What the transcripts tell us",
                "Hyphenated Sheng verbs (*ku-charge*, *i-charge-iwe*), filler tokens (*Hmm*, *Mhhm*), and full English "
                "sentences inside Swahili turns. All three need handling before training — see the normalisation step.",
            ),
        ),
        slide(
            "Honest constraints of this dataset",
            bullets(
                "**75 clips is small.** It can shift an accent. It cannot teach a language, a new voice, or broad Sheng coverage.",
                "**No speaker column.** Some clips are the same speaker; treat the set as a single-ish voice to be safe.",
                "**Long clips.** F5-TTS silently drops anything over 30 s (`0.3 <= duration <= 30` in `CustomDataset`), so trim in preparation and count your losses.",
                "**Wild audio.** Podcast recordings contain laughter, overlaps and room tone. Trim silence, normalise loudness, and listen to ten clips before committing.",
                "**Licensing.** Check the dataset and dataset-source terms before publishing weights publicly; the model card must state provenance.",
            ),
            callout(
                "warn",
                "Scale up before you scale out",
                "If the fine-tune sounds thin, the fix is more data, not more epochs. Google WaxalNLP (Swahili, CC-BY-4.0), "
                "Common Voice Swahili, and the MsingiAI ASR training corpora are the obvious additions. Mixing 20% "
                "general Swahili with 80% Sheng also protects against forgetting.",
            ),
        ),
    ],
)
