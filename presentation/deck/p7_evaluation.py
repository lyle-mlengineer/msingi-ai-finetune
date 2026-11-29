"""Part 07 - evaluation, and Part 08 is deployment."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "eval",
    "07",
    "Measuring it: raw vs fine-tuned",
    "Three numbers and one pair of ears, with the exact commands.",
    doc_intro=[
        p(
            "A TTS fine-tune can be evaluated badly or well. Badly is playing two clips and saying the second sounds "
            "better. Well is fixing the text, the seed and the reference clip, then measuring intelligibility, voice "
            "similarity and quality, and finally listening with the numbers in front of you."
        )
    ],
    slides=[
        slide(
            "The measurement panel",
            table(
                ["Metric", "Question it answers", "How we compute it", "Target"],
                ("WER", "Did the words come out?", "Whisper transcribes the generated audio, compare to the input text", "lower than base"),
                ("CER", "Did the *sounds* come out?", "Same, at character level — kinder to Swahili morphology", "lower than base"),
                ("Speaker similarity", "Is it still the same person?", "ECAPA-TDNN embeddings, cosine vs the reference clip", "≥ base − 0.05"),
                ("UTMOS", "Does it sound clean?", "Neural MOS predictor on the raw waveform", "≥ base"),
                ("RTF", "Is it deployable?", "generation seconds ÷ audio seconds", "< 1.0 on T4"),
            ),
            code(
                """# the pipeline, in order
generated.wav ──► Whisper (ASR) ──► transcript ──► WER / CER against the prompt
generated.wav ──► ECAPA-TDNN ─────► embedding ──► cosine vs reference embedding
generated.wav ──► UTMOS ──────────► a MOS-like score in [1, 5]""",
                "text",
            ),
            callout(
                "note",
                "Swahili inflates WER",
                "Agglutinative morphology means one wrong prefix breaks a whole word. MsingiAI's own Sauti TTS v2 model "
                "card reports exactly this and leads with CER. Do the same: CER is the headline, WER is context.",
            ),
        ),
        slide(
            "Run the comparison",
            code(
                """python scripts/evaluate_ab.py \\
  --base  msingiai/sauti-tts-sm \\
  --tuned ckpts/kenyan_voices_char/model_winner.pt \\
  --prompts configs/sheng_prompts.txt \\
  --ref   data/kenyan_voices/refs/speaker_1.wav \\
  --ref-text "Wakati wa asubuhi jua huonekana likiwa na rangi ya manjano..." \\
  --asr   openai/whisper-small \\
  --nfe   32 --seed 42 \\
  --out   reports/ab_report.md

# writes:
#   reports/ab_report.md      human-readable table + verdict
#   reports/ab_report.json    machine-readable, for a slide or a dashboard
#   reports/audio/base/*.wav  audits: base model outputs
#   reports/audio/tuned/*.wav audits: fine-tuned outputs""",
                "bash",
            ),
            bullets(
                "Same prompt, same seed, same reference clip, same solver steps for both models — otherwise the comparison is meaningless.",
                "Run it on the **validation prompts**, never the training transcripts. Otherwise you are measuring memorisation.",
                "Keep the ASR judge fixed across runs. Switching to `whisper-large-v3` mid-project changes your numbers more than your model does.",
            ),
        ),
        slide(
            "Reading the report honestly",
            kv(
                ("CER drops, similarity holds", "The win you wanted. Ship it."),
                ("CER drops, similarity collapses", "You taught a new accent but lost the voice. Lower the learning rate, fewer epochs, or freeze the speaker path."),
                ("Both flat", "The fine-tune did nothing visible. Check that the checkpoint actually loaded (compare file hashes), and that EMA is not masking it."),
                ("CER rises, audio sounds clearer", "The ASR judge dislikes Sheng. Look at the transcripts: pulling in a Sheng-aware judge or scoring by hand is fairer."),
            ),
            quote(
                "If the numbers and your ears disagree, trust your ears for the product decision and then find out why the numbers lie. Usually the metric is wrong, not the audio.",
                "Evaluation rule of thumb",
            ),
            callout(
                "win",
                "Deliverable",
                "The `reports/ab_report.md` is what you attach to a model card, a client demo or a PR. It is the difference "
                "between “I fine-tuned a model” and “here is what improved”.",
            ),
        ),
    ],
)
