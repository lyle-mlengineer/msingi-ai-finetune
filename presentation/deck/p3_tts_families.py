"""Part 03 - how text-to-speech works and the five families of TTS."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "tts",
    "03",
    "How text-to-speech works",
    "Waveforms, spectrograms, vocoders - then the five TTS families and where Sauti sits.",
    doc_intro=[
        p(
            "Text to speech is a translation problem: symbols in, air pressure out. Because audio is enormous "
            "(24,000 numbers per second), every practical TTS system compresses the target into something smaller - "
            "mel frames or codec tokens - generates that, and decompresses at the end. Knowing which of the five "
            "families a checkpoint belongs to tells you what fine-tuning it will feel like."
        )
    ],
    slides=[
        slide(
            "The standard TTS pipeline",
            flow("Text", "Normalise & tokenize", "Acoustic model", "Mel spectrogram", "Vocoder", "Waveform"),
            bullets(
                "**Normalisation** - numbers to words, abbreviations expanded, punctuation tidied, casing fixed. In Swahili and Sheng this is where `4` becomes *nne* and `ku-charge` stays one word.",
                "**Acoustic model** - the neural network. It predicts 100 mel channels per frame, ~94 frames per second at 24 kHz. One second of speech ≈ 9,400 numbers instead of 24,000.",
                "**Vocoder** - turns the mel picture back into a waveform. F5-TTS uses **Vocos**; older models used HiFi-GAN or WaveNet.",
                "**Why the detour** - a mel spectrogram throws away phase and fine detail, which is exactly the part that is hard to predict and easy to reconstruct. It makes the learning problem far easier.",
            ),
            spark(
                ("16,000", "samples/s in kenyan-voices"),
                ("24,000", "samples/s Sauti outputs"),
                ("100", "mel channels"),
                ("93.75", "mel frames per second"),
            ),
        ),
        slide(
            "Family 1 & 2 - the classics",
            kv(
                (
                    "Concatenative",
                    "1990s-2000s. Splice recorded diphones together. Robotic seams, needs hours of studio audio, still used in embedded chips. Not a neural model at all.",
                ),
                (
                    "Parametric / statistical",
                    "HMM-based. Model the spectrum statistically and resynthesise. Very small footprint, very buzzy. Effectively history.",
                ),
            ),
            p("Both are worth knowing because they explain why early TTS sounded like a robot: no model of prosody, just matching and smoothing."),
        ),
        slide(
            "Family 3 - end-to-end neural: VITS, FastSpeech, Piper",
            flow("Text encoder", "Duration predictor", "Decoder / flow", "HiFi-GAN vocoder"),
            bullets(
                "**FastSpeech 1/2** - non-autoregressive, predicts a duration for every phoneme, so it is fast and stable. Needs an external aligner (a teacher model) to know durations during training.",
                "**VITS / Piper** - end-to-end: text directly to waveform with a variational autoencoder, a normalising flow and adversarial training. Piper runs on a Raspberry Pi in real time.",
                "**Strengths** - tiny, fast, deterministic, easy to host.",
                "**Weaknesses** - one voice per model, no zero-shot cloning, flat emotion. English-centric pronunciation rules need real work per language.",
            ),
            callout(
                "note",
                "Where this family still wins",
                "Offline, embedded, high-volume narration where latency and cost beat expressiveness. Piper is the default "
                "for many African-language pilots for exactly that reason.",
            ),
        ),
        slide(
            "Family 4 - neural audio codec + language model",
            flow("Audio codec → discrete tokens", "Transformer LM over tokens", "Codec decoder", "Waveform"),
            bullets(
                "**How it works** - a codec (EnCodec, DAC, SoundStream) compresses audio to a few hundred discrete tokens per second. Then a normal transformer language model - the same architecture as GPT - is trained to predict the next token. Speech becomes a text-like problem.",
                "**Members** - VALL-E (2023, zero-shot cloning from a 3-second clip), Bark, Tortoise, XTTS-v2, Dia, **Chatterbox** (which MsingiAI's Sauti TTS v2 uses), CosyVoice, Sesame CSM.",
                "**Strengths** - superb zero-shot voice cloning, expressive, handles code-switching because the tokenizer is acoustic not phonetic. This is why MsingiAI shipped a **Chatterbox LoRA** for code-switching.",
                "**Weaknesses** - autoregressive, so it can hallucinate words, loop, or drift; slower; the token stream is long, so it is expensive per second of audio.",
            ),
        ),
        slide(
            "Family 5 - diffusion and flow matching",
            flow("Text + reference audio", "Noisy mel + timestep", "DiT denoises", "Clean mel", "Vocos vocoder"),
            bullets(
                "**Diffusion** (Grad-TTS, 2021) learns to reverse a noising process: start from noise, denoise in steps until a mel appears.",
                "**Flow matching / optimal-transport CFM** (Matcha, E2-TTS, **F5-TTS**) replaces the noising schedule with a straight-line velocity field, so it converges in far fewer steps and is easier to train.",
                "**Architecture** - a **DiT** (Diffusion Transformer) with AdaLN conditioning on the timestep. F5-TTS conditions on (a) the text tokens and (b) a *reference audio + its transcript* - which is what gives it zero-shot cloning.",
                "**Non-autoregressive** - the entire clip is denoised in parallel, so nothing can loop or hallucinate words, and length is predictable.",
                "**Weakness** - a fixed solver-step cost per generation (Sauti default ≈ 32), and the output length is inferred from text plus reference pacing.",
            ),
            callout(
                "win",
                "This is Sauti's family",
                "`msingiai/sauti-tts-sm` is a fine-tuned **F5-TTS v1 Base**: a 337M-parameter DiT (dim 1024, depth 22, "
                "16 heads) with a Vocos vocoder at 24 kHz. Every fine-tuning decision in this guide follows from that.",
            ),
        ),
        slide(
            "The five families side by side",
            table(
                ["Family", "Example", "Latency", "Cloning", "Fine-tune cost on T4"],
                ("Concatenative", "Festival", "tiny", "no", "n/a - not neural"),
                ("End-to-end NAR", "Piper, VITS, FastSpeech", "very low", "no", "minutes, but rigid"),
                ("Codec LM", "XTTS, Chatterbox, Dia", "high", "excellent", "days - needs real data"),
                ("Diffusion / flow", "F5-TTS, Matcha, E2-TTS", "medium", "excellent", "30 min - 4 h"),
                ("Hybrid (LM + flow)", "VALL-E 2, CosyVoice 2", "medium", "excellent", "heavier"),
            ),
        ),
        slide(
            "Zero-shot cloning vs fine-tuning",
            kv(
                (
                    "Zero-shot (inference only)",
                    "Give the model a 3-10 second reference clip plus its transcript, and it copies the timbre. F5-TTS does this with no training. Free, instant, no data needed.",
                ),
                (
                    "Fine-tuning (what we do)",
                    "Change the weights so the model's *default* pronunciation, prosody and accent drift towards your data. Needed when zero-shot keeps mangling Sheng words.",
                ),
            ),
            p(
                "A useful rule: if the base model pronounces your words correctly but sounds like the wrong person, "
                "you need a better reference clip. If it pronounces your words wrongly, you need fine-tuning."
            ),
            quote(
                "Sheng is not a broken Swahili. It is a register with its own phonology - ‘dishi’, ‘mbogi’, ‘sare’, ‘we ni fala’. A Swahili model has to be taught that register.",
                "Why this project exists",
            ),
        ),
    ],
)
