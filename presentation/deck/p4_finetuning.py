"""Part 04 - what fine-tuning is and the four ways to do it."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "finetune",
    "04",
    "What fine-tuning actually is",
    "Full fine-tuning, LoRA, adapters and continued pre-training - and how to choose.",
    doc_intro=[
        p(
            "Fine-tuning means taking a model that already learned something general and continuing training on a "
            "small, specific dataset. You are not starting over - you are nudging a good solution towards your "
            "corner of the problem. The important choices are *how much* of the model to unfreeze and *how gently* to "
            "push it."
        )
    ],
    slides=[
        slide(
            "Pre-training, fine-tuning, prompting",
            table(
                ["", "Pre-training", "Fine-tuning", "Prompting"],
                ("Data", "Billions of tokens / thousands of hours", "Minutes to hours of your own", "None"),
                ("Cost", "GPU-months", "Minutes to hours on one T4", "≈ zero"),
                ("Changes weights?", "Yes, from random", "Yes, from a trained start", "No"),
                ("Teaches", "Language, acoustics, general ability", "Accent, register, a specific voice or domain", "Behaviour for one request"),
                ("Risk", "Huge, expensive", "Overfitting, forgetting", "Prompt can't fix pronunciation"),
            ),
            p(
                "Prompting cannot teach a model a sound it has never produced. If Sheng *ng'* and code-switched "
                "*ku-charge* come out wrong every time, no prompt will fix it. That is the moment fine-tuning earns its cost."
            ),
        ),
        slide(
            "Four ways to fine-tune",
            kv(
                (
                    "Full fine-tuning",
                    "Every parameter updates. Best quality ceiling, needs the optimizer state in memory (≈ 4× model size in fp32), highest forgetting risk. Sauti was made this way.",
                ),
                (
                    "LoRA (low-rank adaptation)",
                    "Freeze the original weights, learn two small matrices per layer (rank r ≪ dim) whose product is added to the weight. ~0.1-1% trainable params, tiny checkpoints, quick to train. MsingiAI's Sauti TTS v2 is LoRA on Chatterbox.",
                ),
                (
                    "Adapters",
                    "Insert small bottleneck modules between layers. Similar appeal to LoRA, slightly slower at inference, easy to swap per language.",
                ),
                (
                    "Continued pre-training",
                    "Keep training on a large in-domain corpus (e.g. 100 h of Swahili) before a small targeted fine-tune. What you do when the base model has never heard the language at all.",
                ),
            ),
            code(
                """# LoRA, in four lines of arithmetic
W_new = W_frozen + B @ A          # A: (r, d_in)  B: (d_out, r)  r = 8..64
                                  # initialise A ~ N(0, σ), B = 0  -> starts as a no-op

# full fine-tune: 337,096,836 trainable parameters, ~5.4 GB checkpoint
# LoRA r=16:         ~2,600,000 trainable parameters, ~10 MB checkpoint""",
                "python",
            ),
        ),
        slide(
            "Choosing, given 75 clips and one T4",
            bullets(
                "**Fine-tune gently.** Low learning rate (1e-5 to 2e-5), a handful of epochs, several saved checkpoints.",
                "**Freeze what you can afford to freeze.** On a 16 GB T4 the realistic options are full fine-tuning with a small batch, LoRA, or freezing the text encoder and training the DiT only.",
                "**Keep a reference clip fixed** during evaluation. If the reference changes, you are measuring the reference, not the fine-tune.",
                "**Compare against the base model with identical inputs and seeds.** Anything else is vibes.",
            ),
            table(
                ["Approach", "VRAM on T4", "Time for 75 clips", "Sauti support"],
                ("Full fine-tune, 1200 frames", "~11 GB", "20-40 min", "official `finetune_cli.py`"),
                ("Full fine-tune + 8-bit Adam", "~8 GB", "20-40 min", "`--bnb_optimizer` flag"),
                ("LoRA r=16", "~6 GB", "10-20 min", "community F5-TTS-LoRA"),
                ("Frozen encoder, DiT only", "~9 GB", "20-30 min", "manual patch"),
            ),
            callout(
                "tip",
                "Start with the official path",
                "This guide uses upstream `finetune_cli.py`. It is the least surprising, best-documented route, and "
                "every knob in it is one you can explain to someone else.",
            ),
        ),
        slide(
            "Catastrophic forgetting, and how to see it",
            lead(
                "Push a model hard on a narrow dataset and it forgets the rest. Your Sheng model starts excellent on "
                "Sheng and quietly stops being able to say anything else, or loses speaker diversity."
            ),
            numbered(
                "Hold out a validation split from day one and never train on it.",
                "Keep a short list of *regression sentences* - plain Swahili, an English sentence, a number, a name - and generate them at every checkpoint.",
                "Save several checkpoints, not just the last one. The best one is often 60-70% of the way through.",
                "If Sheng improves but plain Swahili collapses, you have overtrained. Lower the learning rate or stop earlier.",
                "Data remedy: mix in 10-20% general Swahili audio alongside the Sheng clips.",
            ),
            callout(
                "warn",
                "The trap with tiny datasets",
                "75 clips × 30 epochs means the model sees each clip 30 times. It will start reproducing individual "
                "recordings - breaths, mic pops, room tone - instead of learning the accent. That is memorisation, and "
                "it sounds great on the training clip and terrible on anything new.",
            ),
        ),
    ],
)
