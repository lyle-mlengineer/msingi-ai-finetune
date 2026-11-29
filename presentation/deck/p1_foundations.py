"""Part 01 - what AI and machine learning actually are."""

from .core import bullets, callout, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "foundations",
    "01",
    "Foundations: what AI is really doing",
    "Models, data, loss and learning - with no maths you have to memorise.",
    doc_intro=[
        p(
            "Before touching a checkpoint or a notebook, you need four ideas: a model is a function with "
            "adjustable numbers, data is examples of the job done correctly, a loss measures how wrong the model "
            "is, and training is the loop that nudges the numbers to make the loss smaller. Everything else in this "
            "guide - attention, tokenization, LoRA, T4 memory budgets - is detail hanging off those four ideas."
        )
    ],
    slides=[
        slide(
            "Three words people mix up",
            lead(
                "Artificial intelligence is the goal, machine learning is one way to reach it, and deep learning is "
                "one kind of machine learning. Text to speech sits inside deep learning."
            ),
            kv(
                ("Artificial intelligence", "Any system that does something we associate with intelligence - a rule-based chatbot counts."),
                ("Machine learning", "A system that improves at a task by looking at examples, instead of being told the rules."),
                ("Deep learning", "Machine learning with neural networks that have many layers stacked up."),
                ("Generative model", "A model that produces new content - text, images, audio - that was never in the training data."),
            ),
            callout(
                "note",
                "Why this matters for you",
                "A TTS model is not a recording library. It learned a mapping from text to sound, and you are about to "
                "teach it a mapping for a dialect it has never heard.",
            ),
        ),
        slide(
            "Learning from examples, in one loop",
            lead("Every model in this guide - Whisper, GPT, F5-TTS - is trained with the same five-step loop."),
            flow(
                "Take a batch of examples",
                "Predict an answer",
                "Measure the error (loss)",
                "Nudge the weights downhill",
                "Repeat ~100k times",
            ),
            bullets(
                "**Prediction** - the model runs forward and outputs something: a class, a token, a spectrogram.",
                "**Loss** - one number saying how far the prediction was from the truth. Lower is better.",
                "**Gradient** - the derivative of the loss with respect to every weight: which way, and how hard, to push each number.",
                "**Update** - the optimiser (Adam, usually) moves every weight a small step along that slope.",
                "**Repeat** - a full pass over the data is an *epoch*; one weight update is a *step*.",
            ),
        ),
        slide(
            "The four things you actually tune",
            bullets(
                "**Learning rate** - how big each step is. Too big and the model bounces around; too small and it never gets anywhere.",
                "**Batch size** - how many examples are averaged into one step. Bigger batches give smoother gradients and need more memory.",
                "**Epochs / steps** - how long you train. More is not better: past a point the model memorises instead of generalising.",
                "**Data** - the most powerful knob of all. Doubling clean data usually beats doubling training time.",
            ),
            spark(
                ("1e-5", "typical fine-tuning learning rate"),
                ("2400", "frames per step in a F5-TTS recipe"),
                ("337M", "parameters in Sauti"),
                ("16 GB", "VRAM on a free Colab T4"),
            ),
            callout(
                "tip",
                "The one habit to build",
                "Always keep a validation set the model never trains on. Training loss going down while validation loss "
                "goes up is the definition of overfitting, and it is the single most common reason a fine-tune sounds "
                "worse than the base model.",
            ),
        ),
        slide(
            "Train, validation, test - and why 75 clips is tight",
            table(
                ["Split", "Job", "Rule of thumb"],
                ("Train", "The only data the optimiser sees", "80-90%"),
                ("Validation", "Pick the best checkpoint, tune hyper-parameters", "5-10%"),
                ("Test", "Report numbers once, at the end", "5-10%"),
            ),
            bullets(
                "The `kenyan-voices` dataset has **75 clips**. A 90/10 split leaves ~67 training clips and 8 for validation.",
                "That is enough to *shift the accent* of an already-Swahili model. It is not enough to teach a language from scratch.",
                "Never report a metric computed on data you trained on - the model has seen the answer.",
            ),
            callout(
                "warn",
                "Small data rule",
                "With 75 clips, prefer a low learning rate, few epochs and multiple saved checkpoints. You will pick the "
                "winner by ear, then confirm it with numbers.",
            ),
        ),
    ],
)
