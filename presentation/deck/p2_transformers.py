"""Part 02 - tokenization, embeddings, attention, sampling, transformers."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "transformers",
    "02",
    "Inside a transformer: tokens to sound",
    "Tokenization, embeddings, attention and sampling - explained with Swahili examples.",
    doc_intro=[
        p(
            "A neural network cannot read letters or hear sound. Everything must become numbers first. This part walks "
            "the exact path a sentence like *“Niaje, uko sawa?”* takes through a modern model, so that when you meet "
            "`vocab.txt`, `mel` and `temperature` later they are not magic words."
        )
    ],
    slides=[
        slide(
            "Step 1 - Tokenization: text becomes integers",
            lead(
                "Tokenization splits a string into the units a model has a slot for. The vocabulary is the list of all "
                "known units; the token id is the position in that list."
            ),
            table(
                ["Strategy", "“Niaje, uko sawa?” becomes", "Used by"],
                ("Character", "N i a j e ,   u k o   s a w a ?", "F5-TTS (chars + pinyin)"),
                ("Word", "Niaje | , | uko | sawa | ?", "older TTS front-ends"),
                ("Subword (BPE)", "Ni | aj | e | , | u | ko | saw | a | ?", "GPT, Llama, Whisper"),
                ("Byte", "[0x4E, 0x69, 0x61 ...]", "ByT5, byte fallback"),
            ),
            bullets(
                "F5-TTS - the model family behind Sauti - uses a **character-level vocabulary with pinyin entries**, stored as `vocab.txt`. One line per token, id = line number.",
                "Unknown characters fall back to id `0`, which is reserved for the space character. This is why **text normalisation matters**: an odd character silently becomes a space.",
                "Sheng is friendly to character tokenization because it is Latin script; `ku-charge` tokenizes cleanly if you keep the hyphen in the vocab.",
            ),
            callout(
                "note",
                "Swahili morphology, in one line",
                "Swahili glues meaning together - *ni-na-ku-penda* is five units of meaning in one word. Subword "
                "tokenizers handle this well; character tokenizers handle it trivially.",
            ),
        ),
        slide(
            "Step 2 - Embeddings: integers become meaning",
            lead(
                "Each token id looks up a row in a big table. That row is a vector - a list of numbers - and training "
                "arranges the table so that tokens used in similar ways end up with similar vectors."
            ),
            code(
                """token ids        [ 412,  88, 901,  12 ]
                    |      |     |     |
embedding table  ->  [v412][v88][v901][v12]      each v is a 512-number vector
                    |      |     |     |
                 + position      + position         position tells the model the order
                    |      |     |     |
                    =  the input matrix the transformer reads""",
                "text",
            ),
            bullets(
                "**Dimension** (`text_dim = 512` in Sauti) is the width of those vectors. Wider = more capacity, slower.",
                "The embedding table is *learned*, not hand-made. Nobody writes the vector for “sawa”; gradient descent finds it.",
                "**Positional information** is added because attention on its own has no sense of order - “sawa uko” and “uko sawa” would look identical.",
                "In speech models there is a second embedding layer for **audio frames**, so text and sound live in the same number space.",
            ),
        ),
        slide(
            "Step 3 - Attention: every token looks at every other token",
            lead(
                "Attention lets one token pull information from the tokens that matter to it. It is how a model knows "
                "that in “Niaje, uko sawa?”, the *uko* belongs to *we* and not to the previous sentence."
            ),
            flow("Query (what am I looking for?)", "Key (what do I offer?)", "Match scores → softmax", "Weighted sum of Values"),
            code(
                """Q = X · Wq      K = X · Wk      V = X · Wv
scores   = Q · Kᵀ / √d          # similarity of every token to every token
weights  = softmax(scores)      # each row sums to 1 = a share of attention
output   = weights · V          # each token now carries context

# multi-head: 16 heads in Sauti, each learning a different kind of relation,
# then concatenated. depth 22 blocks of this, stacked.""",
                "python",
            ),
            kv(
                ("Self-attention", "Tokens of one sequence attend to each other. Used inside the text encoder and inside the audio transformer."),
                ("Cross-attention", "Audio frames attend to text tokens - this is how the sound is tied to the words."),
                ("Causal mask", "A token may only look backwards. Needed for generation, because the future does not exist yet."),
                ("Cost", "Attention grows with the square of sequence length - a 30-second clip is expensive in a way a 10-second clip is not."),
            ),
        ),
        slide(
            "Step 4 - Sampling: how a model chooses its next output",
            lead(
                "A trained model outputs a probability for every possible next token or frame. Picking one is the "
                "decoder's job, and the choice changes the personality of the output."
            ),
            table(
                ["Strategy", "What it does", "Effect on speech"],
                ("Greedy / argmax", "Always the most likely option", "Safe, flat, can loop"),
                ("Temperature", "Divides logits before softmax: low = sharp, high = wild", "F5-TTS default 0.8; high values add artefacts"),
                ("Top-k", "Sample only from the k most likely", "Cuts nonsense outliers"),
                ("Top-p / nucleus", "Sample from the smallest set summing to p", "Adapts the cut per step"),
                ("Random seed", "Fixes the draw", "Same seed + same text = same audio"),
            ),
            code(
                """logits   [2.1, 0.4, 1.9, ...]      raw scores from the model
logits / T                          temperature: T=0.5 sharper, T=1.5 flatter
softmax                             probabilities that sum to 1
keep top-k / top-p                  discard the long tail
sample                              draw one token, append, repeat

# F5-TTS is not sampled token by token - it integrates a flow ODE over
# ~32 solver steps. Same knob, different maths: steps, cfg_strength.""",
                "text",
            ),
        ),
        slide(
            "The transformer block, drawn once",
            flow("Input", "Self-attention", "+ residual", "Feed-forward", "+ residual & norm", "Next block"),
            bullets(
                "**Residual connections** (`x + f(x)`) let gradients flow through 22 stacked blocks without vanishing. This is what made deep networks trainable.",
                "**Normalisation** keeps activations in a sane range so learning rates behave.",
                "**Feed-forward** (the `ff_mult=2` in Sauti's config) is where most parameters and most “knowledge” live.",
                "**Stacking** is the whole trick: one block learns local patterns, deep blocks learn grammar, prosody and speaker identity.",
            ),
            callout(
                "tip",
                "Encoders vs decoders",
                "A *decoder* is causally masked and generates left to right (GPT, Llama). An *encoder* sees the whole "
                "sequence at once (BERT, the F5-TTS text encoder). Speech synthesis uses both plus a decoder that "
                "denoises the whole clip in parallel.",
            ),
        ),
        slide(
            "LLMs and TTS models are cousins, not twins",
            table(
                ["", "Large language model", "TTS model (F5-TTS / Sauti)"],
                ("Predicts", "Next text token", "A whole mel-spectrogram, denoised in parallel"),
                ("Unit of output", "~1 token ≈ 0.75 word", "100 mel bins × 93.75 frames/second"),
                ("Direction", "Strictly left to right", "Non-autoregressive: all frames at once"),
                ("Length", "Grows token by token", "Fixed by the reference + text length"),
                ("Speed driver", "Tokens/second", "Solver steps, clip length, GPU"),
                ("Your data for fine-tuning", "Text pairs", "Audio + exact transcript pairs"),
            ),
            p(
                "One consequence: a TTS fine-tune is judged by *how it sounds*, not by perplexity. Numbers like WER, "
                "UTMOS and speaker similarity stand in for “does it sound right”."
            ),
        ),
    ],
)
