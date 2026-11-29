"""Part 08 - hosting on Hugging Face and deploying on Modal."""

from .core import bullets, callout, code, flow, kv, lead, numbered, p, part, quote, slide, spark, table

PART = part(
    "deploy",
    "08",
    "Hosting and deployment",
    "Hub weights, a Gradio Space, and a Modal app with its own UI.",
    doc_intro=[
        p(
            "A model that only runs in a Colab cell is a demo. This part puts it somewhere a colleague can reach: "
            "weights and a model card on the Hugging Face Hub, a browser Space for people to try it, and a Modal "
            "deployment with a GPU-backed UI and cold-start-free inference for programme­matic use."
        )
    ],
    slides=[
        slide(
            "Three things to publish",
            table(
                ["Artefact", "Where", "Why"],
                ("Weights + model card", "hf.co/models/<you>/sauti-sheng", "Reproducibility, provenance, download"),
                ("Gradio Space", "hf.co/spaces/<you>/sauti-sheng", "Zero-install demo for anyone with a browser"),
                ("Modal app", "modal.com → https://<you>--sauti-sheng.modal.run", "GPU API + hosted UI for apps"),
            ),
            flow("Train", "Push weights", "Model card", "Space", "Modal API", "Share the link"),
            callout(
                "tip",
                "Order matters",
                "Push the weights first and the Space second. The Space should pull from your Hub repo, not ship a "
                "copy of the checkpoint — otherwise you will update one and forget the other.",
            ),
        ),
        slide(
            "Hugging Face hosting",
            code(
                """# 1. log in (Colab: add your token as a Colab secret)
huggingface-cli login            # or: from huggingface_hub import login; login()

# 2. export an inference-ready checkpoint: EMA weights only, prefix stripped
python scripts/push_to_hub.py \\
  --checkpoint ckpts/kenyan_voices_char/model_winner.pt \\
  --repo  <you>/sauti-sheng \\
  --vocab vocab.txt \\
  --speakers data/kenyan_voices/speakers.json \\
  --refs    data/kenyan_voices/wavs \\
  --report  reports/ab_report.md

# -> uploads model.safetensors (1.3 GB fp32),
#    vocab.txt, config.json, speakers.json, references/, README.md

# 3. Space: create it, then push the three files it needs
#    app.py, requirements.txt, README.md   (all in app/space/)""",
                "bash",
            ),
            bullets(
                "`--private` while you are still experimenting; flip to public with `huggingface-cli repo create` settings once licensing is clear.",
                "A **Space on free CPU** can serve Sauti, but a 337M model on 2 vCPU is slow (~1× real time). A T4 small Space costs credits and is ~0.2× real time.",
                "Put the A/B numbers in the model card. Graders, employers and collaborators all read that table first.",
            ),
        ),
        slide(
            "The Modal deployment",
            code(
                """# app/modal_app.py, in shape
app   = modal.App("sauti-sheng")
vol   = modal.Volume.from_name("sauti-weights", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("ffmpeg", "git")
         .pip_install("torch==2.5.1", "torchaudio", "f5-tts", "vocos",
                      "gradio", "soundfile", "huggingface_hub"))

@app.cls(image=image, gpu="T4", volumes={"/weights": vol},
         timeout=1800, scaledown_window=300)
class Sauti:
    @modal.enter()          # once per container, not per request
    def load(self):
        self.base, self.tuned = load_both_models()

    @modal.method()
    def speak(self, text, voice, model, seed): ...

@app.function(image=image, volumes={"/weights": vol}, max_containers=1)
@modal.asgi_app()
def ui():                   # the same Gradio app as Colab
    return mount_gradio_app(app=FastAPI(), path="/",
                            blocks=build_ui(remote=True))""",
                "python",
            ),
            kv(
                ("modal deploy app/modal_app.py", "Permanent URL, scale-to-zero, GPU T4 billed per second"),
                ("modal serve app/modal_app.py", "Temporary hot-reloading URL while you iterate on the UI"),
                ("modal.Volume", "413 MB - 5.4 GB checkpoints live here, not in the image, so cold starts stay short"),
                ("@modal.enter()", "Loads the model once per container — the difference between 40 s and 0.4 s per request"),
            ),
        ),
        slide(
            "Costs and cold starts, realistically",
            table(
                ["Setup", "Cold start", "Per 10 s of audio", "Good for"],
                ("Colab free T4", "~40 s (download + load)", "~3-5 s", "Experimenting"),
                ("Modal T4, volume cached", "~25 s first, ~0 s warm", "~2-4 s", "Demos and small apps"),
                ("HF Space CPU basic", "~30 s build", "~8-15 s", "A public link that always works"),
                ("HF Space T4 small", "~30 s build", "~2-3 s", "Public demo with GPU"),
            ),
            bullets(
                "Set `scaledown_window=300` so a container survives five idle minutes — that is usually enough to keep a demo warm through a meeting.",
                "Keep the UI container separate from the GPU container if you want the page to load instantly while the GPU warms.",
                "Always `vol.commit()` after writing a checkpoint, or the next container will not see it.",
            ),
            callout(
                "warn",
                "Never bake secrets in",
                "`HF_TOKEN` and any API keys go in `modal.Secret.from_name(...)`. The image is shareable; the secret is not.",
            ),
        ),
    ],
)
