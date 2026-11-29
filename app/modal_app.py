"""Deploy Sauti ya Sheng on Modal: a GPU-backed API plus its own web UI.

    modal serve app/modal_app.py     # temporary URL, hot reload while iterating
    modal deploy app/modal_app.py    # permanent URL

Before the first deploy, put the weights on the volume once:

    modal run app/modal_app.py::upload --src ckpts/kenyan_voices_char

Layout expected on the volume (default name "sauti-weights"):

    /weights/base/model.safetensors     msingiai/sauti-tts-sm (or let the app download it)
    /weights/base/vocab.txt
    /weights/tuned/model_winner.pt      your fine-tune
    /weights/tuned/vocab.txt
    /weights/refs/speakers.json         written by scripts/prepare_kenyan_voices.py
    /weights/refs/*.wav
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = os.environ.get("SAUTI_APP_NAME", "sauti-sheng")
VOLUME_NAME = os.environ.get("SAUTI_VOLUME", "sauti-weights")
WEIGHTS = Path("/weights")
HERE = Path(__file__).resolve().parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# --------------------------------------------------------------------------
# Image. torch is pinned because F5-TTS is sensitive to torchaudio ABI.
# --------------------------------------------------------------------------
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "numpy<2.1",
        "soundfile",
        "librosa",
        "cached_path",
        "vocos",
        "ema_pytorch",
        "huggingface_hub[hf_transfer]",
        "pydub",
        "transformers",
        "accelerate",
    )
    .pip_install("f5-tts")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "SAUTI_BASE_CKPT": str(WEIGHTS / "base" / "model.safetensors"),
            "SAUTI_BASE_VOCAB": str(WEIGHTS / "base" / "vocab.txt"),
            "SAUTI_TUNED_CKPT": str(WEIGHTS / "tuned" / "model_winner.pt"),
            "SAUTI_TUNED_VOCAB": str(WEIGHTS / "tuned" / "vocab.txt"),
            "SAUTI_REFS_DIR": str(WEIGHTS / "refs"),
        }
    )
    .add_local_dir(str(HERE), remote_path="/root/app")
)

ui_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("gradio==5.9.1", "fastapi[standard]", "soundfile", "numpy")
    .add_local_dir(str(HERE), remote_path="/root/app")
)

VOLUMES = {str(WEIGHTS): vol}


# --------------------------------------------------------------------------
# GPU inference
# --------------------------------------------------------------------------
@app.cls(
    image=gpu_image,
    gpu=os.environ.get("SAUTI_GPU", "T4"),
    volumes=VOLUMES,
    timeout=60 * 30,
    scaledown_window=60 * 5,   # keep a warm container for 5 idle minutes
    max_containers=2,
)
class Sauti:
    @modal.enter()
    def load(self):
        """Runs once per container - not per request. This is the whole trick."""
        sys.path.insert(0, "/root/app")
        from engine import ABEngine  # noqa: E402

        self.ab = ABEngine()
        self.ab.warmup()
        print("models loaded", "tuned=", self.ab.has_tuned())

    @modal.method()
    def speak(self, text: str, voice_file: str, voice_text: str, nfe: int, cfg: float,
              speed: float, seed: int, which: str) -> dict:
        out = self.ab.speak(
            which=which,
            text=text,
            ref_file=voice_file,
            ref_text=voice_text,
            nfe=int(nfe),
            cfg=float(cfg),
            speed=float(speed),
            seed=int(seed),
        )
        payload = {}
        for key, res in out.items():
            payload[key] = None if res is None else {
                "wav_b64": __import__("base64").b64encode(res.to_wav_bytes()).decode(),
                "summary": res.summary(),
            }
        return payload

    @modal.method()
    def voices(self) -> list:
        sys.path.insert(0, "/root/app")
        from engine import load_voices  # noqa: E402

        return load_voices(WEIGHTS / "refs")

    @modal.method()
    def status(self) -> dict:
        return {
            "base": os.environ.get("SAUTI_BASE_CKPT"),
            "tuned": os.environ.get("SAUTI_TUNED_CKPT"),
            "tuned_present": self.ab.has_tuned(),
            "device": self.ab.base.device,
            "load_seconds": round(self.ab.base.load_seconds, 1),
        }


# --------------------------------------------------------------------------
# Web UI (CPU container that calls the GPU container)
# --------------------------------------------------------------------------
@app.function(image=ui_image, volumes=VOLUMES, max_containers=1, timeout=60 * 30)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def ui():
    sys.path.insert(0, "/root/app")
    import base64
    import tempfile

    import gradio as gr
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app

    from app import build_ui  # noqa: E402  (app/app.py on the image)
    from engine import load_voices  # noqa: E402

    voices = load_voices(WEIGHTS / "refs")
    voice_map = {v["label"]: v for v in voices}

    def generate(text, voice_label, nfe, cfg, speed, seed, which, ref_upload, ref_text_override):
        if ref_upload:
            ref_file = ref_upload if isinstance(ref_upload, str) else ref_upload.name
            ref_text = (ref_text_override or "").strip() or voice_map.get(voice_label, {}).get("text", "")
        else:
            v = voice_map.get(voice_label)
            if v is None:
                raise gr.Error(f"Unknown voice {voice_label!r}")
            ref_file, ref_text = v["file"], (ref_text_override or v["text"]).strip()

        payload = Sauti().speak.remote(
            text, ref_file, ref_text, int(nfe), float(cfg), float(speed), int(seed), which
        )

        paths = {"base": None, "tuned": None}
        rows = []
        labels = {"base": "base · Sauti", "tuned": "fine-tuned · Sheng"}
        for key, item in payload.items():
            if not item:
                continue
            tmp = Path(tempfile.mkstemp(suffix=".wav", prefix=f"{key}_")[1])
            tmp.write_bytes(base64.b64decode(item["wav_b64"]))
            paths[key] = str(tmp)
            s = item["summary"]
            rows.append(
                f"| {labels[key]} | {s['audio_s']} s | {s['wall_s']} s | {s['rtf']} | {s['seed']} | {s['nfe']} |"
            )

        info = "| Model | Audio | Wall time | RTF | Seed | nfe |\n|---|---|---|---|---|---|\n" + "\n".join(rows)
        info += f"\n\n**Text** · {text}\n\n**Reference transcript** · {ref_text[:160]}"
        return paths["base"], paths["tuned"], info

    return mount_gradio_app(
        app=FastAPI(),
        blocks=build_ui(generate=generate, voices_dir=WEIGHTS / "refs"),
        path="/",
    )


# --------------------------------------------------------------------------
# JSON API for apps (separate from the UI)
# --------------------------------------------------------------------------
@app.function(image=ui_image, timeout=60 * 5)
@modal.fastapi_endpoint(method="POST", docs=True)
def api_speak(item: dict):
    """POST {"text": "...", "which": "both"} -> base64 wavs + timings."""
    import base64

    payload = Sauti().speak.remote(
        item.get("text", ""),
        item.get("ref_file", str(WEIGHTS / "refs" / "speaker_1.wav")),
        item.get("ref_text", ""),
        int(item.get("nfe", 32)),
        float(item.get("cfg", 2.0)),
        float(item.get("speed", 1.0)),
        int(item.get("seed", 42)),
        item.get("which", "base"),
    )
    return payload


# --------------------------------------------------------------------------
# Upload weights from your machine
# --------------------------------------------------------------------------
@app.local_entrypoint()
def upload(src: str = "ckpts/kenyan_voices_char", refs: str = "data/kenyan_voices/refs",
           base: str = ""):
    """modal run app/modal_app.py::upload --src ckpts/kenyan_voices_char"""
    put = []

    src_path = Path(src)
    if src_path.is_dir():
        winner = src_path / "model_winner.pt"
        ckpt = winner if winner.exists() else src_path / "model_last.pt"
        if ckpt.exists():
            put.append((ckpt, "tuned/model_winner.pt"))
        vocab = Path("F5-TTS/data/kenyan_voices_char/vocab.txt")
        for cand in (vocab, Path("vocab.txt")):
            if cand.exists():
                put.append((cand, "tuned/vocab.txt"))
                break
    else:
        put.append((src_path, "tuned/model_winner.pt"))

    refs_path = Path(refs)
    if refs_path.is_dir():
        for f in refs_path.iterdir():
            if f.is_file():
                put.append((f, f"refs/{f.name}"))

    base_path = Path(base) if base else None
    if base_path and base_path.exists():
        put.append((base_path, "base/model.safetensors"))

    if not put:
        raise SystemExit("nothing to upload - check --src / --refs")

    with vol.batch_upload(force=True) as batch:
        for local, remote in put:
            print(f"{local}  ->  {remote}")
            batch.put_file(str(local), remote)
    print(f"uploaded {len(put)} files to volume {VOLUME_NAME}")
