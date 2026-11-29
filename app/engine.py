"""Sauti inference engine - one place where F5-TTS is loaded and called.

Used by:
  * the Colab notebook        (app.app.build_ui)
  * the Hugging Face Space    (app.py at the Space root)
  * the Modal deployment      (app.modal_app)

Design notes
------------
* F5-TTS is a heavy import. It is imported lazily inside `SautiEngine.__init__`
  so that this module can be imported on a CPU-only machine to build the UI.
* Models are cached per (checkpoint, vocab, ema) so generating with the base
  model and the fine-tuned model does not reload the 337M-parameter DiT twice
  when they share a checkpoint.
* Everything returns plain Python types so results can cross a process
  boundary (Modal) without pickling torch tensors.
"""

from __future__ import annotations

import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# --------------------------------------------------------------------------
# Presets. Override with env vars so the same file works in Colab, on a Space
# and inside a Modal container.
# --------------------------------------------------------------------------
BASE_CKPT = os.environ.get("SAUTI_BASE_CKPT", "msingiai/sauti-tts-sm")
BASE_VOCAB = os.environ.get("SAUTI_BASE_VOCAB", "")
TUNED_CKPT = os.environ.get("SAUTI_TUNED_CKPT", "")
TUNED_VOCAB = os.environ.get("SAUTI_TUNED_VOCAB", "")

DEFAULT_NFE = int(os.environ.get("SAUTI_NFE", "32"))
DEFAULT_CFG = float(os.environ.get("SAUTI_CFG", "2.0"))
DEFAULT_SPEED = float(os.environ.get("SAUTI_SPEED", "1.0"))


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------
@dataclass
class SpeechResult:
    audio: np.ndarray            # float32 mono waveform
    sample_rate: int
    model_label: str
    seconds_audio: float
    seconds_wall: float
    seed: int
    nfe: int
    cfg: float
    speed: float
    text: str
    ref_file: str
    ref_text: str
    meta: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        """Real-time factor: < 1.0 means faster than real time."""
        return self.seconds_wall / max(self.seconds_audio, 1e-6)

    def to_wav_bytes(self) -> bytes:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, self.audio, self.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def summary(self) -> dict:
        return {
            "model": self.model_label,
            "audio_s": round(self.seconds_audio, 2),
            "wall_s": round(self.seconds_wall, 2),
            "rtf": round(self.rtf, 3),
            "seed": self.seed,
            "nfe": self.nfe,
            "cfg": self.cfg,
            "sample_rate": self.sample_rate,
        }


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class SautiEngine:
    """A loaded Sauti / F5-TTS checkpoint."""

    _instances: dict = {}

    def __init__(
        self,
        ckpt: str,
        vocab_file: str = "",
        label: str = "model",
        device: Optional[str] = None,
        use_ema: bool = True,
    ):
        self.ckpt = ckpt
        self.vocab_file = vocab_file
        self.label = label
        self.device = device or _auto_device()
        self.use_ema = use_ema
        self._model = None

    # -- lazy load ---------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            try:
                from f5_tts.api import F5TTS
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "F5-TTS is not installed. Run:\n"
                    "  git clone https://github.com/SWivid/F5-TTS && pip install -e F5-TTS"
                ) from exc

            t0 = time.time()
            self._model = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=_resolve_ckpt(self.ckpt),
                vocab_file=_resolve_vocab(self.vocab_file or self.ckpt),
                use_ema=self.use_ema,
                device=self.device,
            )
            self._load_seconds = time.time() - t0
        return self._model

    @property
    def load_seconds(self) -> float:
        return getattr(self, "_load_seconds", 0.0)

    # -- generation --------------------------------------------------------
    def speak(
        self,
        text: str,
        ref_file: str,
        ref_text: str,
        nfe: int = DEFAULT_NFE,
        cfg: float = DEFAULT_CFG,
        speed: float = DEFAULT_SPEED,
        seed: Optional[int] = 42,
        remove_silence: bool = True,
    ) -> SpeechResult:
        text = (text or "").strip()
        if not text:
            raise ValueError("Nothing to say - the text box is empty.")
        if not Path(ref_file).exists():
            raise FileNotFoundError(f"Reference clip not found: {ref_file}")
        if not (ref_text or "").strip():
            raise ValueError(
                "The reference transcript is required. F5-TTS conditions on the reference audio *and* its words; "
                "an empty transcript produces noise."
            )

        model = self.model
        seed = 42 if seed is None else int(seed)

        t0 = time.time()
        wav, sr, _spec = model.infer(
            ref_file=ref_file,
            ref_text=ref_text,
            gen_text=text,
            nfe_step=int(nfe),
            cfg_strength=float(cfg),
            speed=float(speed),
            seed=seed,
            remove_silence=remove_silence,
            show_info=lambda *a, **k: None,
        )
        wall = time.time() - t0

        wav = np.asarray(wav, dtype=np.float32).squeeze()
        return SpeechResult(
            audio=wav,
            sample_rate=int(sr),
            model_label=self.label,
            seconds_audio=len(wav) / float(sr),
            seconds_wall=wall,
            seed=seed,
            nfe=int(nfe),
            cfg=float(cfg),
            speed=float(speed),
            text=text,
            ref_file=ref_file,
            ref_text=ref_text,
            meta={"load_seconds": round(self.load_seconds, 1), "device": self.device},
        )


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _is_hub_id(s: str) -> bool:
    return "/" in s and not Path(s).exists() and not s.endswith((".pt", ".safetensors", ".pth"))


def _resolve_ckpt(ckpt: str) -> str:
    """Turn a Hub id into a local file, pass local paths straight through."""
    if Path(ckpt).exists():
        return str(Path(ckpt).resolve())
    from huggingface_hub import hf_hub_download

    if ckpt.endswith((".pt", ".safetensors", ".pth")) and Path(ckpt).parent.as_posix() not in ("", "."):
        parent = Path(ckpt).parent.as_posix()
        if parent.count("/") == 1:  # looks like org/name/file.pt
            return hf_hub_download(repo_id=parent, filename=Path(ckpt).name)
    # a bare repo id - or a path that does not exist yet (Modal volume on first boot)
    repo = ckpt if "/" in ckpt and not ckpt.startswith(("/", "C:", "D:")) else "msingiai/sauti-tts-sm"
    for fname in ("model.safetensors", "model_last.pt", "model.pt", "model_1250000.safetensors"):
        try:
            return hf_hub_download(repo_id=repo, filename=fname)
        except Exception:
            continue
    raise FileNotFoundError(
        f"Could not find weights for {ckpt!r}. Put a checkpoint on the volume or pass a Hub repo id."
    )


def _resolve_vocab(vocab: str) -> str:
    if vocab and Path(vocab).exists():
        return str(Path(vocab).resolve())
    if vocab and _is_hub_id(vocab):
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=vocab, filename="vocab.txt")
    # last resort: the vocab that ships with the F5-TTS package
    from importlib.resources import files

    return str(files("f5_tts").joinpath("../../data/Emilia_ZH_EN_pinyin/vocab.txt"))


# --------------------------------------------------------------------------
# Voice presets
# --------------------------------------------------------------------------
def load_voices(refs_dir: str | Path) -> list[dict]:
    """Read speakers.json written by scripts/prepare_kenyan_voices.py."""
    refs_dir = Path(refs_dir)
    manifest = refs_dir / "speakers.json"
    voices = []
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for spk in data.get("speakers", []):
            wav = refs_dir / spk["reference_wav"]
            if wav.exists():
                voices.append(
                    {
                        "label": spk.get("label") or wav.stem,
                        "file": str(wav),
                        "text": spk.get("ref_text", ""),
                    }
                )
    if not voices:  # fall back: any wav in the folder
        for wav in sorted(refs_dir.glob("*.wav")):
            voices.append({"label": wav.stem, "file": str(wav), "text": ""})
    return voices


# --------------------------------------------------------------------------
# A/B pair
# --------------------------------------------------------------------------
class ABEngine:
    """Holds a base model and a fine-tuned model and can speak with either."""

    def __init__(self, base_ckpt=BASE_CKPT, base_vocab=BASE_VOCAB, tuned_ckpt=TUNED_CKPT, tuned_vocab=TUNED_VOCAB,
                 use_ema: bool = True):
        self.base = SautiEngine(base_ckpt, base_vocab, label="base · Sauti", use_ema=use_ema)
        self.tuned = (
            SautiEngine(tuned_ckpt, tuned_vocab, label="fine-tuned · Sheng", use_ema=use_ema)
            if tuned_ckpt
            else None
        )

    def has_tuned(self) -> bool:
        return self.tuned is not None

    def warmup(self):
        """Force both checkpoints into memory so the first user click is fast."""
        _ = self.base.model
        if self.tuned:
            _ = self.tuned.model
        return self

    def speak(self, which: str = "both", **kwargs) -> dict[str, SpeechResult | None]:
        out: dict[str, SpeechResult | None] = {"base": None, "tuned": None}
        if which in ("base", "both"):
            out["base"] = self.base.speak(**kwargs)
        if which in ("tuned", "both"):
            if not self.tuned:
                raise RuntimeError("No fine-tuned checkpoint configured. Set SAUTI_TUNED_CKPT.")
            out["tuned"] = self.tuned.speak(**kwargs)
        return out
