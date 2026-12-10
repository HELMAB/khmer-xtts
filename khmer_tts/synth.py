"""Speech synthesis backends.

VoxPocket (Khmer fine-tune of VoxCPM 1.5) clones a voice from a short reference clip.
v6 is the default; set KHMER_TTS_MODEL=v5 to use the previous release.
v6 extras: a style such as "happy, smiling tone" (sent as "(style)text"), and clip-only cloning
(clone="clip": the reference clip without its transcript, which v6 is benchmarked with and which
stops the end of the transcript leaking into the start of a line).
The plain VITS model (khmerttsopensource/khmer-tts) is kept as a fast, single-voice baseline.
Heavy imports happen inside the classes so the CLI starts quickly for cheap commands.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch

from .lexicon import speakable
from .voices import Voice

# v6 is gated (free, auto-approved): accept the form on its Hugging Face page and `hf auth login` once.
VOXPOCKET_REPOS = {"v6": "muyleanging/VoxPocket-v6", "v5": "muyleanging/VoxPocket-TTS-Khmer"}
VITS_REPO = "khmerttsopensource/khmer-tts"


def _patch_torchaudio_load() -> None:
    """torchaudio.load goes through torchcodec, which fails here (missing libnppicc.so.12); use soundfile."""
    import torchaudio

    def _sf_load(path, *args, **kwargs):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _sf_load


@dataclass
class Result:
    audio: np.ndarray
    sample_rate: int
    seconds_taken: float

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate


def model_version() -> str:
    """The VoxPocket release this run uses (KHMER_TTS_MODEL, default v6)."""
    return os.environ.get("KHMER_TTS_MODEL", "v6")


CLONE_MODES = ("transcript", "clip")


def tts_settings(style: str | None = None, clone: str = "transcript") -> dict:
    """Everything besides voice and text that changes a take; the narration cache is keyed on it."""
    return {"model": model_version(), "style": style or "", "clone": clone}


class VoxPocket:
    def __init__(self, cfg: float = 2.0, steps: int = 10, version: str | None = None,
                 style: str | None = None, clone: str = "transcript"):
        _patch_torchaudio_load()
        from huggingface_hub import snapshot_download

        self.version = version or model_version()
        if clone not in CLONE_MODES:
            raise SystemExit(f"Unknown clone mode '{clone}' (choose {', '.join(CLONE_MODES)})")
        if self.version == "v5" and (style or clone != "transcript"):
            raise SystemExit("Styles and clip-only cloning need VoxPocket v6")
        self.style, self.clone = (style or "").strip("() "), clone
        if self.version not in VOXPOCKET_REPOS:
            raise SystemExit(f"Unknown VoxPocket version '{self.version}' (choose {', '.join(VOXPOCKET_REPOS)})")
        # Skip training checkpoints/ (~10 GB), images and the demo video.
        path = snapshot_download(VOXPOCKET_REPOS[self.version],
                                 ignore_patterns=["checkpoints/*", "images/*", "figures/*", "media/*"])
        if self.version == "v6":
            # v6 ships its own VoxCPM code (needed for its weights); it must shadow the pip-installed voxcpm.
            if "voxcpm" in sys.modules and not sys.modules["voxcpm"].__file__.startswith(path):
                raise RuntimeError("pip voxcpm already imported; VoxPocket v6 needs its bundled code")
            sys.path.insert(0, f"{path}/code")
            from voxcpm.core import VoxCPM

            self.model = VoxCPM(voxcpm_model_path=path, enable_denoiser=False, optimize=False)
        else:
            from voxcpm.core import VoxCPM

            self.model = VoxCPM.from_pretrained(hf_model_id=path, load_denoiser=False)
        self.sample_rate = self.model.tts_model.sample_rate
        self.cfg, self.steps = cfg, steps

    def generate(self, text: str, voice: Voice, seed: int = 0) -> Result:
        torch.manual_seed(seed)
        t0 = time.time()
        # English words → Khmer phonetic spelling (lexicon.txt); the style is added after, kept in English.
        spoken = (f"({self.style})" if self.style else "") + speakable(text)
        if self.clone == "clip":
            cloning = {"reference_wav_path": str(voice.wav)}
        else:
            cloning = {"prompt_wav_path": str(voice.wav), "prompt_text": voice.text}
        audio = self.model.generate(
            text=spoken,
            **cloning,
            cfg_value=self.cfg,
            inference_timesteps=self.steps,
        )
        return Result(np.asarray(audio, dtype=np.float32), self.sample_rate, time.time() - t0)


class Vits:
    def __init__(self):
        from transformers import AutoTokenizer, VitsModel

        self.tokenizer = AutoTokenizer.from_pretrained(VITS_REPO)
        self.model = VitsModel.from_pretrained(VITS_REPO).eval()
        self.sample_rate = self.model.config.sampling_rate

    def generate(self, text: str, seed: int = 0) -> Result:
        torch.manual_seed(seed)  # VITS is stochastic
        inputs = self.tokenizer(text, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            audio = self.model(**inputs).waveform.squeeze().cpu().numpy()
        return Result(audio.astype(np.float32), self.sample_rate, time.time() - t0)


def save(result: Result, path) -> None:
    sf.write(str(path), result.audio, result.sample_rate)
