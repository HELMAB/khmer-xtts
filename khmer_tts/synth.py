"""Speech synthesis backends.

VoxPocket (Khmer fine-tune of VoxCPM 1.5) clones a voice from a short reference clip.
VoxCPM2 (multilingual, speaks Khmer) does the same for voices whose engine.txt asks for it: 48 kHz, but about
twice as slow and ~7.5 GB of memory. `load_model(voice)` picks the right one.
The plain VITS model (khmerttsopensource/khmer-tts) is kept as a fast, single-voice baseline.
Heavy imports happen inside the classes so the CLI starts quickly for cheap commands.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch

from .lexicon import speakable
from .voices import Voice

VOXPOCKET_REPO = "muyleanging/VoxPocket-TTS-Khmer"
VOXCPM2_REPO = "openbmb/VoxCPM2"
VITS_REPO = "khmerttsopensource/khmer-tts"
DEFAULT_SETTINGS = {"cfg": 2.0, "steps": 10}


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


class VoxPocket:
    engine = "voxpocket"

    def __init__(self, cfg: float = DEFAULT_SETTINGS["cfg"], steps: int = DEFAULT_SETTINGS["steps"]):
        _patch_torchaudio_load()
        self.model = self._load()
        self.sample_rate = self.model.tts_model.sample_rate
        self.cfg, self.steps = cfg, steps

    def _load(self):
        from huggingface_hub import snapshot_download
        from voxcpm.core import VoxCPM

        # Skip the repo's extra training checkpoints/ (~10 GB) and images.
        path = snapshot_download(VOXPOCKET_REPO, ignore_patterns=["checkpoints/*", "images/*"])
        return VoxCPM.from_pretrained(hf_model_id=path, load_denoiser=False)

    def _cloning(self, voice: Voice) -> dict:
        """The clip as the start of the same speech: the model carries on from it."""
        return {"prompt_wav_path": str(voice.wav), "prompt_text": voice.text}

    def generate(self, text: str, voice: Voice, seed: int = 0) -> Result:
        if voice.engine != self.engine:  # it would work, but not sound like that voice
            raise ValueError(f"voice '{voice.name}' is spoken by {voice.engine}, not {self.engine}: use load_model(voice)")
        torch.manual_seed(seed)
        t0 = time.time()
        audio = self.model.generate(
            text=speakable(text),  # English words → Khmer phonetic spelling (lexicon.txt)
            **self._cloning(voice),
            cfg_value=self.cfg,
            inference_timesteps=self.steps,
        )
        return Result(np.asarray(audio, dtype=np.float32), self.sample_rate, time.time() - t0)


def trim_start(audio: np.ndarray, sample_rate: int, keep: float = 0.08, silence_db: float = -55) -> np.ndarray:
    """Without the silence before the first sound, except the last `keep` seconds of it."""
    sounds = np.flatnonzero(np.abs(audio) > 10 ** (silence_db / 20))
    return audio[max(0, sounds[0] - int(keep * sample_rate)):] if len(sounds) else audio


class VoxCPM2(VoxPocket):
    engine = "voxcpm2"

    def _load(self):
        from voxcpm.core import VoxCPM

        # Full precision needs ~13 GB on a Mac and swaps on a 16 GB one; half precision takes 7.4 GB and gave no
        # glitches or retries. Set VOXCPM_MPS_DTYPE=float32 to go back. (CUDA is always half precision.)
        os.environ.setdefault("VOXCPM_MPS_DTYPE", "bfloat16")
        return VoxCPM.from_pretrained(VOXCPM2_REPO, load_denoiser=False)  # ~5 GB download on first use

    def _cloning(self, voice: Voice) -> dict:
        """Also gives the clip as a sample of the voice itself, which VoxCPM2 takes separately: closest match."""
        return {**super()._cloning(voice), "reference_wav_path": str(voice.wav)}

    def generate(self, text: str, voice: Voice, seed: int = 0) -> Result:
        """VoxCPM2 starts most lines with 0.7-0.9 s of silence: a gap in the narration, a caption ahead of its words,
        and enough extra length to hide a line that was cut short."""
        result = super().generate(text, voice, seed)
        result.audio = trim_start(result.audio, self.sample_rate)
        return result


def load_model(voice: Voice, **settings) -> VoxPocket:
    """The model this voice is spoken by; settings: cfg, steps."""
    return {"voxpocket": VoxPocket, "voxcpm2": VoxCPM2}[voice.engine](**settings)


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
