"""Shared fakes: no test loads the voice model, needs a GPU or font, or touches the project's own files."""
import zlib

import numpy as np
import pytest
import soundfile as sf

from khmer_tts import make, voices
from khmer_tts.synth import Result

SR = 16000


def loudness(text: str, take: str = "") -> float:
    """A level that identifies a line, so a test can tell whose audio ended up in a file."""
    return round(0.1 + zlib.crc32((text + take).encode()) % 1000 / 2000, 4)


class FakeModel:
    """Stands in for VoxPocket: each line becomes a constant signal at `loudness(line, take)`."""
    sample_rate = SR

    def __init__(self, take: str = "", stop_after: int | None = None, seconds: float = 3.0):
        self.take, self.stop_after, self.seconds = take, stop_after, seconds
        self.spoken: list[str] = []

    def generate(self, text, voice, seed=0):
        if self.stop_after is not None and len(self.spoken) >= self.stop_after:
            raise KeyboardInterrupt  # what Ctrl-C does in the middle of a run
        self.spoken.append(text)
        return Result(np.full(int(SR * self.seconds), loudness(text, self.take), np.float32), SR, 0.0)


def level(wav) -> float:
    return float(sf.read(wav, dtype="float32")[0][0])


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An empty project folder with two voices, "rfi" and "general"."""
    for name in ("rfi", "general"):
        folder = tmp_path / "voices" / name
        folder.mkdir(parents=True)
        (folder / "reference.wav").write_bytes(name.encode())
        (folder / "reference.txt").write_text(f"words of {name}", encoding="utf-8")
    (tmp_path / "texts").mkdir()
    monkeypatch.setattr(voices, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(voices, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(make, "PROJECT_ROOT", tmp_path)
    return tmp_path
