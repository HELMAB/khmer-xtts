"""Which model speaks a voice: engine.txt in the voice's folder decides, everywhere."""
import json

import numpy as np
import pytest
from conftest import FakeModel

from khmer_tts import synth, voices
from khmer_tts.article import read_article
from khmer_tts.make import make
from khmer_tts.voices import Voice

LINE = "បន្ទាត់ទីមួយ។"


@pytest.fixture
def loaded(monkeypatch):
    """The names of the models that were loaded, in order."""
    names = []

    def fake(name):
        def load(**settings):
            names.append(name)
            return FakeModel(name)
        return load
    monkeypatch.setattr(synth, "VoxCPM2", fake("voxcpm2"))
    monkeypatch.setattr(synth, "VoxPocket", fake("voxpocket"))
    return names


def use_engine(project, name, engine):
    (project / "voices" / name / "engine.txt").write_text(engine + "\n", encoding="utf-8")


def read(project, voice, **options):
    (project / "texts/t.txt").write_text(LINE, encoding="utf-8")
    v = Voice.load(voice)
    return read_article(lambda: synth.load_model(v), v, project / "texts/t.txt", project / "out", **options)


def test_voice_without_a_choice_uses_voxpocket(project, loaded):
    synth.load_model(Voice.load("rfi"))
    assert loaded == ["voxpocket"]


def test_engine_file_picks_the_model_for_read_and_make(project, loaded):
    use_engine(project, "general", "voxcpm2")
    read(project, "general")
    source = project / "texts/a.txt"
    source.write_text("ចំណងជើង\n\nរដ្ឋាភិបាលបានប្រកាសថ្ងៃនេះ។ ប្រជាជនសប្បាយចិត្ត។", encoding="utf-8")
    make(source, "general", render_video=False)
    assert loaded == ["voxcpm2", "voxcpm2"]


def test_unknown_engine_is_refused_by_name(project):
    use_engine(project, "rfi", "voxcpm3")
    with pytest.raises(SystemExit, match="voxcpm3.*voxpocket, voxcpm2"):
        Voice.load("rfi")


def test_changing_the_engine_records_again(project, loaded):
    """Otherwise one narration would mix lines from two models (and two sample rates)."""
    read(project, "rfi")
    use_engine(project, "rfi", "voxcpm2")
    assert read(project, "rfi").reused == 0
    assert read(project, "rfi").reused == 1
    assert loaded == ["voxpocket", "voxcpm2"]


def test_default_engine_is_not_written_to_the_narration(project, loaded):
    """Narrations recorded before voices had an engine have no such entry and must keep matching."""
    read(project, "rfi")
    assert json.loads((project / "out/lines.json").read_text())["settings"] == synth.DEFAULT_SETTINGS


def test_voxcpm2_gets_the_clip_as_voice_sample_too(project):
    voice = Voice.load("rfi")
    pocket = synth.VoxPocket._cloning(object.__new__(synth.VoxPocket), voice)
    two = synth.VoxCPM2._cloning(object.__new__(synth.VoxCPM2), voice)
    assert two == {**pocket, "reference_wav_path": str(voice.wav)}


def test_overwriting_a_voice_resets_its_engine(project, monkeypatch):
    def fake_ffmpeg(cmd, **kwargs):
        (project / "voices/new/reference.wav").write_bytes(b"clip")
    monkeypatch.setattr(voices.subprocess, "run", fake_ffmpeg)
    source = project / "rec.wav"
    source.write_bytes(b"recording")
    assert voices.add_voice("new", source, "words", engine="voxcpm2").engine == "voxcpm2"
    assert voices.add_voice("new", source, "words", overwrite=True).engine == "voxpocket"


def test_voxcpm2_lines_do_not_start_with_silence(project):
    class Raw:
        def generate(self, **kwargs):
            return np.concatenate([np.zeros(800), np.full(1000, 0.3), np.zeros(200)]).astype(np.float32)
    tts = object.__new__(synth.VoxCPM2)
    tts.model, tts.sample_rate, tts.cfg, tts.steps = Raw(), 1000, 2.0, 10
    use_engine(project, "rfi", "voxcpm2")
    audio = tts.generate(LINE, Voice.load("rfi")).audio
    assert len(audio) == 80 + 1000 + 200  # 0.08 s kept before the voice, the end left as it is
    assert audio[79] == 0 and audio[80] > 0


@pytest.mark.parametrize("audio", [np.zeros(500, np.float32), np.full(500, 0.3, np.float32)])
def test_trim_start_leaves_silent_or_immediate_audio_alone(audio):
    assert len(synth.trim_start(audio, 1000)) == 500


def test_a_model_refuses_a_voice_of_the_other_one(project):
    use_engine(project, "rfi", "voxcpm2")
    with pytest.raises(ValueError, match="load_model"):
        object.__new__(synth.VoxPocket).generate(LINE, Voice.load("rfi"))
