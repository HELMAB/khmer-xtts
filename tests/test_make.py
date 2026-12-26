"""`make` run again: another voice, other options, a preview."""
import json
import subprocess

import pytest
from conftest import FakeModel

from khmer_tts import article, synth
from khmer_tts.make import make, outputs_for

TEXT = "ចំណងជើងអត្ថបទ\n\nរដ្ឋាភិបាលបានប្រកាសថ្ងៃនេះ។ ប្រជាជនសប្បាយចិត្ត។\nតម្លៃកើនឡើង ៣០% ក្នុងឆ្នាំ ២០២៦។"


@pytest.fixture
def source(project, monkeypatch):
    monkeypatch.setattr(synth, "VoxPocket", FakeModel)
    monkeypatch.setattr(article, "VoxPocket", FakeModel)
    path = project / "texts/article.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


@pytest.fixture
def renders(monkeypatch):
    """The `khmer_tts video` commands make would run."""
    commands = []

    def run(cmd, **kwargs):
        if "video" in cmd:
            commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="12.0")
    monkeypatch.setattr(subprocess, "run", run)
    return commands


def recorded_voice(project, folder):
    return json.loads((project / folder / "lines.json").read_text())["voice"]


def test_second_voice_keeps_the_first_ones_narration_and_video(source, project, renders):
    first = make(source, "rfi")
    second = make(source, "general")
    assert recorded_voice(project, "outputs/article_rfi") == "rfi"
    assert recorded_voice(project, "outputs/article_general") == "general"
    assert first["video"] == project / "outputs/video_article/tiktok_rfi.mp4"
    assert second["video"] == project / "outputs/video_article/tiktok_general.mp4"
    assert renders[1][renders[1].index("--narration") + 1] == "outputs/article_general"
    assert renders[1][renders[1].index("-o") + 1] == str(second["video"])


def test_same_voice_reuses_everything(source):
    make(source, "rfi", render_video=False)
    assert make(source, "rfi", render_video=False)["reused"] == 7


@pytest.mark.parametrize("narration, output, expected", [
    ("outputs/a_rfi", "outputs/video_a/tiktok_rfi.mp4", ("outputs/a_general", "outputs/video_a/tiktok_general.mp4")),
    ("outputs/a_rfi", "outputs/video_a/final.mp4", ("outputs/a_general", "outputs/video_a/final_general.mp4")),
    ("outputs/a_general", "outputs/video_a/tiktok.mp4", ("outputs/a_general", "outputs/video_a/tiktok.mp4")),
    ("outputs/by_hand", "outputs/video_a/tiktok.mp4", ("outputs/by_hand", "outputs/video_a/tiktok.mp4")),
])
def test_outputs_for_general(project, narration, output, expected):
    assert outputs_for({"narration": narration, "output": output}, "a", "general", project) == expected


def test_folder_named_by_hand_belongs_to_the_voice_that_recorded_it(project):
    (project / "outputs/by_hand").mkdir(parents=True)
    (project / "outputs/by_hand/lines.json").write_text('{"voice": "rfi"}')
    sb = {"narration": "outputs/by_hand", "output": "outputs/video_a/tiktok.mp4"}
    assert outputs_for(sb, "a", "rfi", project) == (sb["narration"], sb["output"])
    assert outputs_for(sb, "a", "general", project) == ("outputs/a_general", "outputs/video_a/tiktok_general.mp4")


def test_options_that_would_be_ignored_stop_the_run(source, project):
    make(source, "rfi", kind="news", render_video=False)
    make(source, "rfi", kind="news", render_video=False)  # the same command again is fine
    make(source, "rfi", render_video=False)               # so is leaving the option out
    with pytest.raises(SystemExit, match="--kind advice .*--redo"):
        make(source, "rfi", kind="advice", render_video=False)
    with pytest.raises(SystemExit, match="--accent"):
        make(source, "rfi", accent="#FF0000", render_video=False)
    make(source, "rfi", kind="advice", redo=True, render_video=False)
    assert json.loads((project / "videos/article.json").read_text())["made_with"]["kind"] == "advice"


def test_accent_edited_in_the_storyboard_does_not_block_the_original_command(source, project):
    make(source, "rfi", accent="#FF0000", render_video=False)
    path = project / "videos/article.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"accent": "#00FF00"}))
    make(source, "rfi", accent="#FF0000", render_video=False)


def test_older_storyboards_only_get_a_note(source, project, capsys):
    make(source, "rfi", render_video=False)
    path = project / "videos/article.json"
    sb = json.loads(path.read_text())
    del sb["made_with"]
    path.write_text(json.dumps(sb))
    make(source, "rfi", kind="advice", render_video=False)
    assert "--kind not applied" in capsys.readouterr().out


def test_preview_does_not_name_the_finished_video(source, project, renders):
    assert make(source, "rfi", seconds=5)["video"] == project / "outputs/video_article/tiktok_rfi_preview.mp4"
