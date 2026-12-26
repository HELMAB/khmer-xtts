"""Rendering guards: captions must belong to the recorded text, and previews must not replace finished videos."""
import importlib
import json

import pytest
from conftest import FakeModel

from khmer_tts.article import read_article
from khmer_tts.video import line_timings, output_path
from khmer_tts.voices import Voice


@pytest.fixture
def storyboard(project):
    (project / "texts/t_tts.txt").write_text("មួយ។\nពីរ\nបី។", encoding="utf-8")
    read_article(FakeModel(seconds=2.0), Voice.load("rfi"), project / "texts/t_tts.txt", project / "out",
                 short_pause=0.5, long_pause=1.0)
    return {"tts_text": "texts/t_tts.txt", "narration": "out", "captions": ["មួយ", "ពីរ", "បី"]}


def test_timings_follow_the_parts_and_recorded_pauses(storyboard, project):
    spans, end = line_timings(storyboard, project)
    assert spans == [(0.0, 2.0), (3.0, 5.0), (5.5, 7.5)]
    assert end == 8.5


def test_line_edited_after_recording_is_refused(storyboard, project):
    (project / "texts/t_tts.txt").write_text("មួយ។\nថ្មី\nបី។", encoding="utf-8")
    with pytest.raises(SystemExit, match="line 2 changed.*`read`"):
        line_timings(storyboard, project)


def test_line_added_after_recording_is_refused(storyboard, project):
    (project / "texts/t_tts.txt").write_text("មួយ។\nពីរ\nបី។\nបួន។", encoding="utf-8")
    with pytest.raises(SystemExit, match="has 4 lines, 3 were recorded"):
        line_timings(storyboard | {"captions": ["មួយ", "ពីរ", "បី", "បួន"]}, project)


def test_narration_without_lines_json_still_works(storyboard, project):
    (project / "out/lines.json").unlink()
    assert len(line_timings(storyboard, project)[0]) == 3


def test_output_path(tmp_path):
    sb = {"output": "outputs/v/tiktok.mp4"}
    assert output_path(sb, tmp_path) == tmp_path / "outputs/v/tiktok.mp4"
    assert output_path(sb, tmp_path, partial=True) == tmp_path / "outputs/v/tiktok_preview.mp4"
    assert output_path(sb, tmp_path, tmp_path / "mine/x.mp4", partial=True) == tmp_path / "mine/x.mp4"
    assert (tmp_path / "outputs/v").is_dir() and (tmp_path / "mine").is_dir()


class Stop(Exception):
    pass


@pytest.mark.parametrize("module", ["video", "news_video", "youtube_video", "edu_video", "story_video"])
@pytest.mark.parametrize("window, partial", [({}, False), ({"seconds": 5}, True)])
def test_every_style_sends_partial_renders_to_a_preview(module, window, partial, tmp_path, monkeypatch):
    renderer = importlib.import_module(f"khmer_tts.{module}")
    seen = {}

    def spy(sb, root, out=None, partial=False):
        seen["partial"] = partial
        raise Stop
    monkeypatch.setattr(renderer, "output_path", spy)
    path = tmp_path / "sb.json"
    path.write_text(json.dumps({"output": "v.mp4"}))
    with pytest.raises(Stop):
        renderer.render(path, **window)
    assert seen["partial"] is partial


def test_youtube_highlight_is_a_partial_render(tmp_path, monkeypatch):
    from khmer_tts import youtube_video
    path = tmp_path / "sb.json"
    path.write_text(json.dumps({"output": "v.mp4"}))

    def spy(sb, root, out=None, partial=False):
        assert partial
        raise Stop
    monkeypatch.setattr(youtube_video, "output_path", spy)
    with pytest.raises(Stop):
        youtube_video.render(path, start=30)
