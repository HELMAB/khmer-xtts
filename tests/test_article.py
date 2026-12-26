"""Re-reading a narration: which lines are reused, and that every part holds the audio of its own line."""
import json

import pytest
from conftest import FakeModel, level, loudness

from khmer_tts.article import read_article
from khmer_tts.cli import build_parser
from khmer_tts.synth import DEFAULT_SETTINGS
from khmer_tts.voices import Voice

A, B, C, D = "បន្ទាត់ទីមួយ។", "បន្ទាត់ទីពីរ។", "បន្ទាត់ទីបី។", "បន្ទាត់ទីបួន។"


@pytest.fixture
def read(project):
    """read(lines, model, ...) → report, always into the same output folder."""
    def run(lines, model, voice="rfi", **options):
        text = project / "texts/t_tts.txt"
        text.write_text("\n".join(lines), encoding="utf-8")
        return read_article(model, Voice.load(voice), text, project / "out", **options)
    run.out = project / "out"
    return run


def assert_parts_match(out, lines, take=""):
    got = [level(out / f"parts/{i:02d}.wav") for i in range(1, len(lines) + 1)]
    assert got == pytest.approx([loudness(line, take) for line in lines], abs=1e-3)
    assert len(list((out / "parts").glob("*.wav"))) == len(lines)


def test_only_new_lines_are_recorded(read):
    read([A, B], FakeModel())
    model = FakeModel()
    report = read([C, A, B], model)
    assert model.spoken == [C]
    assert report.reused == 2
    assert_parts_match(read.out, [C, A, B])


def test_shorter_text_removes_leftover_parts(read):
    read([A, B, C], FakeModel())
    read([C], FakeModel())
    assert_parts_match(read.out, [C])


def test_stopped_run_leaves_the_old_narration_whole(read):
    read([A, B], FakeModel())
    before = (read.out / "article.wav").read_bytes()
    with pytest.raises(KeyboardInterrupt):
        read([C, D, A, B], FakeModel(stop_after=1))
    assert_parts_match(read.out, [A, B])
    assert json.loads((read.out / "lines.json").read_text())["lines"] == [A, B]
    assert (read.out / "article.wav").read_bytes() == before


def test_run_after_a_stopped_one_resumes_and_never_mixes_up_lines(read):
    read([A, B], FakeModel())
    with pytest.raises(KeyboardInterrupt):
        read([C, D, A, B], FakeModel(stop_after=1))
    model = FakeModel()
    read([C, D, A, B], model)
    assert model.spoken == [D]  # C was already recorded by the stopped run
    assert_parts_match(read.out, [C, D, A, B])
    assert not (read.out / "parts.new").exists()


@pytest.mark.parametrize("settings", [{"cfg": 3.0, "steps": 10}, {"cfg": 2.0, "steps": 25}])
def test_other_model_settings_record_again(read, settings):
    read([A], FakeModel("old"))
    assert read([A], FakeModel("new"), settings=settings).reused == 0
    assert_parts_match(read.out, [A], "new")


def test_recut_reference_clip_records_again(read, project):
    read([A], FakeModel("old"))
    (project / "voices/rfi/reference.wav").write_bytes(b"another cut, same name and words")
    assert read([A], FakeModel("new")).reused == 0
    assert_parts_match(read.out, [A], "new")


def test_narrations_from_before_settings_were_recorded_are_kept(read):
    read([A], FakeModel("old"))
    meta = read.out / "lines.json"
    info = json.loads(meta.read_text())
    del info["settings"], info["clip"]
    meta.write_text(json.dumps(info))
    assert read([A], FakeModel("new")).reused == 1


def test_line_replaced_by_hand_survives_a_rerun(read):
    """The skill's "redo a bad line" overwrites parts/NN.wav with a better take."""
    read([A, B], FakeModel())
    better = FakeModel("better").generate(B, None)
    import soundfile as sf
    sf.write(read.out / "parts/02.wav", better.audio, better.sample_rate)
    read([A, B, C], FakeModel())
    assert level(read.out / "parts/02.wav") == pytest.approx(loudness(B, "better"), abs=1e-3)


def test_parts_added_by_hand_are_not_matched_to_old_lines(read):
    read([A, B], FakeModel())
    parts = read.out / "parts"
    (parts / "02.wav").rename(parts / "03.wav")
    (parts / "01.wav").rename(parts / "02.wav")
    (parts / "01.wav").write_bytes((parts / "03.wav").read_bytes())  # stands in for a new first line
    assert read([C, A, B], FakeModel()).reused == 0
    assert_parts_match(read.out, [C, A, B])


def test_cut_short_warning_stays_until_the_line_is_fixed(read):
    assert read([A], FakeModel(seconds=0.05)).flagged_lines == [1]
    again = read([A], FakeModel())
    assert (again.reused, again.flagged_lines) == (1, [1])
    assert read([A], FakeModel(), reuse=False).flagged_lines == []


def test_fresh_ignores_lines_from_a_stopped_run(read):
    with pytest.raises(KeyboardInterrupt):
        read([A, B], FakeModel("old", stop_after=1))
    read([A, B], FakeModel("new"), reuse=False)
    assert_parts_match(read.out, [A, B], "new")


def test_empty_text_does_not_delete_the_narration(read):
    read([A], FakeModel())
    with pytest.raises(SystemExit, match="no lines"):
        read(["", " "], FakeModel())
    assert_parts_match(read.out, [A])


def test_cli_defaults_are_the_model_defaults():
    """Otherwise a plain `read` would never match a narration recorded by `make`."""
    args = build_parser().parse_args(["read", "--voice", "rfi", "t.txt"])
    assert {"cfg": args.cfg, "steps": args.steps} == DEFAULT_SETTINGS
