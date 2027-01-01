"""The 2027 look: which words stand out, how facts become number cards, and what is on screen when.
Nothing here draws text, so no font is needed."""
import time
from multiprocessing.pool import ThreadPool

import pytest

from khmer_tts import cards, news2027, news_video, youtube_video
from khmer_tts.cards import Fact, emphasis, parse_fact, plain
from khmer_tts.video import line_timings


def standing_out(text: str) -> list[str]:
    out, on = emphasis(text)
    runs, cur = [], ""
    for ch, flag in zip(out + " ", on + [False]):
        if flag:
            cur += ch
        elif cur:
            runs.append(cur)
            cur = ""
    return runs


# ---------------------------------------------------------------- words that stand out

@pytest.mark.parametrize("text, expected", [
    ("ចំនួន ១២៣២លើក", ["១២៣២លើក"]),
    ("បាន៤០៥ករណី", ["៤០៥ករណី"]),
    ("ក្នុងនោះ ជនសង្ស័យ៥នាក់ ទៅតុលាការ", ["៥នាក់"]),
    ("ម៉ូតូ៥គ្រឿង រថយន្ត៤គ្រឿង", ["៥គ្រឿង", "៤គ្រឿង"]),
    ("សរុប ៣៤,៧៦ម៉ែត្រគូប", ["៣៤,៧៦ម៉ែត្រគូប"]),
    ("ក្នុងឆ្នាំ២០២៦", []),                          # a year is not a quantity
    ("ថ្ងៃទី២៥ ខែធ្នូ", []),                          # nor is a date
    ("២. អត់ធន់", []),                               # nor a list marker
    ("សួស្តីបងប្អូនទាំងអស់គ្នា", []),
])
def test_quantities_stand_out(text, expected):
    assert standing_out(text) == expected
    assert emphasis(text)[0] == text


def test_marks_replace_the_automatic_choice():
    assert standing_out("សីល៥ ជា*ផែនដី*ទ្រ*ទង់*") == ["ផែនដី", "ទង់"]
    assert plain("សីល៥ ជា*ផែនដី*ទ្រ*ទង់*") == "សីល៥ ជាផែនដីទ្រទង់"


def test_a_lone_asterisk_is_just_text():
    assert plain("5 * 3") == "5 * 3"
    assert emphasis("5 * 3")[0] == "5 * 3"


# ---------------------------------------------------------------- facts

@pytest.mark.parametrize("text, fact", [
    ("រណារយន្ត ១១៥", Fact("១១៥", "", "រណារយន្ត")),
    ("៤០៥ ករណី", Fact("៤០៥", "ករណី", "")),
    ("ជនសង្ស័យ ៥នាក់ ទៅតុលាការ", Fact("៥", "នាក់", "ជនសង្ស័យ ទៅតុលាការ")),
    ("ឈើអារ ៣៤,៧៦ ម៉ែត្រគូប", Fact("៣៤,៧៦", "ម៉ែត្រគូប", "ឈើអារ")),
    ("ថ្ងៃទី២៥ ខែធ្នូ", None),
    ("ចុះល្បាតការពារធម្មជាតិ", None),
])
def test_parse_fact(text, fact):
    assert parse_fact(text) == fact


# ---------------------------------------------------------------- the news plan

VIEWS = [{"image": "a.jpg", "from": [k, 0, 1], "to": [k, 0, 1]} for k in range(3)]


def news(scenes, lines, seconds=2.0, **more):
    """A plan over `lines` lines of `seconds` each."""
    spans = [(i * seconds, (i + 1) * seconds) for i in range(lines)]
    sb = {"scenes": [{"title": "t", **s} for s in scenes], **more}
    return news2027.plan(sb, spans, lines * seconds, VIEWS)


def test_hook_comes_first_then_the_scenes():
    segs = news([{"line": 2}], 6, hook={"lines": ["x"]}, outro={"line": 6})
    assert [s.kind for s in segs] == ["hook", "photo", "photo", "outro"]
    assert segs[0].t0 == 0 and segs[0].t1 == segs[1].t0 == 2.0


def test_segments_follow_each_other_without_gaps_and_cut_on_line_starts():
    segs = news([{"line": 2, "facts": [["៥ ករណី", 4]]}, {"line": 7}], 12, hook={"lines": ["x"]}, outro={"line": 11})
    assert all(a.t1 == b.t0 for a, b in zip(segs, segs[1:]))
    assert all(s.t0 % 2.0 == 0 for s in segs)
    assert all(s.t1 > s.t0 for s in segs)


def test_the_picture_changes_every_few_seconds():
    segs = news([{"line": 1}], 20)
    photos = [s for s in segs if s.kind == "photo"]
    assert all(news2027.CUT <= s.t1 - s.t0 < news2027.CUT + 2.0 for s in photos)
    assert all(a.view != b.view for a, b in zip(photos, photos[1:]))


def test_a_scene_with_its_own_shots_starts_at_the_first_one():
    own = [{"image": "b.jpg", "from": [k, 0, 1], "to": [k, 0, 1]} for k in range(2)]
    segs = news([{"line": 1}, {"line": 4, "shots": own}, {"line": 10}], 14)
    assert [s.view for s in segs if s.scene == 1 and s.kind == "photo"][:3] == [own[0], own[1], own[0]]
    shared = [s.view for s in segs if s.kind == "photo" and s.scene != 1]
    assert shared[:3] == VIEWS  # the shared framings go on where they stopped


def test_facts_close_together_share_a_card_and_others_get_their_own():
    segs = news([{"line": 1, "facts": [["៥ ករណី", 3], ["ឡាន ៧", 4], ["ឡាន ៨", 9]]}], 12)
    found = [[f.number for f, _ in s.facts] for s in segs if s.kind == "card"]
    assert found == [["៥", "៧"], ["៨"]]


def test_a_card_lasts_until_the_line_after_its_last_fact():
    segs = news([{"line": 1, "facts": [["៥ ករណី", 3], ["ឡាន ៧", 5]]}], 12)
    card = next(s for s in segs if s.kind == "card")
    assert (card.t0, card.t1) == (4.0, 10.0)


def test_facts_without_a_quantity_make_no_card():
    assert not [s for s in news([{"line": 1, "facts": [["ចុះល្បាត", 3], ["ថ្ងៃទី២៥", 4]]}], 8) if s.kind == "card"]


def test_a_card_never_takes_more_rows_than_fit():
    facts = [[f"ឡាន {k}", 2 + k // 2] for k in range(1, 12)]
    segs = news([{"line": 1, "facts": facts}], 12)
    cards_ = [s for s in segs if s.kind == "card"]
    assert all(len(s.facts) <= news2027.MAX_ROWS + 1 for s in cards_)
    assert sum(len(s.facts) for s in cards_) == len(facts)  # none dropped


def test_first_scene_needs_line_1_or_a_hook():
    with pytest.raises(SystemExit, match="line 1"):
        news([{"line": 2}], 6)


def test_facts_on_one_line_appear_one_after_the_other():
    seg = news2027.Seg("card", 0, 9, facts=[("a", 1), ("b", 2), ("c", 2)])
    assert news2027.fact_times(seg, [(0.0, 2.0), (3.0, 5.0)]) == [0.0, 3.0, 4.0]


def test_default_framings_alternate_photos_and_stay_inside_them():
    views = news2027.framings([("wide.jpg", 1280, 828), ("tall.jpg", 900, 1600)])
    assert [v["image"] for v in views[:4]] == ["wide.jpg", "tall.jpg"] * 2
    assert all(0 < v["from"][0] < 1280 for v in views)


# ---------------------------------------------------------------- choosing the look

def test_news_look_switch():
    assert news_video.pick_look({})[0] is news_video.prepare
    assert news_video.pick_look({}) [2] == news_video.INTRO
    assert news_video.pick_look({"look": "2027"}) == (news2027.prepare, news2027.render_frame, 0.0)
    with pytest.raises(SystemExit, match="unknown"):
        news_video.pick_look({"look": "2028"})


@pytest.mark.parametrize("sb, message", [
    ({"look": "2028"}, "unknown"),
    ({"look": "2027", "layout": "points"}, "needs"),
])
def test_youtube_look_is_checked(sb, message, tmp_path):
    with pytest.raises(SystemExit, match=message):
        youtube_video.prepare(sb, tmp_path)


# ---------------------------------------------------------------- youtube: cards and counters

def test_brand_mark_makes_way_for_title_cards():
    scenes = [{"t0": 0.0, "title_card": True}, {"t0": 5.0}, {"t0": 20.0, "title_card": True}]
    alpha = lambda t: youtube_video.chrome_alpha(scenes, t)  # noqa: E731
    assert alpha(0) == alpha(2) == 0
    assert 0 < alpha(5 - youtube_video.XFADE / 2) < 1
    assert alpha(5) == alpha(15) == 1
    assert alpha(20) == alpha(30) == 0


def test_brand_mark_is_always_there_without_cards():
    scenes = [{"t0": 0.0}, {"t0": 5.0}]
    assert all(youtube_video.chrome_alpha(scenes, t) == 1 for t in (0, 4.5, 5, 9))


def test_scenes_in_a_row_share_their_counter(monkeypatch):
    monkeypatch.setattr(cards, "counter", lambda text, accent: text)
    scenes = [{}, {"counter": "១ / ២"}, {"counter": "១ / ២"}, {"counter": "២ / ២"}, {}, {"counter": "២ / ២"}]
    assert youtube_video.counter_spans(scenes, [0, 1, 2, 3, 4, 5, 6]) == [
        (1, 3, "១ / ២"), (3, 4, "២ / ២"), (5, 6, "២ / ២")]


def test_subtitle_file_has_no_marks(tmp_path):
    youtube_video.write_srt({"captions": ["អត់ធន់*ជានិច្ច*"]}, [(0.0, 1.0)], 1.0, tmp_path / "a.srt")
    assert "អត់ធន់ជានិច្ច\n" in (tmp_path / "a.srt").read_text(encoding="utf-8")


def test_an_empty_caption_is_left_out_of_the_subtitle_file(tmp_path):
    youtube_video.write_srt({"captions": ["មុន", "", "ក្រោយ"], "captions_sub": ["before", "", "after"]},
                            [(0.0, 1.0), (2.0, 8.0), (9.0, 10.0)], 10.0, tmp_path / "a.srt")
    text = (tmp_path / "a.srt").read_text(encoding="utf-8")
    assert text.startswith("1\n00:00:00,000 --> 00:00:01,600\nមុន\nbefore\n")
    assert "2\n00:00:09,000 --> 00:00:10,000\nក្រោយ\nafter\n" in text and "3\n" not in text


# ---------------------------------------------------------------- a video without sound

def test_a_silent_video_takes_its_times_from_the_storyboard(tmp_path):
    sb = {"captions": ["មួយ", "ពីរ"], "spans": [[0, 2.5], [3, 5]]}
    assert line_timings(sb, tmp_path) == ([(0, 2.5), (3, 5)], 5)
    assert line_timings({**sb, "end": 6.5}, tmp_path)[1] == 6.5
    with pytest.raises(SystemExit, match="1:1"):
        line_timings({**sb, "spans": [[0, 2.5]]}, tmp_path)


def test_a_silent_video_has_no_audio_track(tmp_path):
    silent = youtube_video.encoder(tmp_path / "a.mp4", None)
    assert "-an" in silent and "aac" not in silent and silent.count("-i") == 1
    spoken = youtube_video.encoder(tmp_path / "a.mp4", tmp_path / "a.wav", 2)
    assert "-an" not in spoken and "aac" in spoken and spoken[spoken.index("-ss") + 1] == "2.000"


@pytest.mark.parametrize("sb, message", [
    ({"music": {"synth": "ambient"}}, "narration"),
    ({"narration": "n"}, "lockup"),
])
def test_sound_settings_that_cannot_work_are_refused(sb, message, tmp_path):
    with pytest.raises(SystemExit, match=message):
        youtube_video.prepare(sb, tmp_path)


def test_a_scene_can_cut_or_fade_in_faster():
    scenes = [{"t0": 0.0}, {"t0": 10.0, "fade": 0.0}, {"t0": 20.0, "fade": 0.5}, {"t0": 30.0}]
    assert youtube_video.fading_in(scenes, 1, 9.99) == 0.0          # a cut: nothing before it starts
    assert youtube_video.fading_in(scenes, 2, 19.4) == 0.0 < youtube_video.fading_in(scenes, 2, 19.8) < 1.0
    assert 0.0 < youtube_video.fading_in(scenes, 3, 29.0)           # the usual cross-fade
    assert youtube_video.fading_in(scenes, 4, 40.0) == 0.0          # after the last scene


def test_frames_are_not_drawn_far_ahead_of_the_encoder():
    drawn_so_far = []
    with ThreadPool(4) as pool:
        frames = youtube_video.drawn(pool, lambda n: drawn_so_far.append(n) or n, 5, 500, ahead=32)
        assert next(frames) == 5
        time.sleep(0.3)                                  # a slow encoder: the workers wait for it
        assert len(drawn_so_far) <= 32
        assert list(frames) == list(range(6, 500))       # all of them, in order


def test_translation_in_google_sans(monkeypatch):
    """ "sub_font": "Google Sans" draws the second line in the project's own font, at "sub_size"."""
    asked = []
    draw = youtube_video.text_image
    monkeypatch.setattr(youtube_video, "text_image", lambda *a, **k: asked.append((a[1], k["face"])) or draw(*a, **k))
    youtube_video.caption_image("ម៉ែ", (255, 210, 70), "Mom", "Google Sans", large=True, sub_size=40)
    youtube_video.caption_image("ម៉ែ", (255, 210, 70), "Mom", large=True)
    assert asked == [(40, None), (34, youtube_video.SUB_FONT)]
