"""Beat effects in song videos: found on the beat, calm when the song is, and safe to look at."""
import numpy as np
import pytest
from PIL import Image

from khmer_tts import beats
from khmer_tts.beats import Beat, Hit

SR, FPS = 22050, 30


def drums(bpm: float, seconds: float, loud=(1.0, 0.5, 0.6, 0.5), first=0.5):
    """A drum on every beat, hardest on the first of each bar: (audio, beat times)."""
    audio = np.random.default_rng(0).normal(0, 0.002, int(seconds * SR)).astype(np.float32)
    times = np.arange(first, seconds - 0.4, 60 / bpm)
    k = np.arange(int(0.2 * SR)) / SR
    for i, t in enumerate(times):
        s = int(t * SR)
        audio[s:s + len(k)] += loud[i % 4] * np.sin(2 * np.pi * 70 * k) * np.exp(-k * 18)
    return audio, times


@pytest.mark.parametrize("value, effects", [
    (None, ()), (False, ()), ([], ()), (True, ("zoom", "shake", "flash")), ("rgb", ("rgb",)), (["zoom", "rgb"], ("zoom", "rgb")),
])
def test_effects_from_the_storyboard(value, effects):
    assert beats.parse(value) == effects


def test_mistakes_in_the_storyboard_are_explained():
    with pytest.raises(SystemExit, match="'zom'"):
        beats.parse(["zom"])
    for power in (0, -1, 5):
        with pytest.raises(SystemExit, match="beat_power"):
            beats.parse_power(power)


@pytest.mark.parametrize("bpm", [76, 104, 120, 160])
def test_beats_are_found_within_a_frame_or_so(bpm):
    audio, times = drums(bpm, 16)
    found = beats.find(audio, SR)
    assert len(found) == pytest.approx(len(times), abs=2)
    assert all(np.min(np.abs(times - b.time)) < 1.5 / FPS for b in found)


def test_a_bar_starts_on_its_hardest_beat():
    audio, times = drums(120, 16)
    firsts = [b.time for b in beats.find(audio, SR) if b.first]
    assert len(firsts) >= 6
    assert all(np.argmin(np.abs(times - t)) % 4 == 0 for t in firsts)


def test_silence_has_no_beats():
    assert beats.find(np.zeros(SR * 5, np.float32), SR) == []
    assert beats.find(np.zeros(0, np.float32), SR) == []


def test_a_hit_is_hardest_on_the_beat_then_fades():
    song = [Beat(1.0, 1.0, True), Beat(1.5, 0.5, False)]
    assert beats.hit_at(song, 0.5, FPS) == Hit()
    on, later = beats.hit_at(song, 1.0, FPS), beats.hit_at(song, 1.3, FPS)
    assert on.bar == on.beat == 1.0
    assert 0 < later.bar < 0.2
    second = beats.hit_at(song, 1.5, FPS)
    assert second.beat == 0.5 and second.bar < 0.05  # no shake or flash on the second beat


def test_a_beat_between_two_frames_counts_on_the_nearest():
    song = [Beat(1.01, 1.0, True)]
    assert beats.hit_at(song, 1.0, FPS).bar == 1.0


def picture():
    return Image.fromarray(np.random.default_rng(1).integers(60, 200, (320, 180, 3), np.uint8)).convert("RGBA")


def test_a_quiet_moment_leaves_the_frame_alone():
    frame = picture()
    assert beats.apply(frame, Hit(), beats.EFFECTS) is frame
    assert beats.apply(frame, Hit(1.0, 1.0), ()) is frame


@pytest.mark.parametrize("effect", beats.EFFECTS)
@pytest.mark.parametrize("age", [0.0, 0.05, 0.1])
def test_effects_never_uncover_the_edge_of_the_frame(effect, age):
    out = beats.apply(picture(), Hit(1.0, 1.0, age), (effect,), beats.MAX_POWER)
    assert out.size == (180, 320) and out.mode == "RGBA"
    arr = np.asarray(out)
    assert arr[..., :3].min() >= 60 and (arr[..., 3] == 255).all()  # nothing black or see-through came in
    assert not np.array_equal(arr, np.asarray(picture()))


def test_flashes_stay_well_below_three_a_second():
    fast = [Beat(i * 60 / 200, 1.0, i % beats.BAR == 0) for i in range(60)]  # 200 beats a minute
    black = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
    light = [int(np.asarray(beats.apply(black, beats.hit_at(fast, n / FPS, FPS), ("flash",)))[3, 4, 0])
             for n in range(FPS * 15)]
    flashes = [n for n in range(1, len(light)) if light[n] > light[n - 1] + 20]
    assert 10 <= len(flashes) and min(np.diff(flashes)) >= FPS  # at least a second apart


def test_the_flash_stays_off_the_lyrics():
    from khmer_tts.story_video import CARD_CY, H, LYRIC_CY, W
    black = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    out = np.asarray(beats.apply(black, Hit(1.0, 1.0), ("flash",)))
    assert out[CARD_CY, W // 2, 0] > 120
    assert out[LYRIC_CY - 60:, :, 0].max() < 12
