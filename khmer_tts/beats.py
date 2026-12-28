"""Beat effects for song videos (storyboard "beat_fx"): the picture hits on the music's beat.

    "beat_fx": true                    zoom, shake and flash
    "beat_fx": ["zoom", "rgb"]         only these
    "beat_power": 1.0                  how hard they hit (0.5 = gentle, 1.5 = strong)

    zoom    the picture punches in: a little on every beat, more on the first beat of a bar
    shake   a short camera shake on the first beat of a bar
    flash   a burst of light over the photo on the first beat of a bar (never on every beat: more than three
            flashes a second can trigger seizures)
    rgb     red and blue split apart for a moment on the first beat of a bar (glitch look)
A beat hits as hard as the song does there, so a quiet intro stays calm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

EFFECTS = ("zoom", "shake", "flash", "rgb")
DEFAULT = ("zoom", "shake", "flash")
BAR = 4             # beats in a bar
MAX_POWER = 2.0

ZOOM_BEAT, ZOOM_BAR = 0.022, 0.075   # extra scale at the top of a hit
SHAKE_PX, RGB_PX = 26, 14
FLASH_ALPHA = 0.55
FLASH_CY, FLASH_R = 0.38, 0.42   # around the photo, in frame heights; gone by the lyrics (light there would
                                 # show the edges of their soft shadow as a grey box)


@dataclass(frozen=True)
class Beat:
    time: float       # seconds into the clip
    strength: float   # 0..1, how hard the song hits here
    first: bool       # first beat of a bar


@dataclass(frozen=True)
class Hit:
    beat: float = 0.0   # 0..1, every beat
    bar: float = 0.0    # 0..1, first beat of a bar only
    age: float = 0.0    # seconds since that first beat


def parse(value) -> tuple[str, ...]:
    """The storyboard's "beat_fx" as effect names."""
    if not value:
        return ()
    if value is True:
        return DEFAULT
    names = [value] if isinstance(value, str) else list(value)
    unknown = [n for n in names if n not in EFFECTS]
    if unknown:
        raise SystemExit(f'"beat_fx": unknown effect {unknown[0]!r}; use true or some of {", ".join(EFFECTS)}')
    return tuple(names)


def parse_power(value) -> float:
    power = float(value)
    if not 0 < power <= MAX_POWER:
        raise SystemExit(f'"beat_power" must be above 0 and at most {MAX_POWER:g}, got {value}')
    return power


# ---------------------------------------------------------------- finding the beats

def first_beat(strengths: np.ndarray) -> int:
    """Which of the first BAR beats starts a bar: the position that hits hardest over the whole clip."""
    if len(strengths) < BAR:
        return 0
    return int(np.argmax([strengths[i::BAR].mean() for i in range(BAR)]))


def find(audio: np.ndarray, sr: int) -> list[Beat]:
    """The beats of a mono clip that can be heard (the tracker also counts on through silence)."""
    import librosa  # slow to import, and only these videos need it

    if not len(audio) or not np.any(audio):
        return []
    hop = 2 ** round(math.log2(sr / 172))  # steps of ~6 ms; the default (23 ms at 22 kHz) is nearly a video frame
    _, times = librosa.beat.beat_track(y=audio, sr=sr, hop_length=hop, units="time", trim=False)
    if not len(times):
        return []
    # strength: the low end (kick, bass drum) just after each beat, against the clip's hardest beats
    n = int(0.12 * sr)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    low = (freqs >= 35) & (freqs < 200)
    raw = np.zeros(len(times))
    for i, t in enumerate(times):
        s = int(max(0.0, t - 0.03) * sr)
        clip = audio[s:s + n]
        raw[i] = np.abs(np.fft.rfft(np.pad(clip, (0, n - len(clip))) * np.hanning(n)))[low].mean()
    strengths = np.clip(raw / (np.percentile(raw, 90) + 1e-9), 0, 1)
    k = first_beat(strengths)
    return [Beat(float(t), float(s), i % BAR == k) for i, (t, s) in enumerate(zip(times, strengths)) if s > 0.05]


# ---------------------------------------------------------------- one moment in time

def punch(age: float) -> float:
    """The shape of a hit, 1 at the beat and falling to 0: this decides how the effect feels.
    A smaller number is snappier (0.08 = hard, club), a larger one softer (0.25 = floating)."""
    return math.exp(-age / 0.13)


def hit_at(beats: list[Beat], t: float, fps: int) -> Hit:
    """How hard the picture is hit at time t. A beat counts from the frame nearest to it."""
    now = t + 0.5 / fps
    beat = next((b for b in reversed(beats) if b.time <= now), None)
    bar = next((b for b in reversed(beats) if b.first and b.time <= now), None)
    if beat is None:
        return Hit()
    age = max(0.0, t - bar.time) if bar else 0.0
    return Hit(beat=beat.strength * punch(max(0.0, t - beat.time)),
               bar=bar.strength * punch(age) if bar else 0.0, age=age)


# ---------------------------------------------------------------- drawing

@lru_cache(maxsize=2)
def burst(w: int, h: int, light) -> Image.Image:
    """The flash at full strength: light over the photo, fading to nothing around it."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    p = np.clip(1 - np.hypot(x - w / 2, y - h * FLASH_CY) / (h * FLASH_R), 0, 1)
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = light
    img[..., 3] = p * p * (3 - 2 * p) * 255
    return Image.fromarray(img)


def apply(frame: Image.Image, hit: Hit, effects: tuple[str, ...], power: float = 1.0,
          light=(255, 248, 230)) -> Image.Image:
    """The frame with the hit's effects. Drawn before the lyrics, so the words stay still and readable."""
    beat, bar = hit.beat * power, hit.bar * power
    if max(beat, bar) < 0.02 or not effects:
        return frame
    w, h = frame.size
    zoom = ZOOM_BEAT * beat + ZOOM_BAR * bar if "zoom" in effects else 0.0
    dx = dy = 0.0
    if "shake" in effects:
        dx = SHAKE_PX * bar * math.cos(2 * math.pi * 9 * hit.age)
        dy = SHAKE_PX * 0.7 * bar * math.sin(2 * math.pi * 7 * hit.age + 0.8)
    split = RGB_PX * bar if "rgb" in effects else 0.0

    # crop box: zoomed enough that neither the shake nor the colour split uncovers the frame's edge
    scale = 1 + max(zoom, 2.02 * (abs(dx) + split) / w, 2.02 * abs(dy) / h)
    cw, ch = w / scale, h / scale

    def crop(img: Image.Image, shift: float) -> Image.Image:
        x = min(max((w - cw) / 2 + dx + shift, 0.0), w - cw)
        y = min(max((h - ch) / 2 + dy, 0.0), h - ch)
        return img.resize((w, h), Image.BILINEAR, box=(x, y, x + cw, y + ch))

    if split >= 0.5:
        r, g, b, a = frame.split()
        out = Image.merge("RGBA", (crop(r, -split), crop(g, 0), crop(b, split), a))
    elif scale > 1.0005:
        out = crop(frame, 0)
    else:
        out = frame
    if "flash" in effects:
        k = min(0.8, FLASH_ALPHA * bar * bar)  # squared: gone before the zoom has settled
        if k > 0.004:
            glow = burst(w, h, tuple(light)).copy()
            glow.putalpha(glow.getchannel("A").point(lambda v: int(v * k)))
            out = Image.alpha_composite(out, glow)
    return out
