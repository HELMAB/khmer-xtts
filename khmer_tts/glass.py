"""Clear-glass look for explainer videos: storyboard "glass": true, scene "widgets" and "particles".

The style follows an iOS-widget reference the user picked: nearly transparent panels that blur what is
behind them, a thin light rim that is brightest at the top-left and bottom-right corners, a soft inner glow,
and white, left-aligned text (small uppercase eyebrow, big number, quiet second line). Square tiles carry
thin white line icons. Widgets float gently and get a light sweep as they appear. They read best on the
dark backdrop, so place them beside or under windows rather than on top of white screenshots.

Scene widgets (each pops in at its `line`, placed at `x`, `y` in frame pixels, `w`/`h` optional):
  {"kind": "stat", "eyebrow": "DEMO CONTENT", "value": "140", "unit": "+ posts", "sub": "...", "count": 140}
  {"kind": "card", "eyebrow": "LANGUAGES", "title": "ខ្មែរ + English", "sub": "/ and /en/"}
  {"kind": "toggle", "eyebrow": "SECURITY", "label": "Login lockout"}     switch flips on
  {"kind": "icon", "icon": "lock"}                                         square tile, line icon
  {"kind": "status", "text": "Live on WordPress.org"}                      pill with a pulsing dot
Icons: lock, mail, share, download, globe, bolt, shield, chart, text.
A dashboard row under a window: two 375-wide cards at x 100 and 505, or one card + two 175 tiles
(x 100, 505, 705). Keep x + w <= ~880 (TikTok's button rail) and the bottom above ~1230 (captions).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

RADIUS = 34
TINT = (205, 215, 255, 20)   # clear glass: a breath of cool white
INK, SUB = (255, 255, 255), (196, 202, 222)  # text on the glass: main, secondary
EYEBROW = (206, 211, 230)
PAD = 30
SHINE_S = 0.9   # seconds the light sweep takes
BOB_S = 3.6     # seconds per float cycle
GLOW = None     # rim/inner glow colour; None = the accent (storyboard "glass_glow" sets it)


def _v():
    from . import video  # late import: video imports this module
    return video


def _shape(w: int, h: int, radius: int) -> Image.Image:
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    return m


def panel(w: int, h: int, radius: int = RADIUS, tint=TINT) -> Image.Image:
    """A clear glass slab: faint fill (a little stronger at the top), a rim lit at the top-left and
    bottom-right corners, and a soft inner glow tinted with the accent."""
    V = _v()
    shape = _shape(w, h, radius)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = Image.new("RGBA", (w, h), tint[:3] + (0,))
    fill = tint[3] * (1.35 - 0.7 * yy / h)
    img.putalpha(ImageChops.multiply(Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8), "L"), shape))

    # rim brightness: two lit corners, dim sides
    u, v = xx / w, yy / h
    lit = np.maximum(np.exp(-(u + v) * 2.4), 0.85 * np.exp(-((1 - u) + (1 - v)) * 2.8))
    rim_a = Image.fromarray(np.clip(55 + 200 * lit, 0, 255).astype(np.uint8), "L")
    line = Image.new("L", (w, h), 0)
    ImageDraw.Draw(line).rounded_rectangle((1, 1, w - 2, h - 2), radius=radius, outline=255, width=2)

    # inner glow: the rim blurred inward, tinted toward the accent
    acc = np.array(GLOW or V.HIGHLIGHT, np.float32)
    glow_col = tuple(int(c) for c in 0.55 * np.array((255, 255, 255)) + 0.45 * acc)
    glow_a = ImageChops.multiply(line.filter(ImageFilter.GaussianBlur(9)).point(lambda p: min(255, p * 3)), shape)
    glow = Image.new("RGBA", (w, h), glow_col + (0,))
    glow.putalpha(ImageChops.multiply(glow_a, rim_a).point(lambda p: p * 55 // 100))
    img.alpha_composite(glow)

    rim = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    rim.putalpha(ImageChops.multiply(line, rim_a))
    img.alpha_composite(rim)
    return img


_MASKS: dict = {}


def mask_of(img: Image.Image) -> Image.Image:
    key = (id(img), img.size)
    if key not in _MASKS:
        _MASKS[key] = img.getchannel("A").point(lambda v: 255 if v > 4 else 0)
    return _MASKS[key]


_SHADOWS: dict = {}
SHADOW_PAD = 40


def drop_shadow(mask: Image.Image) -> Image.Image:
    """A soft dark shadow with a faint accent glow around a glass shape (padded by SHADOW_PAD)."""
    key = (id(mask), mask.size)
    if key not in _SHADOWS:
        V = _v()
        w, h = mask.size
        size = (w + 2 * SHADOW_PAD, h + 2 * SHADOW_PAD)
        a = Image.new("L", size, 0)
        a.paste(mask.point(lambda v: v * 120 // 255), (SHADOW_PAD, SHADOW_PAD + 12))
        out = Image.new("RGBA", size, (0, 0, 0, 0))
        out.putalpha(a.filter(ImageFilter.GaussianBlur(18)))
        g = Image.new("L", size, 0)
        g.paste(mask.point(lambda v: v * 60 // 255), (SHADOW_PAD, SHADOW_PAD))
        glow = Image.new("RGBA", size, tuple(GLOW or V.HIGHLIGHT) + (0,))
        glow.putalpha(g.filter(ImageFilter.GaussianBlur(22)))
        out.alpha_composite(glow)
        _SHADOWS[key] = out
    return _SHADOWS[key]


def frost(frame: Image.Image, mask: Image.Image, x: int, y: int, a: float) -> None:
    """Blur (and very slightly lift) the frame under `mask` (the glass shape) in place."""
    w, h = mask.size
    region = frame.crop((x, y, x + w, y + h)).convert("RGB")
    small = region.resize((max(1, w // 10), max(1, h // 10)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
    blurred = Image.blend(small.resize((w, h), Image.BICUBIC), Image.new("RGB", (w, h), (120, 130, 170)), 0.06)
    frame.paste(blurred, (x, y), mask if a >= 0.999 else mask.point(lambda v: int(v * a)))


def shine(img: Image.Image, mask: Image.Image, p: float) -> Image.Image:
    """A diagonal light band crossing the glass, p 0 -> 1."""
    w, h = img.size
    xx = np.arange(w, dtype=np.float32)[None, :] + np.arange(h, dtype=np.float32)[:, None] * 0.55
    pos = -0.25 * w + p * (1.5 * w + 0.55 * h)
    band = np.exp(-((xx - pos) / (w * 0.07 + 24)) ** 2) * 70 * (np.asarray(mask, np.float32) / 255)
    layer = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    layer.putalpha(Image.fromarray(band.astype(np.uint8), "L"))
    out = img.copy()
    out.alpha_composite(layer)
    return out


def bob(el, t: float) -> int:
    return int(round(el.bob * math.sin(2 * math.pi * (t - el.t_in) / BOB_S)))


# ---------------------------------------------------------------- line icons

def _icon(name: str, size: int, color=(255, 255, 255)) -> Image.Image:
    """Thin line icon drawn on a 100-unit grid at 4x, then scaled down."""
    S = 4
    img = Image.new("RGBA", (100 * S, 100 * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, lw = color + (255,), 6 * S

    def P(*pts):
        return [(x * S, y * S) for x, y in pts]

    def line(*pts):
        d.line(P(*pts), fill=c, width=lw, joint="curve")
        for x, y in pts:  # round caps
            d.ellipse((x * S - lw / 2, y * S - lw / 2, x * S + lw / 2, y * S + lw / 2), fill=c)

    if name == "lock":
        d.rounded_rectangle(P((22, 46), (78, 88)), radius=8 * S, outline=c, width=lw)
        d.arc(P((32, 14), (68, 62)), 180, 360, fill=c, width=lw)
        line((32, 38), (32, 46))
        line((68, 38), (68, 46))
        line((50, 62), (50, 72))
    elif name == "mail":
        d.rounded_rectangle(P((14, 26), (86, 74)), radius=8 * S, outline=c, width=lw)
        line((18, 32), (50, 54), (82, 32))
    elif name == "share":
        for x, y in ((72, 22), (28, 50), (72, 78)):
            d.ellipse(P((x - 10, y - 10), (x + 10, y + 10)), outline=c, width=lw)
        line((37, 45), (63, 28))
        line((37, 55), (63, 72))
    elif name == "download":
        line((50, 14), (50, 62))
        line((32, 46), (50, 64), (68, 46))
        line((18, 64), (18, 84), (82, 84), (82, 64))
    elif name == "globe":
        d.ellipse(P((14, 14), (86, 86)), outline=c, width=lw)
        d.ellipse(P((34, 14), (66, 86)), outline=c, width=lw)
        line((14, 50), (86, 50))
        d.arc(P((14, -8), (86, 40)), 30, 150, fill=c, width=lw // 2 + 2)
        d.arc(P((14, 60), (86, 108)), 210, 330, fill=c, width=lw // 2 + 2)
    elif name == "bolt":
        d.line(P((56, 10), (26, 56), (48, 56), (42, 90), (74, 42), (52, 42), (56, 10)), fill=c, width=lw, joint="curve")
    elif name == "shield":
        d.line(P((50, 12), (80, 24), (78, 56), (50, 88), (22, 56), (20, 24), (50, 12)), fill=c, width=lw, joint="curve")
        line((36, 50), (46, 60), (64, 40))
    elif name == "chart":
        line((16, 84), (84, 84))
        for x, top in ((28, 60), (50, 40), (72, 22)):
            line((x, 76), (x, top))
    elif name == "text":
        V = _v()
        t = V.text_image("Aa", 64 * S, "Medium", color, max_w=10_000, line_gap=1.1)
        img.alpha_composite(t, ((img.width - t.width) // 2, (img.height - t.height) // 2))
    else:
        raise SystemExit(f"unknown icon {name!r}")
    return img.resize((size, size), Image.LANCZOS)


# ---------------------------------------------------------------- widgets

def _eyebrow(text: str) -> Image.Image:
    return _v().tracked(text, 22, EYEBROW, weight="Medium", track=0.12)


def _stat(wd: dict):
    V = _v()
    w, h = wd.get("w", 375), wd.get("h", 210)
    base = panel(w, h)
    eb = _eyebrow(wd.get("eyebrow", wd.get("label", "")))
    base.alpha_composite(eb, (PAD, PAD - 4))
    unit = V.text_image(wd["unit"], 30, "Medium", SUB, max_w=10_000, line_gap=1.3) if wd.get("unit") else None
    sub = V.text_image(wd["sub"], 26, "Medium", SUB, max_w=w - 2 * PAD, align="left", line_gap=1.3) if wd.get("sub") else None
    if sub:
        base.alpha_composite(sub, (PAD, h - sub.height - PAD + 14))
    vsize = wd.get("size", 68)
    cache: dict = {}

    def face(value: str) -> Image.Image:
        if value not in cache:
            img = base.copy()
            v = V.text_image(value, vsize, "Bold", INK, max_w=10_000, line_gap=1.15)
            vy = PAD + eb.height - 12
            img.alpha_composite(v, (PAD - 4, vy))
            if unit:
                img.alpha_composite(unit, (PAD + v.width + 6, vy + v.height - unit.height - 8))
            cache[value] = img
        return cache[value]

    final = face(wd["value"])
    if "count" not in wd:
        return final, None
    n = int(wd["count"])
    state = {"t_in": 0.0}

    def anim(t: float):
        p = min(1.0, max(0.0, (t - state["t_in"] - 0.1) / 1.0))
        return face(str(round(n * (1 - (1 - p) ** 3)))) if p < 1 else final
    anim.state = state
    return final, anim


def _card(wd: dict):
    V = _v()
    w, h = wd.get("w", 375), wd.get("h", 210)
    img = panel(w, h)
    y = PAD - 4
    if wd.get("eyebrow"):
        eb = _eyebrow(wd["eyebrow"])
        img.alpha_composite(eb, (PAD, y))
        y += eb.height + 8
    title = V.text_image(wd["title"], wd.get("size", 44), "Bold", INK, max_w=w - 2 * PAD, align="left", line_gap=1.3)
    img.alpha_composite(title, (PAD - 2, y))
    if wd.get("sub"):
        sub = V.text_image(wd["sub"], 26, "Medium", SUB, max_w=w - 2 * PAD, align="left", line_gap=1.3)
        img.alpha_composite(sub, (PAD, h - sub.height - PAD + 6))
    return img, None


def _toggle(wd: dict):
    V = _v()
    w, h = wd.get("w", 375), wd.get("h", 210)
    base = panel(w, h)
    eb = _eyebrow(wd.get("eyebrow", "SETTING"))
    base.alpha_composite(eb, (PAD, PAD - 4))
    label = V.text_image(wd["label"], 38, "Bold", INK, max_w=w - 2 * PAD, align="left", line_gap=1.3)
    base.alpha_composite(label, (PAD - 2, PAD + eb.height + 4))
    sw, sh = 96, 54
    x0, y0 = w - sw - PAD, h - sh - PAD + 4
    states = []
    for k in range(9):
        p = k / 8
        img = base.copy()
        d = ImageDraw.Draw(img)
        off, on = np.array((255, 255, 255, 46)), np.array(V.HIGHLIGHT + (255,))
        d.rounded_rectangle((x0, y0, x0 + sw, y0 + sh), radius=sh // 2, fill=tuple(int(c) for c in off + (on - off) * p))
        kx = x0 + 5 + p * (sw - sh)
        d.ellipse((kx, y0 + 5, kx + sh - 10, y0 + sh - 5), fill=(255, 255, 255))
        states.append(img)
    # the status word ("On" by default) appears once the switch has flipped
    on_text = V.text_image(wd.get("sub", "On"), 26, "Medium", SUB, max_w=10_000, line_gap=1.3)
    states[-1].alpha_composite(on_text, (PAD, h - on_text.height - PAD + 6))
    state = {"t_in": 0.0}

    def anim(t: float):
        p = min(1.0, max(0.0, (t - state["t_in"] - 0.45) / 0.3))
        return states[round(p * 8)]
    anim.state = state
    return states[-1], anim


def _icon_tile(wd: dict):
    s = wd.get("w", 175)
    img = panel(s, wd.get("h", s), radius=40)
    ic = _icon(wd["icon"], int(s * 0.38))
    img.alpha_composite(ic, ((s - ic.width) // 2, (img.height - ic.height) // 2))
    return img, None


def _status(wd: dict):
    V = _v()
    t = V.text_image(wd["text"], 32, "Medium", INK, max_w=10_000, line_gap=1.3)
    h = t.height + 36
    w = t.width + 100
    base = panel(w, h, radius=h // 2)
    base.alpha_composite(t, (68, 18))
    col = tuple(int(c) for c in V.hex_rgb(wd["color"])) if wd.get("color") else (46, 204, 113)
    frames = []
    for k in range(12):
        img = base.copy()
        d = ImageDraw.Draw(img)
        r = 10 + 8 * math.sin(math.pi * k / 12)
        cx, cy = 38, h // 2
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col + (int(110 * (1 - k / 12)),))
        d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=col + (255,))
        frames.append(img)
    state = {"t_in": 0.0}

    def anim(t: float):
        return frames[int((t - state["t_in"]) * 10) % 12]
    anim.state = state
    return frames[0], anim


KINDS = {"stat": _stat, "card": _card, "toggle": _toggle, "icon": _icon_tile, "status": _status}


def build_widgets(widgets: list, at, sfx: list) -> list:
    V = _v()
    els = []
    for k, wd in enumerate(widgets):
        if wd["kind"] not in KINDS:
            raise SystemExit(f"unknown widget {wd['kind']!r} ({', '.join(KINDS)})")
        img, anim = KINDS[wd["kind"]](wd)
        t_in = at(wd["line"]) + wd.get("delay", 0.15)
        if anim:
            anim.state["t_in"] = t_in
        x, y = wd["x"], wd["y"]
        if x + img.width > V.RAIL_X + 10:
            print(f"  widget {wd.get('label') or wd.get('text') or wd.get('title') or wd.get('icon')!r} "
                  f"reaches x={x + img.width}, under TikTok's buttons")
        els.append(V.Element(img, x, y, t_in, dy=30, scale_in=True, anim=anim, glass=True,
                             bob=wd.get("bob", 5) * (1 if k % 2 else -1)))
        sfx.append((t_in, "pop"))
        if wd["kind"] == "toggle":
            sfx.append((t_in + 0.5, "ding"))
    return els


# ---------------------------------------------------------------- particles

class Particles:
    """Small glowing specks drifting upward over the background ("particles": true)."""

    def __init__(self, color, n: int = 46, seed: int = 7):
        V = _v()
        rng = np.random.default_rng(seed)
        self.p = [(rng.uniform(0, V.W), rng.uniform(0, V.H), rng.uniform(14, 40), rng.uniform(0.15, 0.6),
                   rng.uniform(0, 6.28)) for _ in range(n)]
        self.sprites = {}
        for r in (3, 5, 8):
            s = Image.new("RGBA", (r * 8, r * 8), (0, 0, 0, 0))
            ImageDraw.Draw(s).ellipse((r * 3, r * 3, r * 5, r * 5), fill=color + (255,))
            g = s.filter(ImageFilter.GaussianBlur(r * 1.2))
            g.alpha_composite(s)
            self.sprites[r] = g
        self.H = V.H

    def draw(self, frame: Image.Image, t: float) -> None:
        for i, (x0, y0, speed, a, ph) in enumerate(self.p):
            r = (3, 5, 8)[i % 3]
            s = self.sprites[r]
            y = (y0 - speed * t) % (self.H + 80) - 40
            x = x0 + 18 * math.sin(t / 3 + ph)
            alpha = a * (0.6 + 0.4 * math.sin(t * 1.3 + ph))
            xi, yi = int(x) - s.width // 2, int(y) - s.height // 2
            if 0 <= xi and xi + s.width <= frame.width and 0 <= yi and yi + s.height <= frame.height:
                frame.alpha_composite(_fade(s, alpha), (xi, yi))


_FADES: dict = {}


def _fade(img: Image.Image, a: float) -> Image.Image:
    key = (id(img), round(a, 1))
    if key not in _FADES:
        out = img.copy()
        out.putalpha(img.getchannel("A").point(lambda v: int(v * key[1])))
        _FADES[key] = out
    return _FADES[key]
