"""Landscape (YouTube, 1920x1080) narrated video: an article's images with slow camera moves, text on the left,
an audio visualizer, captions, and the music bed under the narration. No sound effects.

Look (after Khmer storytelling channels such as វិភាគរឿង): a dark, smoky left side made from the current image
blurred, the image itself as a large panel on the right whose left edge dissolves into the dark, a small brand
mark top-left, and the section's kicker / big title / points (or a quote) revealed as they are spoken.

Storyboard ("style": "youtube"; example videos/dog_barking_youtube.json):
    tts_text, narration, output, accent, music, lockup {name, tag}
    images     {key: file}
    captions   one per TTS line (burned in unless "burn_captions": false; an .srt is always written)
    captions_sub  optional, one per caption: a smaller second line under it (e.g. the original Chinese lyric of a
               translated song); "sub_font" = a font file for it (default Heiti SC, since Google Sans has no CJK), or
               "Google Sans" for a translation in Khmer or English; "sub_size" = its size (default 34)
    layout     "points" (default: kicker, title, numbered points, bottom captions, full-width visualizer),
               "paragraph" (the narration as running pages in the left column, unread lines gray, small visualizer) or
               "minimal" (left side empty, slim visualizer under the brand mark, one-line caption at the bottom)
    panel      "right" (default: image panel on the right, dissolving into a smoky left side) or "full" (the
               camera shot fills the whole frame, no dark side; the user's mark-up of the 3646 cut)
    aspect     "landscape" (default, 1920x1080) or "vertical" (1080x1920 TikTok cut; needs "panel": "full"): brand
               mark, visualizer and captions sit inside TikTok's safe area (above its caption block, left of its
               button rail); shots are framed in the image's pixels as usual, the view just turns 9:16;
               or "feed" (1080x1350 Facebook/Instagram 4:5 feed cut; needs "panel": "full"; brand mark, visualizer
               and caption stack up in the bottom quarter, clear of the feed's overlaid buttons)
    brand      "minimal" only: "top" (default: brand mark + visualizer top-left) or "bottom" (both centred just
               above the caption, the user's mark-up of the 3646 cut)
    scenes     {"type": "headline" | "quote", "line", ... as in the explainer, plus
                "shot": {"image": key, "from": [x, y, zoom], "to": [x, y, zoom]}   (cover crop, image pixels)
                    or  {"image": key, "card": true}                               (whole image as a card)}
    tail       seconds after the narration (default 4)
    visualizer false hides the audio visualizer (default true; the Laravel course asked for none from lesson 6)
    scrim      how dark the fade behind the captions is with "panel": "full", 0 to 1 (default 1; 0.6 keeps a painting visible)
    disclosure a small label top-right for the whole video, e.g. "សំឡេង AI"
    lockup     may be left out: no brand mark

A video without sound (captions and pictures only): leave out "tts_text", "narration" and "music", and give
    spans      [[start, end], ...] in seconds, one per caption ("end": where the last one stops, default its span's end)
The MP4 then has no audio track at all, so an app's own sound can be put on it, and there is no visualizer.

"look": "2027" (with "layout": "minimal", "panel": "full", "brand": "bottom") opens on a hook and marks the way through:
    captions   larger, at most two lines, starting at a fixed height; *marked* words in the accent colour (without marks,
               the numbers); see cards.py
    scenes     may also have
                 "card"     {"lines": ["អ្នកណា", "*ចាស់ជាងគេ?*"], "label", "sub", "chip"}: big text instead of the brand mark,
                            visualizer and caption (see cards.title_card). On the first scene it is the hook, there from the
                            first frame and spoken as TTS line 1; later it is a lesson or takeaway over the blurred picture.
                            "caption": true in the card keeps the spoken line on screen as well
                 "counter"  "១ / ២" or "ដំរី ១ / ៣": which point this is, or who is speaking (top-left)
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

from .video import (LATIN, RAIL_X, SAFE_TOP, TEXT, default_workers, font, font_file, hex_rgb, line_timings, load_storyboard, mix_audio,
                    output_path, text_image, with_alpha, wrap)
from . import cards
from .article import read_lines
from .voices import PROJECT_ROOT

W, H, FPS = 1920, 1080, 30
PANEL_X = 700                     # image panel: x PANEL_X..W, full height
PANEL_W = W - PANEL_X
FEATHER = 460                     # px over which the panel's left edge dissolves
COL_X, COL_W = 110, 780           # text column
KICKER_Y = 210
CAPTION_CY = 975
VIS_BASE, VIS_H, VIS_BARS = 1074, 64, 96
ANIM, XFADE = 0.8, 1.2            # element entrance, scene cross-fade (seconds)
MAX_ZOOM = 1.8
# "layout": "paragraph" — the narration as a page of running text in the left column (whole sentences, as many as
# fit; spoken and current lines white, the rest gray, each line turning white as it is read), and the visualizer as a
# compact mirrored strip in a small box under it (the user's mark-ups of the first two cuts)
PAGE_Y, PAGE_BOTTOM = 178, 742   # the page's text area (top-aligned)
PAGE_SIZE, PAGE_GAP = 50, 1.55   # text size, line height factor
UNREAD = (118, 118, 126)
LINE_FADE, PAGE_FADE = 0.35, 0.4
BOX_VIS = (COL_X, 778, 690, 92)  # x, y, w, h of the small visualizer box
# "layout": "minimal" — the left side left empty (just the smoky backdrop), the visualizer in a slim box under the
# brand mark, and the one-line caption centred at the bottom (the user's third mark-up)
TOP_VIS = (COL_X, 150, 0, 60)  # width 0: as wide as the brand mark above it
# "brand": "bottom" — the same brand mark and visualizer, centred over the bottom scrim just above the caption
BOTTOM_LOCKUP_Y, BOTTOM_VIS_Y = 760, 840
CAP_W = 1500                      # caption wrap width
# "aspect": "vertical" (TikTok): its caption block covers y > ~1620 and its button rail x > ~905 (y 900-1610), so
# the brand mark, visualizer and a narrower caption stack up between y ~1230 and ~1560, centred
LANDSCAPE = dict(W=1920, H=1080, CAPTION_CY=975, BOTTOM_LOCKUP_Y=760, BOTTOM_VIS_Y=840, CAP_W=1500)
VERTICAL = dict(W=1080, H=1920, CAPTION_CY=1475, BOTTOM_LOCKUP_Y=1230, BOTTOM_VIS_Y=1310, CAP_W=760)
FEED = dict(W=1080, H=1350, CAPTION_CY=1215, BOTTOM_LOCKUP_Y=1000, BOTTOM_VIS_Y=1080, CAP_W=900)
# "look": "2027": the block starts higher to make room for larger captions, which hang from CAPTION_TOP.
# SAFE = (left, top, right, bottom) for title cards, counter and disclosure
LOOK_2027 = {
    "landscape": dict(BOTTOM_LOCKUP_Y=735, BOTTOM_VIS_Y=800, CAPTION_TOP=865, SAFE=(110, 60, 1810, 1010)),
    "vertical": dict(BOTTOM_LOCKUP_Y=1205, BOTTOM_VIS_Y=1275, CAPTION_TOP=1345, CAP_W=780, SAFE=(100, SAFE_TOP, RAIL_X, 1560)),
    "feed": dict(BOTTOM_LOCKUP_Y=915, BOTTOM_VIS_Y=980, CAPTION_TOP=1045, SAFE=(90, 60, 990, 1290)),
}
CLASSIC = dict(CAPTION_TOP=None, SAFE=(110, 60, 1810, 1010))
CAPTION_TOP, SAFE = None, CLASSIC["SAFE"]
CARD_W = 1150                     # title cards don't run wider than this on a landscape frame
CAPTION_2027 = 60                 # caption size
BOX_BARS = 46
MUTED = (175, 178, 188)
LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"


def ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


# ---------------------------------------------------------------- images

def panel_mask() -> Image.Image:
    x = np.arange(PANEL_W, dtype=np.float32)
    ramp = np.clip(x / FEATHER, 0, 1) ** 1.6
    return Image.fromarray(np.repeat((ramp * 255).astype(np.uint8)[None, :], H, 0), "L")


def smoky(img: Image.Image) -> Image.Image:
    """Full-frame dark backdrop: the image blurred and darkened, with a vignette and grain."""
    src = img.convert("RGB")
    s = max(W / src.width, H / src.height)
    bg = src.resize((math.ceil(src.width * s), math.ceil(src.height * s)), Image.LANCZOS)
    bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
    bg = bg.resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6)).resize((W, H), Image.BICUBIC)
    a = np.asarray(bg, np.float32) * 0.22
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((x - W * 0.35) / (W * 0.8)) ** 2 + ((y - H / 2) / (H * 0.75)) ** 2)
    a *= np.clip(1.15 - 0.6 * r, 0.35, 1)[..., None]
    a += np.random.default_rng(0).normal(0, 1.6, (H, W, 1)).astype(np.float32)
    return Image.fromarray(np.clip(a + 6, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


_ENLARGED: dict = {}  # id(image), height -> (image, enlarged copy, factor); holding the image keeps its id its own


def enlarged(img: Image.Image, h: int, sharpen: bool = False) -> tuple[Image.Image, float]:
    """`img` big enough that the closest zoom still has ~h source pixels of height; shared by all shots of a picture."""
    key = (id(img), h, sharpen)
    if key not in _ENLARGED:
        src = img.convert("RGB")
        k = max(1.0, h * MAX_ZOOM / src.height)
        big = src.resize((round(src.width * k), round(src.height * k)), Image.LANCZOS)
        if sharpen:  # small press photos: firmer edges after the enlargement
            big = big.filter(ImageFilter.UnsharpMask(4, 60, 2))
        _ENLARGED[key] = (img, big, k)
    return _ENLARGED[key][1:]


class Shot:
    """t -> the right-hand panel image (PANEL_W x H) for one scene. `size`: another frame than this style's (W, H)."""

    def __init__(self, spec: dict, img: Image.Image, t0: float, t1: float, px: int = PANEL_X,
                 size: tuple[int, int] | None = None, sharpen: bool = False):
        frame_w, self.h = size or (W, H)
        self.t0, self.t1, self.card = t0, t1, spec.get("card", False)
        self.px, self.pw = px, frame_w - px  # px = 0: the shot fills the frame ("panel": "full")
        src = img.convert("RGB")
        if self.card:  # whole image as a card on a blurred panel, slowly breathing in
            self.back = smoky(src).crop((px, 0, W, H))
            ch = 760  # clear of the caption line
            cw = round(src.width * ch / src.height)
            card = src.resize((cw, ch), Image.LANCZOS).convert("RGBA")
            sh = Image.new("RGBA", (cw + 120, ch + 120), (0, 0, 0, 0))
            ImageDraw.Draw(sh).rectangle((60, 76, 60 + cw, 76 + ch), fill=(0, 0, 0, 200))
            sh = sh.filter(ImageFilter.GaussianBlur(26))
            sh.alpha_composite(card, (60, 60))
            self.cardimg = sh
            return
        self.aspect = self.pw / self.h
        self.src, self.k = enlarged(img, self.h, sharpen)
        self.a, self.b = spec.get("from", [src.width / 2, src.height / 2, 1.0]), spec.get("to") or spec.get("from")

    def view(self, t: float):
        p = ease((t - self.t0) / max(1e-3, self.t1 - self.t0 + XFADE))
        x, y, z = (self.a[i] + (self.b[i] - self.a[i]) * p for i in range(3))
        z = min(MAX_ZOOM, max(1.0, z))
        sw, sh = self.src.width, self.src.height
        vh = min(sh, sw / self.aspect) / z
        vw = vh * self.aspect
        cx, cy = x * self.k, y * self.k
        x0 = min(max(0, cx - vw / 2), sw - vw)
        y0 = min(max(0, cy - vh / 2), sh - vh)
        return x0, y0, vw, vh

    def __call__(self, t: float) -> Image.Image:
        if self.card:
            out = self.back.copy()
            p = ease((t - self.t0) / max(1e-3, self.t1 - self.t0 + XFADE))
            s = 1.0 + 0.035 * p
            c = self.cardimg.resize((round(self.cardimg.width * s), round(self.cardimg.height * s)), Image.BILINEAR)
            out.alpha_composite(c, ((self.pw - c.width) // 2 + (60 if self.px else 0), (H - c.height) // 2 - 70))
            return out
        x0, y0, vw, vh = self.view(t)
        return self.src.resize((self.pw, self.h), Image.BILINEAR, box=(x0, y0, x0 + vw, y0 + vh)).convert("RGBA")


# ---------------------------------------------------------------- text column

def num_pill(n: int, color, ink) -> Image.Image:
    t = text_image(str(n), 34, "Bold", ink, max_w=10_000, line_gap=1.25)
    d = max(t.width + 34, t.height + 10)
    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((0, 0, d - 1, d - 1), fill=color + (255,))
    img.alpha_composite(t, ((d - t.width) // 2, (d - t.height) // 2))
    return img


def page_rows(texts: list[str]) -> list[list[tuple[str, int]]]:
    """Wrap a page's lines as one running paragraph; each token is tagged with the index of its line."""
    f = font(PAGE_SIZE, "Bold")
    joined = " ".join(texts)
    ends, pos = [], 0
    for t in texts:
        pos += len(t)
        ends.append(pos)
        pos += 1
    rows, cur = [], 0
    for row in wrap(joined, f, COL_W):
        out = []
        for tok in row:
            k = joined.find(tok.replace("\u00a0", " "), cur)
            k = cur if k < 0 else k
            cur = k + len(tok)
            out.append((tok, next(i for i, e in enumerate(ends) if k < e + 1)))
        rows.append(out)
    return rows


def page_height(rows) -> int:
    return int(PAGE_SIZE * PAGE_GAP) * len(rows) + int(PAGE_SIZE * 0.45)


_PAGE_CACHE: dict = {}


def page_image(pi: int, read: int) -> Image.Image:
    """Page `pi` with lines 0..read white (English words in the accent) and the rest gray, with a soft shadow."""
    key = (pi, read)
    if key in _PAGE_CACHE:
        return _PAGE_CACHE[key]
    rows, accent = _ST["pages"][pi]["rows"], _ST["accent"]
    f = font(PAGE_SIZE, "Bold")
    space = f.getlength(" ")
    line_h = int(PAGE_SIZE * PAGE_GAP)
    pad = 20
    t = Image.new("RGBA", (COL_W + 8, page_height(rows)), (0, 0, 0, 0))
    d = ImageDraw.Draw(t)
    for r, row in enumerate(rows):
        x, y = 4.0, r * line_h + PAGE_SIZE * 0.22 + PAGE_SIZE
        for tok, li in row:
            col = (accent if LATIN.search(tok) else TEXT) if li <= read else UNREAD
            d.text((x, y), tok, font=f, fill=col, anchor="ls")
            x += f.getlength(tok) + space
    out = Image.new("RGBA", (t.width + 2 * pad, t.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", t.size, (0, 0, 0, 0))
    sh.putalpha(t.getchannel("A").point(lambda v: v * 190 // 255))
    out.alpha_composite(sh, (pad, pad + 3))
    out = out.filter(ImageFilter.GaussianBlur(8))
    out.alpha_composite(t, (pad, pad))
    if len(_PAGE_CACHE) > 64:
        _PAGE_CACHE.clear()
    _PAGE_CACHE[key] = out
    return out


def build_pages(captions: list[str], spans, narration_end: float, scene_lines: set[int],
                sentence_end: list[bool]) -> list[dict]:
    """Greedy pages of whole sentences that fit the text area; a page never crosses a scene start. A sentence too
    long for one page is split at its line breaks."""
    room = PAGE_BOTTOM - PAGE_Y
    sentences, cur = [], []
    for i, c in enumerate(captions):
        if cur and (i + 1) in scene_lines:
            sentences.append(cur)
            cur = []
        cur.append(i)
        if sentence_end[i]:
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    fits = lambda idx: page_height(page_rows([captions[j] for j in idx])) <= room  # noqa: E731
    units = []  # sentences, with any too long for one page split into balanced chunks at line breaks
    for sen in sentences:
        k = 1
        while True:
            size = -(-len(sen) // k)
            chunks = [sen[j:j + size] for j in range(0, len(sen), size)]
            if all(fits(c) for c in chunks) or size == 1:
                break
            k += 1
        units += chunks
    pages, page = [], []
    for u in units:
        if page and ((u[0] + 1) in scene_lines or not fits(page + u)):
            pages.append(page)
            page = []
        page += u
    if page:
        pages.append(page)
    out = []
    for k, lines in enumerate(pages):
        t1 = spans[pages[k + 1][0]][0] if k + 1 < len(pages) else narration_end + 3
        out.append({"lines": lines, "t0": spans[lines[0]][0], "t1": t1,
                    "starts": [spans[i][0] for i in lines], "rows": page_rows([captions[i] for i in lines])})
    return out


def draw_box_visualizer(frame: Image.Image, levels: np.ndarray, accent, box=BOX_VIS) -> None:
    """Mirrored bars (up and down from a centre line) inside `box`, sampling BOX_BARS of the analysed bands."""
    x0, y0, w, h = box
    bars = BOX_BARS if w >= 600 else max(20, w // 12)  # keep bars a comfortable width in a narrow box
    layer = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    idx = np.linspace(2, len(levels) - 12, bars).astype(int)  # skip the emptiest top bands
    step = w / bars
    bw = step * 0.52
    mid = 20 + h / 2
    top_col = tuple(min(255, c + 70) for c in accent)
    for i, v in enumerate(levels[idx]):
        half = 3 + v * (h / 2 - 3)
        x = 20 + i * step + (step - bw) / 2
        col = tuple(int(accent[k] + (top_col[k] - accent[k]) * min(1.0, v * 1.3)) for k in range(3))
        d.rounded_rectangle((x, mid - half, x + bw, mid + half), bw / 2, fill=col + (240,))
    out = Image.alpha_composite(layer.filter(ImageFilter.GaussianBlur(8)), layer)
    frame.alpha_composite(out, (x0 - 20, y0 - 20))


def column(scene: dict, at, accent, ink) -> list[tuple[Image.Image, int, int, float]]:
    """(image, x, y, t_in) for the scene's kicker, title, subtitle, points or quote."""
    t0 = at(scene["line"])
    els, y = [], KICKER_Y
    if scene["type"] == "quote":
        mark = text_image("“", 150, "Bold", accent, line_gap=1.0)
        els.append((mark, COL_X - 8, y - 30, t0))
        y += 120
        bar_top = y
        for text, line in scene["phrases"]:
            ph = text_image(text, scene.get("size", 54) - 2, "Bold", TEXT, align="left", max_w=COL_W - 40, line_gap=1.42)
            els.append((ph, COL_X + 36, y, at(line)))
            y += ph.height + 6
        bar = Image.new("RGBA", (8, max(8, y - bar_top)), accent + (255,))
        els.append((bar, COL_X, bar_top, at(scene["phrases"][0][1]) if scene["phrases"] else t0))
        if who := scene.get("by"):
            nm = text_image(who["name"], 40, "Bold", accent, align="left", max_w=COL_W, line_gap=1.3)
            rl = text_image(who["role"], 30, "Medium", MUTED, align="left", max_w=COL_W, line_gap=1.3)
            els += [(nm, COL_X + 36, y + 26, at(who["line"])), (rl, COL_X + 36, y + 26 + nm.height, at(who["line"]) + 0.15)]
        return els
    kicker = text_image(scene["kicker"], 38, "Bold", accent, align="left", max_w=COL_W, line_gap=1.3)
    els.append((kicker, COL_X, y, t0))
    y += kicker.height + 4
    title = text_image(scene["headline"], 80, "Bold", TEXT, align="left", max_w=COL_W, line_gap=1.34)
    els.append((title, COL_X - 4, y, t0 + 0.15))
    y += title.height + 10
    if sub := scene.get("subtitle"):
        s = text_image(sub["text"], 44, "Medium", accent, align="left", max_w=COL_W, line_gap=1.35)
        els.append((s, COL_X, y, at(sub["line"])))
        y += s.height + 20
    rows = scene.get("points", [])
    gap = 22 if len(rows) <= 3 else 12
    for i, (text, line) in enumerate(rows, 1):
        pill = num_pill(i, accent, ink)
        txt = text_image(text, 44, "Medium", TEXT, align="left", max_w=COL_W - pill.width - 26, line_gap=1.35)
        row = Image.new("RGBA", (pill.width + 22 + txt.width, max(pill.height, txt.height)), (0, 0, 0, 0))
        row.alpha_composite(pill, (0, (row.height - pill.height) // 2))
        row.alpha_composite(txt, (pill.width + 22, (row.height - txt.height) // 2))
        els.append((row, COL_X, y, at(line) + 0.1 * (i - 1)))
        y += row.height + gap
    if y > CAPTION_CY - 70:
        print(f"  warning: scene at line {scene['line']} reaches y={y}, into the caption area")
    return els


SUB_FONT = "/System/Library/Fonts/STHeiti Medium.ttc"  # Heiti SC: macOS's CJK sans (Google Sans has no CJK)
SUB_COLOR = (226, 220, 208)


def caption_image(text: str, accent, sub: str | None = None, sub_font: str | None = None, large: bool = False,
                  align: str = "center", sub_size: int = 34) -> Image.Image:
    if large:  # "look": "2027"
        t = cards.caption(text, accent, CAP_W, CAPTION_2027, align)
    else:
        t = text_image(text, 46, "Bold", TEXT, max_w=CAP_W, highlight=accent, line_gap=1.4)
    if sub:  # second, smaller line under the caption (original-language lyric)
        size = sub_size
        face = None if sub_font == "Google Sans" else sub_font or SUB_FONT
        drawn_in = lambda px: font_file(face, px) if face else font(px, "Medium")  # noqa: E731
        while large and size > 28 and drawn_in(size).getlength(sub) > CAP_W - 8:
            size -= 1  # a slightly smaller translation rather than a second line of it
        u = text_image(sub, size, "Medium", SUB_COLOR, max_w=CAP_W, line_gap=1.3, face=face)
        both = Image.new("RGBA", (max(t.width, u.width), t.height + u.height - 6), (0, 0, 0, 0))
        both.alpha_composite(t, ((both.width - t.width) // 2 if align == "center" else 0, 0))
        both.alpha_composite(u, ((both.width - u.width) // 2 if align == "center" else 0, t.height - 6))
        t = both
    pad = 20
    out = Image.new("RGBA", (t.width + 2 * pad, t.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", t.size, (0, 0, 0, 0))
    sh.putalpha(t.getchannel("A").point(lambda v: v * 235 // 255))
    out.alpha_composite(sh, (pad, pad + 3))
    out = out.filter(ImageFilter.GaussianBlur(8))
    out.alpha_composite(t, (pad, pad))
    return out


def lockup(lk: dict, accent) -> Image.Image:
    name = text_image(lk["name"], 40, "Bold", TEXT, max_w=10_000, line_gap=1.25)
    tag = text_image(lk.get("tag", ""), 28, "Medium", accent, max_w=10_000, line_gap=1.25) if lk.get("tag") else None
    w = name.width + (tag.width + 34 if tag else 0)
    img = Image.new("RGBA", (w, max(name.height, tag.height if tag else 0)), (0, 0, 0, 0))
    img.alpha_composite(name, (0, (img.height - name.height) // 2))
    if tag:
        ImageDraw.Draw(img).line((name.width + 16, img.height * 0.3, name.width + 16, img.height * 0.7),
                                 fill=(255, 255, 255, 90), width=2)
        img.alpha_composite(tag, (name.width + 34, (img.height - tag.height) // 2))
    return img


# ---------------------------------------------------------------- audio visualizer

def analyse(audio: np.ndarray, sr: int, n_frames: int, bars: int = VIS_BARS) -> np.ndarray:
    """Per-frame spectrum levels 0..1 (log-spaced bands, per-band normalised, fast attack / slow release)."""
    win = 4096
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    edges = np.geomspace(60, 9000, bars + 1)
    idx = np.clip(np.searchsorted(freqs, edges), 1, len(freqs) - 1)
    pad = np.pad(audio.astype(np.float32), win)
    raw = np.zeros((n_frames, bars), np.float32)
    for n in range(n_frames):
        c = int(n / FPS * sr) + win
        spec = np.abs(np.fft.rfft(pad[c - win // 2:c + win // 2] * hann))
        cs = np.concatenate([[0], np.cumsum(spec)])
        hi = np.maximum(idx[1:], idx[:-1] + 1)
        raw[n] = (cs[hi] - cs[idx[:-1]]) / (hi - idx[:-1])
    db = 20 * np.log10(raw + 1e-6)
    lo, hi = np.percentile(db, 10, axis=0), np.percentile(db, 99.5, axis=0)
    level = np.clip((db - lo) / (hi - lo + 1e-6), 0, 1) ** 1.5
    out = np.zeros_like(level)
    for n in range(n_frames):
        prev = out[n - 1] if n else level[0]
        out[n] = prev + (level[n] - prev) * np.where(level[n] > prev, 0.6, 0.16)
    return out


def draw_visualizer(frame: Image.Image, levels: np.ndarray, accent) -> None:
    layer = Image.new("RGBA", (W, VIS_H + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    step = W / VIS_BARS
    bw = step * 0.5
    base = VIS_H + 20
    top_col = tuple(min(255, c + 70) for c in accent)
    for i, v in enumerate(levels):
        h = 4 + v * VIS_H
        x = i * step + (step - bw) / 2
        mix = min(1.0, v * 1.3)
        col = tuple(int(accent[k] + (top_col[k] - accent[k]) * mix) for k in range(3))
        d.rounded_rectangle((x, base - h, x + bw, base), bw / 2, fill=col + (235,))
    glow = layer.filter(ImageFilter.GaussianBlur(10))
    out = Image.alpha_composite(glow, layer)
    frame.alpha_composite(out, (0, VIS_BASE - base))


# ---------------------------------------------------------------- frames

_ST: dict = {}


def scene_frame(i: int, t: float) -> Image.Image:
    st = _ST
    sc = st["scenes"][i]
    frame = st["backs"][sc["image"]].copy()
    panel = sc["shot"](t)
    if sc["shot"].px:
        frame.paste(panel.convert("RGB"), (PANEL_X, 0), st["mask"])
    else:  # "panel": "full"
        if sc.get("blur"):
            small = panel.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(sc["blur"]))
            panel = small.resize((W, H), Image.BICUBIC)
        frame.paste(panel.convert("RGB"), (0, 0))
    frame.alpha_composite(sc.get("scrim") or st["scrim"])
    for img, x, y, t_in in sc["els"]:
        if t < t_in:
            continue
        p = ease((t - t_in) / ANIM)
        frame.alpha_composite(with_alpha(img, p), (x, y + int(18 * (1 - p))))
    return frame


def fading_in(scenes: list[dict], nxt: int, t: float) -> float:
    """How far scene `nxt` has faded in at t, before its start: 0 = not yet. A scene's "fade" (seconds) replaces the
    usual cross-fade; 0 is a cut, for another view of the same picture, where a cross-fade shows every face twice."""
    if nxt >= len(scenes):
        return 0.0
    fade = scenes[nxt].get("fade", XFADE)
    begin = scenes[nxt]["t0"] - fade
    return ease((t - begin) / fade) if fade > 0 and t > begin else 0.0


def chrome_alpha(scenes: list[dict], t: float) -> float:
    """How visible the brand mark, visualizer and captions are: they make way for a title card."""
    i = max((k for k, sc in enumerate(scenes) if sc["t0"] <= t + 1e-6), default=0)
    a = 0.0 if scenes[i].get("title_card") else 1.0
    if p := fading_in(scenes, i + 1, t):
        b = 0.0 if scenes[i + 1].get("title_card") else 1.0
        a += (b - a) * p
    return a


def render_frame(n: int) -> bytes:
    st = _ST
    t = n / FPS
    scenes = st["scenes"]
    i = max(k for k, sc in enumerate(scenes) if sc["t0"] <= t + 1e-6) if t >= scenes[0]["t0"] else 0
    frame = scene_frame(i, t)
    nxt = i + 1
    if a := fading_in(scenes, nxt, t):  # cross-fade into the next scene
        frame = Image.blend(frame, scene_frame(nxt, max(t, scenes[nxt]["t0"])), a)
    bottom = st["layout"] == "minimal" and st["brand"] == "bottom"
    lk_x = W // 2 - st["lockup"].width // 2 if bottom else COL_X
    chrome = chrome_alpha(scenes, t)
    if chrome > 0:
        frame.alpha_composite(with_alpha(st["lockup"], chrome), (lk_x, BOTTOM_LOCKUP_Y if bottom else 70))
    if st["layout"] == "paragraph":
        for pi, pg in enumerate(st["pages"]):
            if pg["t0"] - 0.01 <= t < pg["t1"]:
                read = max(k for k, s0 in enumerate(pg["starts"]) if s0 <= t + 1e-6) if t >= pg["starts"][0] else -1
                img = page_image(pi, read)
                since = t - pg["starts"][read] if read >= 0 else 1.0
                if read >= 0 and since < LINE_FADE:  # the line being started fades from gray to white
                    img = Image.blend(page_image(pi, read - 1), img, ease(since / LINE_FADE))
                a = min(ease((t - pg["t0"]) / PAGE_FADE) if pi else 1.0, ease((pg["t1"] - t) / PAGE_FADE))
                frame.alpha_composite(with_alpha(img, a), (COL_X - 24, PAGE_Y - 20))
                break
        if st["visualizer"]:
            draw_box_visualizer(frame, st["levels"][min(n, len(st["levels"]) - 1)], st["accent"])
    elif st["burn"]:  # one-line caption centred at the bottom ("points" and "minimal")
        for start, end, img, left in st["captions"]:
            if start <= t < end:
                a = ease((t - start) / 0.25)
                y = CAPTION_CY - img.height // 2 if CAPTION_TOP is None else CAPTION_TOP - 20  # 20: the shadow's room
                frame.alpha_composite(with_alpha(img, a), (SAFE[0] - 20 if left else W // 2 - img.width // 2, y))
                break
    if not st["visualizer"] or chrome <= 0:
        pass
    elif st["layout"] == "minimal":
        x, y, w, h = TOP_VIS
        if bottom:
            x, y = lk_x, BOTTOM_VIS_Y
        under = frame.copy() if chrome < 1 else None
        draw_box_visualizer(frame, st["levels"][min(n, len(st["levels"]) - 1)], st["accent"],
                            (x, y, w or st["lockup"].width, h))
        if under is not None:
            frame = Image.blend(under, frame, chrome)
    elif st["layout"] == "points":
        draw_visualizer(frame, st["levels"][min(n, len(st["levels"]) - 1)], st["accent"])
    for t0, t1, img in st["counters"]:
        if t0 <= t < t1:
            a = min(ease((t - t0) / 0.3), ease((t1 - t) / 0.3))
            frame.alpha_composite(with_alpha(img, a), (SAFE[0], SAFE[1]))
    if st["disclosure"] is not None:
        frame.alpha_composite(st["disclosure"], (SAFE[2] - st["disclosure"].width, SAFE[1]))
    # fade to black at the end ("end_fade": 0 for parts joined to the next with a cross-dissolve)
    fade = min(1.0, (st["total"] - t) / st["end_fade"]) if st["end_fade"] else 1.0
    if fade < 1:
        frame = Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 255)), frame, max(0.0, fade))
    return frame.convert("RGB").tobytes()


def card_scene(spec: dict, t0: float, hook: bool) -> dict:
    """What a scene's title card changes: its big text, a deeper shade and (after the hook) a blurred picture."""
    left, top, right, bottom = SAFE
    right = min(right, left + CARD_W)
    if spec.get("caption"):  # keep clear of the caption below
        bottom = CAPTION_TOP - 40
    rows = cards.title_card(spec, cards.AMBER, (left, top + 100, right, bottom), "low" if hook else "middle")
    # the hook is there from the very first frame, which is also the feed's preview picture
    els = [(img, x, y, t0 - ANIM if hook else t0 + 0.15 * k) for k, (img, x, y) in enumerate(rows)]
    if hook:
        return {"title_card": True, "els": els, "scrim": cards.shade(W, H, int(H * 0.34), int(H * 0.65), 235, (10, 8, 6), sky=90)}
    return {"title_card": True, "els": els, "blur": 2, "scrim": cards.shade(W, H, -int(H * 0.36), int(H * 0.47), 200, (10, 8, 6))}


def counter_spans(scenes: list[dict], starts: list[float]) -> list[tuple[float, float, Image.Image]]:
    """(from, to, image) of each counter; scenes in a row with the same one share it, so it doesn't blink."""
    out: list = []
    for k, s in enumerate(scenes):
        text = s.get("counter")
        if text and out and out[-1][3] == text and out[-1][1] == starts[k]:
            out[-1] = (*out[-1][:1], starts[k + 1], *out[-1][2:])
        elif text:
            out.append((starts[k], starts[k + 1], cards.counter(text, cards.AMBER), text))
    return [o[:3] for o in out]


def srt_time(s: float) -> str:
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def prepare(sb: dict, root: Path, seconds: float | None = None) -> tuple[Path, int]:
    aspect = sb.get("aspect", "landscape")
    vertical = aspect == "vertical"
    if aspect in ("vertical", "feed") and sb.get("panel") != "full":
        raise SystemExit(f'"aspect": "{aspect}" needs "panel": "full"')
    # workers are forked after this, so they see it
    silent = "narration" not in sb
    if silent and sb.get("music"):
        raise SystemExit('"music" needs a "narration" to go under; without one the video has no sound')
    visualizer = sb.get("visualizer", True) and not silent
    if visualizer and not sb.get("lockup"):
        raise SystemExit('the visualizer is as wide as the brand mark: give a "lockup", or "visualizer": false')
    look = str(sb.get("look", "classic"))
    if look not in ("classic", "2027"):
        raise SystemExit(f'unknown "look": {look!r} (youtube has "classic" and "2027")')
    modern = look == "2027"
    if modern and (sb.get("layout"), sb.get("panel"), sb.get("brand")) != ("minimal", "full", "bottom"):
        raise SystemExit('"look": "2027" needs "layout": "minimal", "panel": "full" and "brand": "bottom"')
    globals().update({**CLASSIC, **{"vertical": VERTICAL, "feed": FEED}.get(aspect, LANDSCAPE),
                      **(LOOK_2027[aspect] if modern else {})})
    spans, narration_end = line_timings(sb, root)
    at = lambda line: spans[line - 1][0]  # noqa: E731
    accent = hex_rgb(sb.get("accent", "#D4A72C"))
    lum = (0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]) / 255
    ink = (20, 18, 12) if lum > 0.6 else (255, 255, 255)
    _ENLARGED.clear()  # those of an earlier call (one per --still) are not used again
    images = {k: Image.open(root / f) for k, f in sb["images"].items()}
    total = narration_end + sb.get("tail", 4)
    if seconds:
        total = min(total, seconds)
    starts = [at(s["line"]) for s in sb["scenes"]] + [total]
    layout = sb.get("layout", "points")
    scenes = []
    for k, s in enumerate(sb["scenes"]):
        if s["type"] not in ("headline", "quote"):
            raise SystemExit(f"youtube style supports headline and quote scenes, not {s['type']!r}")
        key = s["shot"]["image"]
        els = column(s, at, accent, ink) if layout == "points" else []
        scenes.append({"t0": starts[k] if k else 0.0, "image": key, "els": els, "fade": float(s.get("fade", XFADE)),
                       "shot": Shot(s["shot"], images[key], starts[k], starts[k + 1],
                                    0 if sb.get("panel") == "full" else PANEL_X)})
        if modern and s.get("card"):
            scenes[-1].update(card_scene(s["card"], scenes[-1]["t0"], hook=k == 0))
    if sb.get("panel") == "full":  # no dark side: a taller, deeper fade carries the brand mark and the caption
        top, span = (1000, 520) if vertical else (700, 420) if aspect == "feed" else (560, 420)
        ramp = np.clip((np.arange(H, dtype=np.float32) - top) / span, 0, 1) ** 1.2 * 235 * min(1.0, float(sb.get("scrim", 1)))
    else:
        ramp = np.clip((np.arange(H, dtype=np.float32) - (900 if layout == "paragraph" else 820)) / 260, 0, 1) ** 1.4 \
            * (120 if layout == "paragraph" else 215)
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    scrim.putalpha(Image.fromarray(np.repeat(ramp[:, None], W, 1).astype(np.uint8), "L"))
    pages = []
    if layout == "paragraph":
        ends = [line.endswith(("។", "?", "!", "៕")) for line in read_lines(root / sb["tts_text"])]
        pages = build_pages(sb["captions"], spans, narration_end, {s["line"] for s in sb["scenes"]}, ends)
        captions = []
    else:
        subs = sb.get("captions_sub") or [None] * len(sb["captions"])
        if len(subs) != len(sb["captions"]):
            raise SystemExit(f"captions_sub has {len(subs)} lines, captions has {len(sb['captions'])}")
        # a caption stays up until the next line starts, but no longer than 1.5 s past its own span
        # (TTS lines are followed within a second; a song's instrumental break gets no caption).
        # An empty caption shows nothing: a line of its own for a stretch of music, so pictures can change there
        first = [s["line"] for s in sb["scenes"]] + [len(spans) + 1]
        # lines spoken over a title card -> whether the card keeps their caption (left-aligned, like the card)
        on_card = {ln: bool(s["card"].get("caption")) for k, s in enumerate(sb["scenes"]) if modern and s.get("card")
                   for ln in range(first[k], first[k + 1])}
        captions = [(s, min(spans[i + 1][0] if i + 1 < len(spans) else narration_end, e + 1.5),
                     caption_image(c, cards.AMBER if modern else accent, subs[i], sb.get("sub_font"), modern,
                                   "left" if i + 1 in on_card else "center", int(sb.get("sub_size", 34))), i + 1 in on_card)
                    for i, (c, (s, e)) in enumerate(zip(sb["captions"], spans)) if c and on_card.get(i + 1, True)]
    _ST.update(scenes=scenes, backs={k: smoky(v) for k, v in images.items()}, mask=panel_mask(), scrim=scrim,
               lockup=lockup(sb["lockup"], accent) if sb.get("lockup") else Image.new("RGBA", (1, 1)), captions=captions, burn=sb.get("burn_captions", True), layout=layout,
               brand=sb.get("brand", "top"), pages=pages, visualizer=visualizer,
               accent=accent, total=total, end_fade=sb.get("end_fade", 1.5),
               counters=counter_spans(sb["scenes"], starts) if modern else [],
               disclosure=cards.ai_label(sb["disclosure"]) if sb.get("disclosure") else None)
    return total, spans, narration_end


def write_srt(sb: dict, spans, narration_end: float, path: Path) -> None:
    rows = []
    subs = sb.get("captions_sub") or [None] * len(sb["captions"])
    for i, (c, sub, (s, e)) in enumerate(zip(sb["captions"], subs, spans), 1):
        if not c:
            continue
        end = min(spans[i][0] if i < len(spans) else narration_end, e + 0.6)
        rows.append(f"{len(rows) + 1}\n{srt_time(s)} --> {srt_time(end)}\n{cards.plain(c)}\n" + (f"{sub}\n" if sub else ""))
    path.write_text("\n".join(rows), encoding="utf-8")


def drawn(pool, draw, first: int, last: int, ahead: int = 160):
    """draw(first) … draw(last - 1) in order, from the pool's workers, never more than `ahead` frames before the one
    being used. Without a limit, frames (6 MB each) that ffmpeg has no time for yet pile up: a 30 min video needs
    more memory than the computer has, and the render is killed."""
    room, done = threading.Semaphore(ahead), threading.Event()

    def numbers():
        for n in range(first, last):
            while not room.acquire(timeout=0.5):
                if done.is_set():  # the render stopped: let the pool close
                    return
            yield n
    try:
        for frame in pool.imap(draw, numbers(), chunksize=8):
            yield frame
            room.release()
    finally:
        done.set()


def encoder(out: Path, audio: Path | None, start: float = 0.0) -> list[str]:
    """The ffmpeg command that takes the frames from its standard input; without `audio` the file has no audio track."""
    sound = ["-ss", f"{start:.3f}", "-i", str(audio)] if audio else []
    codec = ["-af", LOUDNORM, "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-shortest"] if audio else ["-an"]
    return ["ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *sound,
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-profile:v", "high",
            *codec, "-movflags", "+faststart", str(out)]


def render(storyboard_path: Path, out: Path | None = None, workers: int | None = None, seconds: float | None = None,
           narration: str | None = None, start: float = 0.0):
    """start/seconds: render only that window (seconds = END time on the full timeline), e.g. one highlight."""
    root = PROJECT_ROOT
    sb = load_storyboard(storyboard_path, narration)
    out = output_path(sb, root, out, partial=bool(seconds or start))
    total, spans, narration_end = prepare(sb, root, seconds)
    n_frames = int(total * FPS)
    audio = out.with_suffix(".audio.wav") if "narration" in sb else None
    if audio:
        mix_audio(root / sb["narration"] / "article.wav", [], total, audio, music=sb.get("music"))  # no sound effects
        mixed, sr = sf.read(str(audio), dtype="float32")
        _ST["levels"] = analyse(mixed if mixed.ndim == 1 else mixed.mean(1), sr, n_frames)
    if not start:
        write_srt(sb, spans, narration_end, out.with_suffix(".srt"))
    first = int(start * FPS)
    ff = subprocess.Popen(encoder(out, audio, first / FPS), stdin=subprocess.PIPE)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers or default_workers(1.2)) as pool:
        for i, frame in enumerate(drawn(pool, render_frame, first, n_frames), first):
            ff.stdin.write(frame)
            if i % (FPS * 30) == 0:
                print(f"  frame {i}/{n_frames} ({i / FPS:.0f}s)", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    if audio:
        audio.unlink()
    return out, total, 0


def render_still(storyboard_path: Path, t: float, out: Path, narration: str | None = None) -> None:
    sb = load_storyboard(storyboard_path, narration)
    prepare(sb, PROJECT_ROOT)
    n = int(t * FPS)
    _ST["levels"] = np.tile(np.linspace(0.2, 0.8, VIS_BARS) * (0.6 + 0.4 * np.sin(np.arange(VIS_BARS) / 3)) ** 2,
                            (n + 1, 1))
    Image.frombytes("RGB", (W, H), render_frame(n)).save(out)


# ---------------------------------------------------------------- thumbnail (1280x720)

def make_thumbnail(sb: dict, root: Path = PROJECT_ROOT, out: Path | None = None) -> Path:
    """Storyboard "thumbnail": {image, view: [x0, y0, height] (image px; width follows 16:9), lines: [[text, size,
    "accent"|"white"], ...], badge, place}. The image fills the frame, a dark fade on the left carries a big bold
    title, the brand mark sits top-left and an optional badge pill sits under the title. "place": "bottom" puts the
    title along the bottom over a dark fade from below instead (for images whose subject stands on the left).
    "aspect": "vertical" makes a 1080x1920 TikTok cover instead (view width follows 9:16, title along the bottom
    kept inside the 3:4 centre that TikTok's profile grid shows, brand mark below TikTok's top bar)."""
    th = sb["thumbnail"]
    vertical = th.get("aspect") == "vertical"
    TW, TH = (1080, 1920) if vertical else (1280, 720)
    accent = hex_rgb(sb.get("accent", "#D4A72C"))
    lum = (0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]) / 255
    ink = (20, 18, 12) if lum > 0.6 else (255, 255, 255)
    src = Image.open(root / sb["images"][th["image"]]).convert("RGB")
    x0, y0, vh = th["view"]
    vw = vh * (9 / 16 if vertical else 16 / 9)
    img = src.resize((TW, TH), Image.LANCZOS, box=(x0, y0, x0 + vw, y0 + vh))
    img = img.filter(ImageFilter.UnsharpMask(2, 70, 2)).convert("RGBA")
    x = np.arange(TW, dtype=np.float32) / TW
    y = np.arange(TH, dtype=np.float32)[:, None] / TH
    bottom = vertical or th.get("place") == "bottom"
    if vertical:  # dark from ~45% down for the title, light at the top for the brand mark
        alpha = np.maximum(np.clip((y - 0.45) / 0.33, 0, 1) ** 1.2 * 235 + 0 * x[None, :],
                           np.clip((0.22 - y) / 0.22, 0, 1) * 120 + 0 * x[None, :])
    elif bottom:  # dark from below (title band), plus a light top-left corner for the brand mark
        alpha = np.maximum(np.clip((y - 0.42) / 0.38, 0, 1) ** 1.2 * 235 + 0 * x[None, :],
                           np.clip((0.35 - x[None, :]) / 0.35, 0, 1) * np.clip((0.22 - y) / 0.22, 0, 1) * 150)
    else:
        fade = np.clip((0.66 - x) / 0.36, 0, 1) ** 1.3 * 235      # dark on the left, clear by ~66%
        alpha = np.maximum(fade[None, :], np.clip((y - 0.72) / 0.28, 0, 1) * 150)
    shade = Image.new("RGBA", (TW, TH), (8, 8, 10, 0))
    shade.putalpha(Image.fromarray(alpha.astype(np.uint8), "L"))
    img.alpha_composite(shade)
    mark = lockup(sb["lockup"], accent)
    mark = mark.resize((int(mark.width * 0.8), int(mark.height * 0.8)), Image.LANCZOS)
    mx, my = (70, 290) if vertical else (54, 40)
    img.alpha_composite(mark, (mx, my))
    titles = [(text_image(text, size, "Bold", accent if colour == "accent" else (255, 255, 255), align="left",
                          max_w=10_000, line_gap=1.18)) for text, size, colour in th["lines"]]
    tight = th.get("tight", 0.86)
    if bottom:
        bottom_y = TH - 330 if vertical else TH - 46  # vertical: above TikTok's grid crop and caption block
        ty = bottom_y - int(sum(t.height * tight for t in titles[:-1])) - titles[-1].height
    else:
        ty = th.get("top", 120)
    for t in titles:
        # heavy soft shadow + thin dark outline so the title reads on any image, at any size
        sh = Image.new("RGBA", (t.width + 60, t.height + 60), (0, 0, 0, 0))
        sil = Image.new("RGBA", t.size, (0, 0, 0, 0))
        sil.putalpha(t.getchannel("A"))
        for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)):
            sh.alpha_composite(sil, (30 + dx, 30 + dy))
        glow = sh.filter(ImageFilter.GaussianBlur(10))
        glow.alpha_composite(sh)
        glow.alpha_composite(t, (30, 30))
        img.alpha_composite(glow, (mx - 30, ty - 30))
        ty += int(t.height * tight)
    if badge := th.get("badge"):
        b = text_image(badge, 34, "Bold", ink, max_w=10_000, line_gap=1.25)
        pill = Image.new("RGBA", (b.width + 52, b.height + 22), (0, 0, 0, 0))
        ImageDraw.Draw(pill).rounded_rectangle((0, 0, pill.width - 1, pill.height - 1), radius=pill.height // 2,
                                               fill=accent + (255,))
        pill.alpha_composite(b, (26, 11))
        img.alpha_composite(pill, (mx, ty + 18))
    out = out or (root / sb["output"]).with_name("thumbnail.jpg")
    img.convert("RGB").save(out, quality=92)
    return out
