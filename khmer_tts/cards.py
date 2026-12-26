"""Pieces of the 2027 look ("look": "2027"), shared by the news and youtube styles.

    *marked* words    a caption or title may put its key words between asterisks: they are drawn in the accent colour.
                      Without marks, numbers are coloured, together with the word they count (see `emphasis`)
    title card        a hook, a lesson or a sign-off as big text (see `title_card`)
    number facts      "ជនសង្ស័យ ៥នាក់ ទៅតុលាការ" taken apart into number, unit and label (see `parse_fact`)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .news_video import shadowed
from .video import font, text_image, wrap

WHITE, SOFT, INK, AMBER = (255, 255, 255), (214, 220, 232), (14, 17, 26), (255, 210, 70)

MARK = re.compile(r"\*([^*]+)\*")
NUMBER = re.compile(r"[0-9០-៩](?:[0-9០-៩.,]*[0-9០-៩])?")
DATE_WORDS = ("ឆ្នាំ", "ទី", "ថ្ងៃ", "ម៉ោង")  # a number right after one of these is a date or a rank, not a quantity


# ---------------------------------------------------------------- which words stand out

def quantities(text: str) -> list[re.Match]:
    """The numbers in `text` that count something (years, dates, ranks and list markers like "២. " left out)."""
    return [m for m in NUMBER.finditer(text) if not text[:m.start()].rstrip().endswith(DATE_WORDS)
            and not (m.start() == 0 and text.startswith((". ", ") "), m.end()))]


def plain(text: str) -> str:
    """`text` without its *marks*."""
    return MARK.sub(r"\1", text)


def emphasis(text: str) -> tuple[str, list[bool]]:
    """(text without marks, for each character whether it stands out). Marks win; without any, every quantity
    stands out up to the next space, which takes its unit along: ចំនួន [១២៣២លើក]."""
    out = plain(text)
    on = [False] * len(out)
    if MARK.search(text):
        shift = 0  # the asterisks removed so far
        for m in MARK.finditer(text):
            start = m.start() - shift
            on[start:start + len(m.group(1))] = [True] * len(m.group(1))
            shift += 2
    else:
        for m in quantities(out):
            end = out.find(" ", m.end())
            end = len(out) if end < 0 else end
            on[m.start():end] = [True] * (end - m.start())
    return out, on


# ---------------------------------------------------------------- text

def rich_image(text: str, size: int, accent, color=WHITE, weight: str = "Bold", max_w: int = 780, align: str = "left",
               line_gap: float = 1.45) -> Image.Image:
    """Like `text_image`, with the standing-out words in `accent` and the lines wrapped to similar lengths."""
    text, on = emphasis(text)
    f = font(size, weight)
    rows = balanced(text, f, max_w)
    placed, cur = [], 0  # per row: (token, its place in the text, whether a space comes before it)
    for row in rows:
        out = []
        for tok in row:
            start = max(cur, text.find(tok.replace("\u00a0", " "), cur))
            out.append((tok, start, bool(out) and start > cur))  # `wrap` also cuts inside a phrase: no space there
            cur = start + len(tok)
        placed.append(out)
    space = f.getlength(" ")
    widths = [sum(f.getlength(tok) + space * gap for tok, _, gap in row) for row in placed]
    img_w, line_h = int(max(widths)) + 8, int(size * line_gap)
    img = Image.new("RGBA", (img_w, line_h * len(rows) + int(size * 0.45)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (row, w) in enumerate(zip(placed, widths)):
        x, y = {"center": (img_w - w) / 2, "left": 4}[align], i * line_h + int(size * 0.45) / 2 + size
        for tok, at, gap in row:
            x += space * gap
            start = 0
            while start < len(tok):  # draw the token in runs of one colour
                end = start + 1
                while end < len(tok) and on[at + end] == on[at + start]:
                    end += 1
                d.text((x, y), tok[start:end], font=f, fill=accent if on[at + start] else color, anchor="ls")
                x += f.getlength(tok[start:end])
                start = end
    return img


def balanced(text: str, f, max_w: int) -> list[list[str]]:
    """Wrapped to `max_w`, then narrowed for as long as it takes no extra line, so no short word is left alone."""
    rows = wrap(text, f, max_w)
    for w in range(max_w - 30, max_w // 2, -30):
        if len(rows) == 1 or len(tighter := wrap(text, f, w)) > len(rows):
            break
        rows = tighter
    return rows


def fit_size(texts: list[str], max_w: int, cap: int, weight: str = "Bold") -> int:
    """The largest size up to `cap` at which each text fits on one line."""
    widest = max(font(100, weight).getlength(plain(t)) for t in texts)
    return min(cap, int(100 * (max_w - 8) / widest))


def caption(text: str, accent, max_w: int, size: int, align: str = "left") -> Image.Image:
    """A caption of at most two lines: a long one is set smaller instead of taking a third."""
    while size > 42 and len(wrap(plain(text), font(size, "Bold"), max_w)) > 2:
        size -= 4
    return rich_image(text, size, accent, max_w=max_w, align=align)


def chip(text: str, size: int, fg, bg, radius: int = 0, pad_x: int = 22, pad_y: int = 8) -> Image.Image:
    t = text_image(text, size, "Bold", fg, max_w=10_000, line_gap=1.3)
    img = Image.new("RGBA", (t.width + 2 * pad_x, t.height + 2 * pad_y), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=bg)
    img.alpha_composite(t, (pad_x, pad_y))
    return img


def ai_label(text: str) -> Image.Image:
    """The small AI disclosure (storyboard "disclosure")."""
    return chip(text, 26, WHITE, (20, 24, 36, 185), radius=20, pad_x=18, pad_y=5)


def counter(text: str, accent) -> Image.Image:
    """Which point, or who is speaking: "១ / ២", "ដំរី ១ / ៣"."""
    return chip(text, 34, INK, accent + (255,), radius=26)


def shade(w: int, h: int, top: int, full: int, amount: int, color=(6, 9, 18), sky: int = 0) -> Image.Image:
    """Darkens the frame from y=`top` (nothing) to y=`full` (alpha `amount`), so text reads on any picture;
    `sky`: alpha at the very top edge, for the labels there."""
    y = np.arange(h, dtype=np.float32)
    a = np.clip((y - top) / max(1, full - top), 0, 1) ** 1.1 * amount
    a = np.maximum(a, np.clip((420 - y) / 420, 0, 1) * sky)
    img = Image.new("RGBA", (w, h), color + (0,))
    img.putalpha(Image.fromarray(np.repeat(a[:, None], w, 1).astype(np.uint8), "L"))
    return img


# ---------------------------------------------------------------- title card

def title_card(spec: dict, accent, box: tuple[int, int, int, int], place: str = "middle") -> list[tuple[Image.Image, int, int]]:
    """(image, x, y) of each row, top to bottom, inside `box` (left, top, right, bottom).

    spec: "lines"  the big text, one string per line; *words* take the accent. A line may be [text, size]; the others
                   share the largest size at which they all fit, and a line that is only a number is set huge
          "label"  small accent line above;  "sub"  a translation below;  "chip"  a filled button-like line at the end
    place: "low" (hook: under the picture's subject) or "middle"."""
    left, top, right, bottom = box
    width = right - left
    texts = [ln if isinstance(ln, str) else ln[0] for ln in spec["lines"]]
    words = [t for t, ln in zip(texts, spec["lines"]) if isinstance(ln, str) and not NUMBER.fullmatch(plain(t))]
    common = fit_size(words, width, 124) if words else 0
    rows = []  # (image, shadow radius, distance to the next row, x offset)
    if label := spec.get("label"):
        t = text_image(label, 44, "Bold", accent, max_w=width, align="left", line_gap=1.4)
        rows.append((t, 8, t.height + 2, 0))
    for text, ln in zip(texts, spec["lines"]):
        if number := NUMBER.fullmatch(plain(text)):
            size = ln[1] if not isinstance(ln, str) else fit_size([number.group()], width, 300)
            t = text_image(number.group(), size, "Bold", accent, max_w=10_000, align="left", line_gap=1.15)
            rows.append((t, 14, int(t.height * 0.92), -6))
        else:
            size = common if isinstance(ln, str) else ln[1]
            t = rich_image(text, size, accent, max_w=width) if MARK.search(text) else \
                text_image(text, size, "Bold", WHITE, max_w=width, align="left", line_gap=1.45)
            rows.append((t, 9, int(t.height * 0.85), 0))
    if sub := spec.get("sub"):
        t = text_image(sub, 42, "Medium", (232, 230, 218), max_w=width, align="left", line_gap=1.3)
        rows[-1] = rows[-1][:2] + (rows[-1][2] + 24,) + rows[-1][3:]
        rows.append((t, 9, t.height, 0))
    if spec.get("chip"):
        t = chip(spec["chip"], 40, INK, accent + (255,), radius=34, pad_x=34, pad_y=12)
        rows[-1] = rows[-1][:2] + (rows[-1][2] + 50,) + rows[-1][3:]
        rows.append((t, 0, t.height, 0))
    height = sum(step for _, _, step, _ in rows[:-1]) + rows[-1][0].height
    y = bottom - height if place == "low" else top + (bottom - top - height) // 2
    if height > bottom - top:
        print(f"  warning: the title card {texts[0]!r} is {height} px tall, {bottom - top} available")
    out = []
    for img, r, step, dx in rows:
        out.append((shadowed(img, r, 230) if r else img, left + dx - 2 * r, y - 2 * r))
        y += step
    return out


# ---------------------------------------------------------------- number facts

@dataclass(frozen=True)
class Fact:
    number: str
    unit: str    # what is counted, as written after the number: លើក, ករណី, នាក់
    label: str   # the rest of the phrase


def parse_fact(text: str) -> Fact | None:
    """រណារយន្ត ១១៥ -> (១១៥, "", រណារយន្ត);  ជនសង្ស័យ ៥នាក់ ទៅតុលាការ -> (៥, នាក់, ជនសង្ស័យ ទៅតុលាការ).
    None if it has no quantity."""
    text = plain(text)
    if not (found := quantities(text)):
        return None
    m = found[0]
    before, after = text[:m.start()].strip(), text[m.end():]
    unit, _, rest = after.partition(" ")
    if not unit:  # "៤០៥ ករណី": the unit stands apart
        unit, rest = rest.strip(), ""
    return Fact(m.group(), unit, " ".join(p for p in (before, rest.strip()) if p))
