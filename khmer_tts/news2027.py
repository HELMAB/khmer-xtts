"""The 2027 look of the news style ("style": "news", "look": "2027"): the story first, one picture filling the screen,
something new to see every few seconds.

    0 s       hook: the strongest number or phrase, huge, over a photo and spoken as TTS line 1 (greeting on line 2)
    body      full-screen photo framings that change about every CUT seconds, a small topic tag, large captions with
              the quantities coloured; each new scene announces its title large before it shrinks to the tag
    numbers   a scene's `facts` become number cards that build up as they are spoken (no extra writing needed)
    end       sign-off card with the credits while the goodbye is spoken

Storyboard, on top of the classic news fields (tag, title, facts, outro, credits, disclosure, images_dir, theme):
    hook      {"lines": ["*៤០៥*", "ករណីបទល្មើស", ...], "shot": {...}}; see cards.title_card. scenes[0] then starts at line 2
    shots     framings to cycle through: [{"image": file, "from": [x, y, zoom], "to": [x, y, zoom]}, ...] in photo
              pixels, zoom 1 = the photo's full height; a scene may have its own. Left out: made from the photos (see `framings`)
    card_image  the photo blurred behind number cards and the sign-off (default: outro_image)
    progress  false hides the thin progress line
Not used in this look: subtitle, date, ticker, ticker_label, intro_image, numbered.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from . import news_video as classic
from .cards import AMBER, SOFT, WHITE, ai_label, caption, chip, fit_size, parse_fact, plain, shade, title_card
from .news_video import El, comp, draw_el, fade, shadowed
from .video import FPS, H, RAIL_X, SAFE_BOTTOM, SAFE_TOP, W, line_timings, text_image, hex_rgb
from .youtube_video import Shot

L, R = classic.L, RAIL_X
CUT = 3.5                      # a new framing at the first line that starts this long after the last one
FACT_GAP = 2                   # facts at most this many lines apart build up on one number card
MAX_ROWS = 5                   # rows under a card's big number
HEADLINE = 2.8                 # seconds a scene's title stays large
OUTRO, TAIL = 4.5, 0.6         # the sign-off card lasts at least OUTRO; the video ends TAIL after the last word
XFADE = 0.2
CAPTION_Y, CAPTION_SIZE = 1310, 58
PROGRESS_Y = SAFE_BOTTOM - 12
CARD_TOP, CARD_BOTTOM = 390, PROGRESS_Y - 30


# ---------------------------------------------------------------- plan: what is on screen when

@dataclass
class Seg:
    """One picture on screen. kind: hook | photo | card | outro"""
    kind: str
    t0: float
    t1: float
    scene: int = 0
    facts: list = field(default_factory=list)   # card: [(Fact, line), ...]
    view: dict | None = None                    # hook, photo: the framing


def fact_runs(scene: dict) -> list[list]:
    """The scene's facts that hold a quantity, as [(Fact, line), ...] groups that share a card. Facts on the same
    line always stay together, since a card starts on the line of its first fact."""
    by_line: dict[int, list] = {}
    for text, line in sorted(scene.get("facts", []), key=lambda f: f[1]):
        if fact := parse_fact(text):  # words only: the caption already says it
            by_line.setdefault(line, []).append((fact, line))
    runs: list[list] = []
    for line, group in by_line.items():
        if runs and line - runs[-1][-1][1] <= FACT_GAP and len(runs[-1]) + len(group) <= MAX_ROWS + 1:
            runs[-1] += group
        else:
            runs.append(group)
    return runs


def framings(images: list[tuple[str, int, int]]) -> list[dict]:
    """Default camera framings for (file, width, height) photos: a wide photo is seen as its middle, left and right
    parts, a tall one whole and then closer. Photos alternate, so the picture changes at every cut."""
    per_photo = []
    for name, w, h in images:
        cy = h / 2
        if w / h > 0.8:
            x = [(w / 2, 1.0, 1.12), (w * 0.22, 1.15, 1.0), (w * 0.78, 1.0, 1.15), (w / 2, 1.4, 1.25)]
        else:
            x = [(w / 2, 1.0, 1.12), (w / 2, 1.4, 1.25)]
        per_photo.append([{"image": name, "from": [cx, cy, a], "to": [cx, cy, b]} for cx, a, b in x])
    longest = max(map(len, per_photo))
    return [views[k % len(views)] for k in range(longest) for views in per_photo]


def plan(sb: dict, spans: list, narration_end: float, views: list[dict]) -> list[Seg]:
    """The whole video as consecutive segments. Every cut falls on the start of a spoken line."""
    start = [s for s, _ in spans] + [narration_end]
    at = lambda line: start[line - 1]  # noqa: E731
    outro_line = sb.get("outro", {}).get("line") or len(spans) + 1
    segs: list[Seg] = []
    used: Counter = Counter()  # framings shown so far: by each scene that has its own, and by the others together

    def next_view(sc: dict, key: int | None = None) -> dict:
        own = sc.get("shots")
        choice, key = (own, key) if own else (views, None)
        used[key] += 1
        return choice[(used[key] - 1) % len(choice)]

    if hook := sb.get("hook"):
        segs.append(Seg("hook", 0.0, 0.0, view=hook.get("shot") or next_view({})))
    elif sb["scenes"][0]["line"] != 1:
        raise SystemExit("the first scene must start at line 1 (or add a hook, which is line 1)")
    for i, sc in enumerate(sb["scenes"]):
        end = sb["scenes"][i + 1]["line"] if i + 1 < len(sb["scenes"]) else outro_line
        runs = {run[0][1]: run for run in fact_runs(sc)}
        line, photo = sc["line"], None
        while line < end:
            if run := runs.get(line):
                segs.append(Seg("card", at(line), 0.0, i, facts=run))
                line, photo = run[-1][1] + 1, None
                continue
            if photo is None or at(line) - photo.t0 >= CUT:
                photo = Seg("photo", at(line), 0.0, i, view=next_view(sc, i))
                segs.append(photo)
            line += 1
    t_outro = at(outro_line)
    segs.append(Seg("outro", t_outro, max(t_outro + OUTRO, narration_end + TAIL)))
    for a, b in zip(segs, segs[1:]):
        a.t1 = b.t0
    return segs


# ---------------------------------------------------------------- number card

def number_and_unit(fact, size: int, unit_size: int, color) -> Image.Image:
    num = text_image(fact.number, size, "Bold", color, max_w=10_000, line_gap=1.3)
    if not (fact.unit and fact.label):  # without a label the unit takes its place in the row
        return num
    unit = text_image(fact.unit, unit_size, "Medium", SOFT, max_w=10_000, line_gap=1.35)
    img = Image.new("RGBA", (num.width + 8 + unit.width, max(num.height, unit.height)), (0, 0, 0, 0))
    img.alpha_composite(num, (0, (img.height - num.height) // 2))
    img.alpha_composite(unit, (num.width + 8, (img.height - unit.height) // 2))
    return img


def number_card(seg: Seg, title: str, at_fact: list[float], bottom: int, color) -> list[El]:
    """The first fact as a huge number, the others as rows below it, each appearing at its time."""
    (first, _), rest = seg.facts[0], seg.facts[1:]
    els, y = [], CARD_TOP
    if first.number not in title:  # else the heading would only repeat the number below it
        head = text_image(title, fit_size([title], R - L, 56), "Bold", WHITE, max_w=10_000, align="left", line_gap=1.4)
        els.append(El(shadowed(head), L - 14, y - 14, seg.t0, "fade", seg.t1))
    y += 95 + {0: 170, 1: 90}.get(len(rest), 0)  # a short card sits nearer the middle
    size = 300 if len(rest) <= 2 else 260 if len(rest) == 3 else 215
    unit = text_image(first.unit, 78, "Bold", WHITE, max_w=10_000, align="left", line_gap=1.4) if first.unit else None
    beside = unit is not None and unit.width <= (R - L) * 0.45
    size = fit_size([first.number], R - L - (unit.width + 30 if beside else 0), size)
    big = text_image(first.number, size, "Bold", color, max_w=10_000, align="left", line_gap=1.15)
    els.append(El(shadowed(big, 14, 230), L - 6 - 28, y - 28, seg.t0, "pop", seg.t1))
    baseline = y + int(size * 0.45) / 2 + size  # as text_image sets it
    below = [first.label] if first.label else []
    if beside:
        uy = round(baseline - 78 - int(78 * 0.45) / 2)
        els.append(El(shadowed(unit), L + big.width + 16 - 14, uy - 14, seg.t0 + 0.1, "fade", seg.t1))
    elif unit is not None:
        below.insert(0, first.unit)
    y = round(baseline + size * 0.12)
    if below:
        text = " ".join(below)
        lab = text_image(text, fit_size([text], R - L, 78), "Bold", WHITE, max_w=10_000, align="left", line_gap=1.4)
        els.append(El(shadowed(lab), L - 14, y - 14, seg.t0 + 0.1, "fade", seg.t1))
        y += lab.height
    if not rest:
        return els
    y += 14
    row_h = min(130, (bottom - y) // len(rest))
    num_size = min(66, int(row_h * 0.62))
    small = int(num_size * 0.76)
    counts = [number_and_unit(f, num_size, small, color) for f, _ in rest]
    col = max(130, max(c.width for c in counts) + 36)
    for (fact, _), count, t in zip(rest, counts, at_fact[1:]):
        row = Image.new("RGBA", (R - L, row_h), (0, 0, 0, 0))
        ImageDraw.Draw(row).line((0, 0, row.width, 0), fill=(255, 255, 255, 90), width=2)
        row.alpha_composite(count, (0, (row_h - count.height) // 2))
        if label := fact.label or fact.unit:
            lab = text_image(label, fit_size([label], R - L - col, small), "Medium", WHITE, max_w=10_000,
                             align="left", line_gap=1.35)
            row.alpha_composite(lab, (col, (row_h - lab.height) // 2))
        els.append(El(row, L, y, t, "left", seg.t1))
        y += row_h
    return els


# ---------------------------------------------------------------- timeline

_ST: dict = {}


def fact_times(seg: Seg, spans: list) -> list[float]:
    """When each fact of a card appears: at its line, spread over the line if several share it."""
    lines = [line for _, line in seg.facts]
    out = []
    for i, line in enumerate(lines):
        s, e = spans[line - 1]
        out.append(s + (e - s) * lines[:i].count(line) / lines.count(line))
    return out


def prepare(sb: dict, root: Path):
    """Build everything the frames need; returns (sound effects, seconds)."""
    classic.apply_theme(sb)
    theme = classic.resolve_theme(sb)
    tint = tuple(c // 2 for c in theme["base"])  # the brand's shade, dark enough to leave the photo its colours
    number = hex_rgb(sb["theme"]["number"]) if "number" in sb.get("theme", {}) else AMBER
    spans, narration_end = line_timings(sb, root)
    folder = root / sb.get("images_dir", ".")
    scene_files = [f for sc in sb["scenes"] for f, _ in sc.get("images", [])]
    outro_image = sb.get("card_image") or sb.get("outro_image") or sb.get("intro_image") or scene_files[0]
    files = {v["image"] for v in sb.get("shots", []) + [v for sc in sb["scenes"] for v in sc.get("shots", [])]}
    files |= {outro_image, *scene_files} | ({sb["hook"]["shot"]["image"]} if sb.get("hook", {}).get("shot") else set())
    photos = {f: Image.open(folder / f).convert("RGB") for f in sorted(files)}
    views = sb.get("shots") or framings([(f, *photos[f].size) for f in dict.fromkeys(scene_files or [outro_image])])
    segs = plan(sb, spans, narration_end, views)
    total = segs[-1].t1

    for seg in segs:
        if seg.view:
            seg.shot = Shot(seg.view, photos[seg.view["image"]], seg.t0, seg.t1, 0, size=(W, H), sharpen=True)

    # each caption: on the photo, or at the foot of a number card for the lines whose number is not on it
    on_card = {line for seg in segs for _, line in seg.facts}
    captions = []
    for i, (text, (s, _)) in enumerate(zip(sb["captions"], spans), 1):
        if i in on_card or (i == 1 and sb.get("hook")):
            continue
        end = spans[i][0] if i < len(spans) else total
        captions.append((s, end, shadowed(caption(text, number, R - L, CAPTION_SIZE), 9, 230)))

    els: list[El] = []
    sfx: list = []
    for k, seg in enumerate(segs):
        title = sb["scenes"][seg.scene]["title"]
        new_scene = seg.kind in ("photo", "card") and (k == 0 or segs[k - 1].kind == "hook" or segs[k - 1].scene != seg.scene)
        if seg.kind == "hook":  # there from the very first frame, which is also the feed's preview picture
            for img, x, y in title_card(sb["hook"], number, (L, TOP_LOW, R, SAFE_BOTTOM - 30), "low"):
                els.append(El(img, x, y, -1.0, "fade", seg.t1))  # gone when the first caption comes
        elif seg.kind == "photo":
            t_tag = seg.t0
            if new_scene and seg.scene:  # the title large first, above the captions, then as the tag
                big = shadowed(caption(title, number, R - L, 78), 10, 235)
                t_tag = min(seg.t0 + HEADLINE, seg.t1)
                els.append(El(big, L - 20, CAPTION_Y - big.height + 20, seg.t0, "up", t_tag))
            continues = not new_scene and segs[k - 1].kind == "photo"
            tag = chip(plain(title), 32, WHITE, theme["base"] + (205,))
            if seg.t1 - t_tag > 0.5:
                # the same tag stays put over a cut inside the scene
                els.append(El(tag, L, TAG_Y, t_tag - (1.0 if continues else 0), "fade",
                              seg.t1 + (classic.FADE if k + 1 < len(segs) and segs[k + 1].kind == "photo"
                                        and segs[k + 1].scene == seg.scene else 0)))
        elif seg.kind == "card":
            times = fact_times(seg, spans)
            free = not any(s < seg.t1 - 0.05 and e > seg.t0 + 0.05 for s, e, _ in captions)
            els += number_card(seg, plain(title), times, CARD_BOTTOM if free else CAPTION_Y - 10, number)
            sfx += [(seg.t0, "swish")] + [(t, "pop") for t in times[1:]]
        else:
            o = sb.get("outro", {})
            card = {"lines": [o.get("text", "តាមដានសម្រាប់ព័ត៌មានបន្ថែម")], "sub": o.get("subtitle", "Follow for more news")}
            y = 0
            for j, (img, x, y) in enumerate(title_card(card, number, (L, 480, R, 860))):
                els.append(El(img, x, y, seg.t0 + 0.12 * j, "up", total + 1))
            y = 900
            for j, line in enumerate(sb.get("credits", [])):
                c = shadowed(text_image(line, 32, "Medium", SOFT, max_w=R - L, align="left", line_gap=1.35))
                els.append(El(c, L - 14, y, seg.t0 + 0.5 + 0.1 * j, "fade", total + 1))
                y += c.height - 20
            sfx += [(seg.t0, "whoosh"), (seg.t0 + 0.5, "ding")]
        if new_scene and seg.kind == "photo":
            sfx.append((seg.t0, "whoosh"))

    back = photos[outro_image]
    s = max(W / back.width, H / back.height)
    back = back.resize((round(back.width * s / 4), round(back.height * s / 4)), Image.LANCZOS)
    x0, y0 = (back.width - W // 4) // 2, (back.height - H // 4) // 2
    back = back.crop((x0, y0, x0 + W // 4, y0 + H // 4)).filter(ImageFilter.GaussianBlur(3)).resize((W, H), Image.BICUBIC)
    back = back.convert("RGBA")
    back.alpha_composite(shade(W, H, -900, 700, 205, tint))
    _ST.update(segs=segs, els=els, captions=captions, total=total, card_back=back, highlight=theme["highlight"],
               shades={"photo": shade(W, H, 1000, 1420, 225, tint, sky=120),
                       "hook": shade(W, H, 760, 1350, 238, tint, sky=120)},
               bug=classic.logo_bug(sb["scenes"][0].get("tag") or sb.get("channel", "ព័ត៌មាន")),
               disclosure=ai_label(sb["disclosure"]) if sb.get("disclosure") else None,
               progress=sb.get("progress", True))
    return sfx, total


TOP_LOW = 420                                 # a hook's text never rises above this
TAG_Y = SAFE_TOP + 78                         # under the channel bug


# ---------------------------------------------------------------- frames

def background(seg: Seg, t: float) -> Image.Image:
    if seg.view is None:
        return _ST["card_back"].copy()
    frame = seg.shot(t)
    frame.alpha_composite(_ST["shades"][seg.kind])
    return frame


def render_frame(n: int) -> bytes:
    st, t = _ST, n / FPS
    segs = st["segs"]
    i = max(k for k, s in enumerate(segs) if s.t0 <= t + 1e-6)
    frame = background(segs[i], t)
    if i and t - segs[i].t0 < XFADE:
        frame = Image.blend(background(segs[i - 1], t), frame, (t - segs[i].t0) / XFADE)
    comp(frame, st["bug"], L, SAFE_TOP)
    if st["disclosure"] is not None:
        comp(frame, st["disclosure"], R - st["disclosure"].width, SAFE_TOP)
    for el in st["els"]:
        draw_el(frame, el, t)
    for start, end, img in st["captions"]:
        if start <= t < end:
            comp(frame, fade(img, min(1.0, (t - start) / 0.12)), L - 18, CAPTION_Y - 18)
            break
    if st["progress"]:
        bar = Image.new("RGBA", (R - L, 6), (0, 0, 0, 0))
        d = ImageDraw.Draw(bar)
        d.rounded_rectangle((0, 0, bar.width - 1, 5), 3, fill=(255, 255, 255, 80))
        d.rounded_rectangle((0, 0, max(6, int(bar.width * t / st["total"])), 5), 3, fill=st["highlight"] + (255,))
        frame.alpha_composite(bar, (L, PROGRESS_Y))
    return frame.convert("RGB").tobytes()
