"""Time a transcript of an ORIGINAL recording (no TTS) line by line, so the video renderer can caption it.

    python scripts/align_original.py TRANSCRIPT.txt AUDIO.wav CUTS.txt OUT_DIR [--max 55]

TRANSCRIPT.txt  the full transcript; its lines are re-split into caption phrases of at most --max characters
                (at spaces first, then between Khmer words via khmer-nltk). Written to OUT_DIR/../<stem>_lines.txt
CUTS.txt        part boundaries in seconds ("0 626.3 ... 3374.59") matching the transcript's parts, which are
                separated in TRANSCRIPT.txt by a line "=== part N ===". Each part is aligned on its own.
OUT_DIR         gets article.wav (AUDIO as mono) and timings.json {"spans": [[start, end], ...], "end": s},
                which `khmer_tts.video.line_timings` uses instead of TTS part durations.

Alignment: torchaudio MMS_FA on uroman-romanized text (as khmer_tts/song.py), emissions computed in 20 s windows
with 2 s of context either side so a 10 min part fits in memory.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
import uroman
from torchaudio.pipelines import MMS_FA as bundle

ENDS = ("។", "?", "!", "៕")


def split_line(line: str, limit: int) -> list[str]:
    """Split one transcript line into phrases of at most `limit` characters, keeping the end mark on the last."""
    if len(line) <= limit:
        return [line]
    # 1) at spaces (the transcriber puts them at pauses), greedily packing
    words = line.split(" ")
    if len(words) > 1 and max(map(len, words)) <= limit:
        return _pack(words, limit, " ")
    # 2) between Khmer words
    from khmernltk import word_tokenize
    out = []
    for w in words:
        out += [w] if len(w) <= limit else _pack(word_tokenize(w), limit, "", balance=True)
    return _pack(out, limit, " ") if len(words) > 1 else out


def _pack(tokens: list[str], limit: int, sep: str, balance: bool = False) -> list[str]:
    total = len(sep.join(tokens))
    n = -(-total // limit)                       # number of pieces needed
    target = total / n if balance else limit     # even pieces read better than one long + one stub
    pieces, cur = [], ""
    for t in tokens:
        cand = cur + sep + t if cur else t
        if cur and (len(cand) > limit or (balance and len(cur) >= target)):
            pieces.append(cur.strip())
            cur = t
        else:
            cur = cand
    if cur.strip():
        pieces.append(cur.strip())
    # never leave a stub of 1-8 characters on its own
    if len(pieces) > 1 and len(pieces[-1]) < 9:
        tail = pieces.pop()
        pieces[-1] = pieces[-1] + sep + tail
    return pieces


def emissions(wav: torch.Tensor, model, win=20.0, ctx=2.0) -> torch.Tensor:
    sr = bundle.sample_rate
    frames = []
    n = wav.shape[1]
    step, pad = int(win * sr), int(ctx * sr)
    with torch.inference_mode():
        for s in range(0, n, step):
            a, b = max(0, s - pad), min(n, s + step + pad)
            em, _ = model(wav[:, a:b])
            fps = em.shape[1] / (b - a)
            i0 = round((s - a) * fps)
            i1 = i0 + round((min(s + step, n) - s) * fps)
            frames.append(em[0, i0:i1])
    return torch.log_softmax(torch.cat(frames), dim=-1)


def align_part(audio: np.ndarray, sr: int, lines: list[str], model, rom, vocab, t0: float):
    wav = torchaudio.functional.resample(torch.from_numpy(audio)[None], sr, bundle.sample_rate)
    em = emissions(wav, model)
    sec = wav.shape[1] / em.shape[0] / bundle.sample_rate
    tokens, owner = [], []
    dic = bundle.get_dict()
    for li, line in enumerate(lines):
        r = "".join(c for c in rom.romanize_string(line).lower() if c in vocab)
        if not r:
            r = "a"  # a line with nothing to romanize still needs a slot
        for c in r:
            tokens.append(dic[c])
            owner.append(li)
    targets = torch.tensor([tokens], dtype=torch.int32)
    ali, scores = torchaudio.functional.forced_align(em[None], targets, blank=0)
    ali, scores = ali[0], scores[0].exp()
    # first and last frame of each token
    spans = torchaudio.functional.merge_tokens(ali, scores)
    starts, ends = [None] * len(lines), [None] * len(lines)
    for k, sp in enumerate(spans):
        li = owner[k]
        if starts[li] is None:
            starts[li] = t0 + sp.start * sec
        ends[li] = t0 + sp.end * sec
    conf = [[] for _ in lines]
    for k, sp in enumerate(spans):
        conf[owner[k]].append(sp.score)
    return list(zip(starts, ends)), [float(np.mean(c)) for c in conf]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript", type=Path)
    ap.add_argument("audio", type=Path)
    ap.add_argument("cuts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max", type=int, default=55)
    a = ap.parse_args()

    raw = a.transcript.read_text(encoding="utf-8")
    parts = [p for p in re.split(r"^=== part \d+ ===$", raw, flags=re.M) if p.strip()]
    cuts = [float(x) for x in a.cuts.read_text().split()]
    assert len(cuts) == len(parts) + 1, (len(cuts), len(parts))

    part_lines = []
    for p in parts:
        ls = []
        for line in p.splitlines():
            line = re.sub(r"\s+", " ", line.replace("​", "")).strip()
            if line:
                ls += split_line(line, a.max)
        part_lines.append(ls)

    x, sr = sf.read(a.audio, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    model, rom, vocab = bundle.get_model(), uroman.Uroman(), bundle.get_dict()

    all_lines, spans, confs = [], [], []
    for i, ls in enumerate(part_lines):
        t0, t1 = cuts[i], cuts[i + 1]
        s, c = align_part(x[int(t0 * sr):int(t1 * sr)].copy(), sr, ls, model, rom, vocab, t0)
        print(f"part {i + 1}: {len(ls)} lines, {t0:.1f}-{t1:.1f} s, mean conf {np.mean(c):.2f}", flush=True)
        all_lines += ls
        spans += s
        confs += c

    # a caption stays up until just before the next line starts, but not more than 1.2 s past its own end
    out = []
    for i, (s, e) in enumerate(spans):
        nxt = spans[i + 1][0] if i + 1 < len(spans) else e + 1.2
        out.append([round(s, 2), round(max(min(nxt - 0.05, e + 1.2), s + 0.6), 2)])

    a.out.mkdir(parents=True, exist_ok=True)
    lines_txt = a.transcript.with_name(a.transcript.stem + "_lines.txt")
    lines_txt.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    (a.out / "timings.json").write_text(json.dumps(
        {"spans": out, "end": round(len(x) / sr, 2), "confidence": [round(c, 3) for c in confs]},
        ensure_ascii=False), encoding="utf-8")
    sf.write(a.out / "article.wav", x, sr)  # mono: the video mixer expects a mono voice track
    low = [i + 1 for i, c in enumerate(confs) if c < 0.35]
    print(f"{len(all_lines)} lines -> {lines_txt}, {a.out}/timings.json; low-confidence lines: {low[:40]}"
          f"{' …' if len(low) > 40 else ''} ({len(low)})")


if __name__ == "__main__":
    main()
