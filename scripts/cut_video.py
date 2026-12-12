"""Remove a stretch from a rendered video and its .srt, joining the two sides with a short cross-fade.

    python scripts/cut_video.py IN.mp4 FROM TO OUT.mp4 [--fade 0.5]

FROM/TO are seconds (cut FROM..TO out). Audio and video fade over the same --fade seconds, so sync is kept:
a time t after the cut moves to t - (TO - FROM) - fade. IN.srt (if present) is rewritten as OUT.srt with the
cues inside the cut dropped and later cues shifted.
"""
import argparse
import re
import subprocess
from pathlib import Path


def ts(s: str) -> float:
    h, m, rest = s.split(":")
    sec, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000


def fmt(t: float) -> str:
    t = max(0.0, t)
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def cut_srt(src: Path, dst: Path, a: float, b: float, fade: float) -> int:
    shift = b - a + fade
    out, n = [], 0
    for block in re.split(r"\n\s*\n", src.read_text(encoding="utf-8").strip()):
        lines = block.splitlines()
        t0, t1 = (ts(x.strip()) for x in lines[1].split("-->"))
        if t1 <= a:
            pass
        elif t0 >= b:
            t0, t1 = t0 - shift, t1 - shift
        else:
            continue  # inside (or straddling) the removed stretch
        n += 1
        out.append(f"{n}\n{fmt(t0)} --> {fmt(t1)}\n" + "\n".join(lines[2:]))
    dst.write_text("\n\n".join(out) + "\n", encoding="utf-8")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("a", type=float)
    ap.add_argument("b", type=float)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--fade", type=float, default=0.5)
    o = ap.parse_args()
    a, b, f = o.a, o.b, o.fade
    graph = (f"[0:v]trim=0:{a},setpts=PTS-STARTPTS[v1];[0:v]trim=start={b},setpts=PTS-STARTPTS[v2];"
             f"[v1][v2]xfade=transition=fade:duration={f}:offset={a - f}[v];"
             f"[0:a]atrim=0:{a},asetpts=PTS-STARTPTS[a1];[0:a]atrim=start={b},asetpts=PTS-STARTPTS[a2];"
             f"[a1][a2]acrossfade=d={f}[a]")
    subprocess.run(["ffmpeg", "-v", "error", "-stats", "-y", "-i", str(o.src), "-filter_complex", graph,
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(o.dst)],
                   check=True)
    srt = o.src.with_suffix(".srt")
    if srt.exists():
        print(cut_srt(srt, o.dst.with_suffix(".srt"), a, b, f), "subtitle cues ->", o.dst.with_suffix(".srt"))
    print("wrote", o.dst)


if __name__ == "__main__":
    main()
