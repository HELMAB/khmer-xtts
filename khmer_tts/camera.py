"""3D camera for browser windows (storyboard "camera": "3d", or per media "camera": true / false).

Each browser window
- swings in from a 3D tilt (rotated about its vertical and horizontal axes) and settles flat,
- keeps a slow 3D sway while it is on screen,
- and at its `focus_line` the camera pushes into the `focus` box (the page zooms inside the window, the
  focus ring zooming with it), then holds there, so the viewer sees the detail being described.
Per media: "zoom" (max zoom, default 1.8; 1 turns the push-in off), "tilt" (entrance degrees, default 24).
Frames are drawn per time step: crop + resize of the screenshot, a perspective warp and a cheap shadow.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MARGIN = 90        # canvas padding around the window, room for the tilt and the shadow
D = 2200.0         # camera distance in px (smaller = stronger perspective)
ENTER_S = 1.3      # seconds to settle from the entrance tilt
ZOOM_S = 1.3       # seconds for the push-in


def _v():
    from . import video
    return video


def _ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def _ease_out(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1 - (1 - p) ** 3


def _coeffs(dst, src):
    """PIL PERSPECTIVE data mapping output points `dst` to input points `src` (4 pairs each)."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def _project(w, h, ay, ax, cx, cy):
    """Corners of a w×h card rotated by ay (about Y) and ax (about X) degrees, projected around (cx, cy)."""
    ry, rx = math.radians(ay), math.radians(ax)
    out = []
    for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        x1, z1 = x * math.cos(ry), -x * math.sin(ry)            # about Y
        y2, z2 = y * math.cos(rx) - z1 * math.sin(rx), y * math.sin(rx) + z1 * math.cos(rx)  # about X
        s = D / (D + z2)
        out.append((cx + x1 * s, cy + y2 * s))
    return out


class BrowserCamera:
    """t -> canvas image (window warped in 3D, with shadow) for one browser media."""

    def __init__(self, shot: Image.Image, crop, w: int, url: str, t_in: float, t_focus: float | None,
                 focus, zoom: float = 1.8, tilt: float = 24.0, seed: int = 0):
        V = _v()
        self.shot = shot.convert("RGB")
        self.crop = crop
        cx, cy, cw, ch = crop
        s = w / cw
        self.w, self.h = w, V.BAR_H + int(ch * s)
        self.frame = V.window_frame(self.w, self.h, url, url=True)
        self.body_size = (self.w - 4, self.h - V.BAR_H - 2)
        self.body_mask = Image.new("L", self.body_size, 0)
        ImageDraw.Draw(self.body_mask).rounded_rectangle(
            (0, -V.WIN_R, self.body_size[0] - 1, self.body_size[1] - 1), radius=V.WIN_R - 2, fill=255)
        self.bar_h = V.BAR_H
        self.t_in, self.t_focus, self.focus = t_in, t_focus, focus
        self.tilt = tilt
        self.accent = V.HIGHLIGHT
        # push-in target: centre on the focus box, never closer than leaves ~25% around it
        self.z_max = 1.0
        if focus and t_focus is not None:
            fx, fy, fw, fh = focus
            self.z_max = max(1.0, min(zoom, cw / (fw * 1.3), ch / (fh * 1.3)))
            self.target = (fx + fw / 2, fy + fh / 2)
        self.size = (self.w + 2 * MARGIN, self.h + 2 * MARGIN)
        self.phase = seed * 1.7

    def _view(self, t):
        """Visible screenshot rectangle at time t (zoomed toward the focus)."""
        cx, cy, cw, ch = self.crop
        z, ccx, ccy = 1.0, cx + cw / 2, cy + ch / 2
        if self.z_max > 1.0:
            p = _ease((t - self.t_focus - 0.1) / ZOOM_S)
            z = 1 + (self.z_max - 1) * p
            ccx += (self.target[0] - ccx) * p
            ccy += (self.target[1] - ccy) * p
        vw, vh = cw / z, ch / z
        # keep the view inside the screenshot
        x0 = min(max(ccx - vw / 2, 0), self.shot.width - vw)
        y0 = min(max(ccy - vh / 2, 0), self.shot.height - vh)
        return x0, y0, vw, vh

    def _window(self, t) -> Image.Image:
        x0, y0, vw, vh = self._view(t)
        bw, bh = self.body_size
        body = self.shot.transform((bw, bh), Image.EXTENT, (x0, y0, x0 + vw, y0 + vh), Image.BICUBIC)
        win = self.frame.copy()
        win.paste(body, (2, self.bar_h), self.body_mask)
        if self.focus and self.t_focus is not None and t >= self.t_focus + 0.2:
            a = min(1.0, (t - self.t_focus - 0.2) / 0.3)
            fx, fy, fw, fh = self.focus
            sx, sy = bw / vw, bh / vh
            rx0, ry0 = 2 + (fx - x0) * sx, self.bar_h + (fy - y0) * sy
            rx1, ry1 = rx0 + fw * sx, ry0 + fh * sy
            ring = Image.new("RGBA", win.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(ring)
            pad = 8
            d.rounded_rectangle((rx0 - pad - 4, ry0 - pad - 4, rx1 + pad + 4, ry1 + pad + 4), radius=18,
                                outline=self.accent + (int(90 * a),), width=12)
            d.rounded_rectangle((rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad), radius=14,
                                outline=self.accent + (int(255 * a),), width=6)
            clip = Image.new("L", win.size, 0)
            clip.paste(self.body_mask, (2, self.bar_h))
            ring.putalpha(Image.fromarray(np.minimum(np.asarray(ring.getchannel("A")), np.asarray(clip))))
            win.alpha_composite(ring)
        return win

    def __call__(self, t: float) -> Image.Image:
        win = self._window(t)
        p = _ease_out((t - self.t_in) / ENTER_S)
        sway_y = 3.2 * math.sin((t + self.phase) / 2.6)
        sway_x = 1.6 * math.sin((t + self.phase) / 3.4 + 1.0)
        ay = self.tilt * (1 - p) + sway_y * p
        ax = self.tilt * 0.45 * (1 - p) + sway_x * p
        W_, H_ = self.size
        cx, cy = W_ / 2, H_ / 2
        dst = _project(self.w, self.h, ay, ax, cx, cy)
        src = [(0, 0), (self.w, 0), (self.w, self.h), (0, self.h)]
        warped = win.transform(self.size, Image.PERSPECTIVE, _coeffs(dst, src), Image.BICUBIC)
        # shadow: the warped alpha, blurred at quarter size, pushed down
        a = warped.getchannel("A").resize((W_ // 4, H_ // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5))
        a = a.resize(self.size, Image.BILINEAR).point(lambda v: v * 150 // 255)
        out = Image.new("RGBA", self.size, (0, 0, 0, 0))
        sh = Image.new("RGBA", self.size, (0, 0, 0, 0))
        sh.putalpha(a)
        out.alpha_composite(sh, (0, 18), (0, 0, W_, H_ - 18))
        out.alpha_composite(warped)
        return out
