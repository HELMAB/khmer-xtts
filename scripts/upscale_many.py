"""upscale_many.py MODEL OUT_DIR IN... : Real-ESRGAN x4 (tiled) then Lanczos down to 2x, JPEG q95 as <stem>_hd.jpg."""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from spandrel import ModelLoader
model = ModelLoader().load_from_file(sys.argv[1]).eval()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(dev)
T, O = 384, 24
out_dir = Path(sys.argv[2])
for f in sys.argv[3:]:
    img = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
    h, w, _ = img.shape
    res = np.zeros((h * 4, w * 4, 3), np.float32)
    for y in range(0, h, T):
        for x in range(0, w, T):
            y0, x0 = max(0, y - O), max(0, x - O)
            y1, x1 = min(h, y + T + O), min(w, x + T + O)
            t = torch.from_numpy(img[y0:y1, x0:x1]).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                o = model(t)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            ty, tx = (y - y0) * 4, (x - x0) * 4
            hh, ww = min(T, h - y) * 4, min(T, w - x) * 4
            res[y * 4:y * 4 + hh, x * 4:x * 4 + ww] = o[ty:ty + hh, tx:tx + ww]
    hd = Image.fromarray((res * 255).round().astype(np.uint8)).resize((w * 2, h * 2), Image.LANCZOS)
    soft = Image.open(f).convert("RGB").resize((w * 2, h * 2), Image.LANCZOS)
    hd = Image.blend(hd, soft, 0.2)  # keep ESRGAN from inventing texture on fine patterns (krama checks, lace)
    hd.save(out_dir / (Path(f).stem + "_hd.jpg"), quality=95, subsampling=0)
    print("wrote", Path(f).stem, hd.size, flush=True)
