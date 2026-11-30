"""Side-by-side textured renders of each method at one LOD ratio."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import sys
import numpy as np
from PIL import Image, ImageDraw
from load import load
from methods import METHODS
from metrics import render, frame_of

asset, ratio = sys.argv[1], float(sys.argv[2])
methods = sys.argv[3].split(",")
view = np.array([float(x) for x in sys.argv[4].split(",")]) if len(sys.argv) > 4 else np.array([0.6, 0.35, 1.0])
view /= np.linalg.norm(view)
V, F, uv, N, tex = load(asset)
fr = frame_of(V)
RES = 360


def img(Vx, Fx, uvx, label):
    s, a, m = render(Vx, Fx, uvx, tex, fr, view, res=RES)
    if uvx is None:
        a = np.full_like(a, 0.75)
    col = a * (0.35 + 0.65 * s[..., None])
    col[~m] = 1.0
    im = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, RES, 22], fill=(255, 255, 255))
    d.text((6, 5), label, fill=(0, 0, 0))
    return im


tiles = [img(V, F, uv, f"original  {len(F)} tris")]
tg = int(len(F) * ratio)
for m in methods:
    out = METHODS[m](V, F, uv, N, [tg])[0]
    tiles.append(img(out["V"], out["F"], out["uv"], f"{m}  {len(out['F'])} tris"))
cols = min(len(tiles), 4)
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * RES, rows * RES), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * RES, (i // cols) * RES))
sheet.save(os.path.join(HERE, "..", "docs", "images", f"fig_{asset}_{int(ratio * 100)}.png"))
print("saved", f"../docs/images/fig_{asset}_{int(ratio * 100)}.png")
