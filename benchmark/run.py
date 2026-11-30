import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import sys, json, time, traceback
import numpy as np
from load import load
from methods import METHODS
from metrics import reference_renders, image_error, geo_error, tri_quality

RATIOS = [0.5, 0.25, 0.1, 0.05]
assets = sys.argv[1].split(",")
methods = sys.argv[2].split(",") if len(sys.argv) > 2 else list(METHODS)
rows = []
for a in assets:
    V, F, uv, N, tex = load(a)
    diag = np.linalg.norm(V.max(0) - V.min(0))
    fr, refs = reference_renders(V, F, uv, tex)
    q0 = tri_quality(V, F)
    targets = [max(int(len(F) * r), 4) for r in RATIOS]
    print(f"== {a}: {len(V)} verts {len(F)} tris", flush=True)
    for m in methods:
        try:
            res = METHODS[m](V, F, uv, N, targets)
        except Exception as e:
            traceback.print_exc(); continue
        for r, tg, out in zip(RATIOS, targets, res):
            hd, md = geo_error(V, F, out["V"], out["F"], diag)
            ps, pa = image_error(refs, fr, out["V"], out["F"], out["uv"], tex)
            q, sl = tri_quality(out["V"], out["F"])
            row = dict(asset=a, method=m, ratio=r, target=tg, tris=len(out["F"]), verts=len(out["V"]),
                       src_tris=len(F), src_verts=len(V), time=out["time"], hausdorff=hd, mean_dist=md,
                       psnr_shade=ps, psnr_tex=pa, quality=q, slivers=sl)
            rows.append(row)
            print(f"{m:13s} r={r:<5} tris={row['tris']:6d} v={row['verts']:6d} t={out['time']:.2f}s "
                  f"H={hd:.3f}% M={md:.4f}% shade={ps:.2f}dB tex={pa:.2f}dB q={q:.2f}", flush=True)
json.dump(rows, open(os.path.join(HERE, "results", f"results_{'_'.join(assets)}__{'_'.join(methods)}.json"), "w"), indent=1)
