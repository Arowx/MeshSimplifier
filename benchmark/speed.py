"""Speed benchmark: time to reach 10% triangles from scratch, best of N runs, single thread."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import json, subprocess, sys, time
import numpy as np
import trimesh
from load import load
import methods as bm
from meshsimplifier.reference import Simplifier

REPS = 3
BENCH = os.environ.get("MS_BENCH", os.path.join(HERE, "..", "build", "ms_bench.exe" if os.name == "nt" else "ms_bench"))
if os.name == "nt" and not os.path.exists(BENCH):
    BENCH = os.path.join(HERE, "..", "build", "Release", "ms_bench.exe")


def subdivide(V, F, uv, N, times):
    for _ in range(times):
        V2, F2, attr = trimesh.remesh.subdivide(V, F, vertex_attributes={"uv": uv, "n": N})
        V, F, uv, N = V2, F2, attr["uv"], attr["n"]
    return np.asarray(V), np.asarray(F), np.asarray(uv), np.asarray(N)


def dump(path, V, F, uv, N):
    A = np.hstack([uv, N]).astype(np.float32)
    with open(path, "wb") as f:
        np.array([len(V), len(F) * 3, A.shape[1]], np.uint32).tofile(f)
        V.astype(np.float32).tofile(f); A.tofile(f); F.astype(np.uint32).ravel().tofile(f)


def best(fn):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


cases = [("Duck", 0), ("DamagedHelmet", 0), ("Corset", 0), ("ToyCar", 0), ("Corset", 2), ("ToyCar", 1), ("Corset", 3)]
rows = []
for name, sub in cases:
    V, F, uv, N, tex = load(name)
    if sub:
        V, F, uv, N = subdivide(V, F, uv, N, sub)
    label = name + (f" x{4 ** sub}" if sub else "")
    tg = len(F) // 10
    path = os.path.join(HERE, f"speed_{name}_{sub}.bin")
    dump(path, V, F, uv, N)
    r = dict(asset=label, tris=len(F))
    runs = {  # name: (binary, seams, placement, strategy, threads)
        "c2_greedy_soft": (BENCH, 2, 0, 0, 1),     # new layout, exact greedy queue
        "c2_soft": (BENCH, 2, 0, 1, 1),            # new default: batched + greedy tail
        "c2_soft_opt": (BENCH, 2, 1, 1, 1),
        "c2_soft_2t": (BENCH, 2, 0, 1, 2),         # hierarchical patches, 2 threads
        "c2_soft_opt_2t": (BENCH, 2, 1, 1, 2),
    }
    for mode, (exe, seams, place, strat, th) in runs.items():
        cmd = [exe, path, "0.1", str(seams), str(place), "5"]
        if strat is not None:
            cmd += [str(strat), "0.5", str(th)]
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        r[mode] = float(out.split("best ")[1].split(" s")[0])
    r["meshopt"] = best(lambda: bm.run_meshopt(V, F, uv, N, [tg]))
    r["meshopt_attr"] = best(lambda: bm.run_meshopt(V, F, uv, N, [tg], attrs=True))
    r["meshlab_tex"] = min(bm.run_meshlab(V, F, uv, N, [tg])[0]["time"] for _ in range(REPS))
    r["fastsimp"] = min(bm.run_fastsimp(V, F, uv, N, [tg])[0]["time"] for _ in range(REPS))
    if len(F) <= 20000:
        t = time.perf_counter()
        Simplifier(V, F, np.hstack([uv, N]), line_w=1e-3, seams="soft", placement="endpoint").run([tg])
        r["py_soft"] = time.perf_counter() - t
    rows.append(r)
    print(json.dumps(r), flush=True)
json.dump(rows, open(os.path.join(HERE, "results", "speed_results_v2.json"), "w"), indent=1)
