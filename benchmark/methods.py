"""Wrappers so every method returns {'V','F','uv'(per render vertex or None),'time'}."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import time
import numpy as np
import meshoptimizer as mo
import fast_simplification as fs
import pymeshlab as ml
from meshsimplifier.reference import Simplifier, cluster_simplify, _weld

import ctypes
from meshoptimizer._loader import lib as _molib
_P = ctypes.POINTER
_molib.meshopt_simplifyWithAttributes.restype = ctypes.c_size_t
_molib.meshopt_simplifyWithAttributes.argtypes = [
    _P(ctypes.c_uint), _P(ctypes.c_uint), ctypes.c_size_t, _P(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
    _P(ctypes.c_float), ctypes.c_size_t, _P(ctypes.c_float), ctypes.c_size_t, _P(ctypes.c_ubyte),
    ctypes.c_size_t, ctypes.c_float, ctypes.c_uint, _P(ctypes.c_float)]

OURS = {
    "qem":      dict(quadric="plane", seams="ignore",  placement="optimal"),
    "pqem":     dict(quadric="prob",  seams="ignore",  placement="optimal"),
    "lqem":     dict(quadric="plane", line_w=1e-3, seams="ignore", placement="optimal"),
    "game":     dict(quadric="plane", line_w=1e-3, seams="protect", placement="endpoint"),
    "game_opt": dict(quadric="plane", line_w=1e-3, seams="protect", placement="optimal"),
    "game_soft": dict(quadric="plane", line_w=1e-3, seams="soft", placement="endpoint"),
    "game_soft_opt": dict(quadric="plane", line_w=1e-3, seams="soft", placement="optimal"),
}


def run_ours(name, V, F, uv, N, targets):
    t = time.perf_counter()
    s = Simplifier(V, F, np.hstack([uv, N]), **OURS[name])
    t_init = time.perf_counter() - t
    out = []
    for snap in s.run(targets):
        out.append(dict(V=snap["V"], F=snap["F"], uv=snap["A"][:, :2], time=snap["time"] + t_init))
    return out


def run_hybrid(V, F, uv, N, targets, switch=0.25):
    t = time.perf_counter()
    s = Simplifier(V, F, np.hstack([uv, N]), **OURS["game"])
    out = []
    for tg in sorted(targets, reverse=True):
        if tg < switch * len(F) * 0.999 and s.seams != "soft":
            s.set_mode(seams="soft")
        snap = s.run([tg])[0]
        out.append(dict(V=snap["V"], F=snap["F"], uv=snap["A"][:, :2], time=time.perf_counter() - t))
    return out


from meshsimplifier.native import NativeSimplifier as CSimplifier

C_MODES = {
    "c_qem":      dict(seams="ignore", placement="optimal", line_w=0.0, strategy="greedy"),
    "c_game":     dict(seams="protect", placement="endpoint", strategy="greedy"),
    "c_soft":     dict(seams="soft", placement="endpoint", strategy="greedy"),
    "c_soft_opt": dict(seams="soft", placement="optimal", strategy="greedy"),
    "cb05_soft":     dict(seams="soft", placement="endpoint", strategy="batched", batch_frac=0.5),
    "cb05_soft_opt": dict(seams="soft", placement="optimal", strategy="batched", batch_frac=0.5),
    "cb10_soft":     dict(seams="soft", placement="endpoint", strategy="batched", batch_frac=1.0),
    "cb10_soft_opt": dict(seams="soft", placement="optimal", strategy="batched", batch_frac=1.0),
    "cb_soft":       dict(seams="soft", placement="endpoint", strategy="batched"),
    "cb_soft_opt":   dict(seams="soft", placement="optimal", strategy="batched"),
}
from meshsimplifier.native import simplify_parallel


def run_cpar(name, V, F, uv, N, targets, threads=2):
    kw = dict(cp_soft=dict(seams="soft", placement="endpoint"),
              cp_soft_opt=dict(seams="soft", placement="optimal"),
              cp4_soft_opt=dict(seams="soft", placement="optimal"))[name]
    if name.startswith("cp4"):
        threads = 4
    out = []
    A = np.hstack([uv, N])
    for tg in targets:
        t = time.perf_counter()
        snap = simplify_parallel(V, F, A, tg, threads=threads, **kw)
        out.append(dict(V=snap["V"], F=snap["F"], uv=snap["A"][:, :2], time=time.perf_counter() - t))
    return out


def run_c(name, V, F, uv, N, targets):
    """C port, timed per target from scratch (create + run) so it is comparable to the libraries."""
    out = []
    A = np.hstack([uv, N])
    for tg in targets:
        t = time.perf_counter()
        s = CSimplifier(V, F, A, **C_MODES[name])
        s.run_to(tg)
        dt = time.perf_counter() - t
        snap = s.export()
        out.append(dict(V=snap["V"], F=snap["F"], uv=snap["A"][:, :2], time=dt))
    return out


def run_cluster(V, F, uv, N, targets):
    out = []
    for tg in targets:
        t = time.perf_counter()
        r = cluster_simplify(V, F, uv, tg)
        out.append(dict(V=r["V"], F=r["F"], uv=r["A"], time=time.perf_counter() - t))
    return out


def _compact(V, F, uv):
    used, inv = np.unique(F.ravel(), return_inverse=True)
    return V[used], inv.reshape(-1, 3), None if uv is None else uv[used]


def run_meshopt(V, F, uv, N, targets, attrs=False):
    Vf = np.ascontiguousarray(V, np.float32)
    idx = np.ascontiguousarray(F.ravel(), np.uint32)
    A = np.ascontiguousarray(np.hstack([uv, N]), np.float32)
    w = np.array([1, 1, 0.5, 0.5, 0.5], np.float32)
    out = []
    for tg in targets:
        dst = np.zeros_like(idx)
        t = time.perf_counter()
        if attrs:
            n = mo.simplify_with_attributes(dst, idx, Vf, A, w, vertex_lock=np.zeros(len(Vf), np.uint8), target_index_count=tg * 3, target_error=1.0)
        else:
            n = mo.simplify(dst, idx, Vf, target_index_count=tg * 3, target_error=1.0)
        dt = time.perf_counter() - t
        Vo, Fo, uvo = _compact(V, dst[:n].reshape(-1, 3).astype(np.int64), uv)
        out.append(dict(V=Vo, F=Fo, uv=uvo, time=dt))
    return out


def run_fastsimp(V, F, uv, N, targets):
    diag = np.linalg.norm(V.max(0) - V.min(0))
    P, pid = _weld(V, diag * 1e-5)
    FP = pid[F]
    out = []
    for tg in targets:
        t = time.perf_counter()
        Vo, Fo = fs.simplify(P.astype(np.float32), FP.astype(np.int64), target_count=tg)
        out.append(dict(V=np.asarray(Vo, float), F=np.asarray(Fo, np.int64), uv=None, time=time.perf_counter() - t))
    return out


def run_meshlab(V, F, uv, N, targets):
    diag = np.linalg.norm(V.max(0) - V.min(0))
    P, pid = _weld(V, diag * 1e-5)
    FP = pid[F]
    keep = (FP[:, 0] != FP[:, 1]) & (FP[:, 1] != FP[:, 2]) & (FP[:, 0] != FP[:, 2])
    FP, Fk = FP[keep], F[keep]
    import os, tempfile
    d = tempfile.mkdtemp(); obj = os.path.join(d, "m.obj")
    from PIL import Image
    Image.new("RGB", (4, 4)).save(os.path.join(d, "t.png"))
    open(os.path.join(d, "m.mtl"), "w").write("newmtl m\nmap_Kd t.png\n")
    with open(obj, "w") as fh:
        fh.write("mtllib m.mtl\n")
        fh.write("".join("v %.9g %.9g %.9g\n" % tuple(p) for p in P))
        fh.write("".join("vt %.9g %.9g\n" % tuple(t) for t in uv))
        fh.write("usemtl m\n")
        fh.write("".join("f %d/%d %d/%d %d/%d\n" % (a+1, x+1, b+1, y+1, c+1, z+1)
                         for (a, b, c), (x, y, z) in zip(FP, Fk)))
    out = []
    for tg in targets:
        ms = ml.MeshSet()
        ms.load_new_mesh(obj)
        t = time.perf_counter()
        ms.meshing_decimation_quadric_edge_collapse_with_texture(
            targetfacenum=int(tg), qualitythr=0.3, extratcoordw=1.0, preserveboundary=True,
            optimalplacement=True, preservenormal=True, planarquadric=False)
        dt = time.perf_counter() - t
        m = ms.current_mesh()
        Vm, Fm = m.vertex_matrix(), m.face_matrix().astype(np.int64)
        wt = m.wedge_tex_coord_matrix()
        # expand to a per-corner render buffer, then dedupe identical (pos, uv) pairs
        Vc = Vm[Fm].reshape(-1, 3); Uc = wt.reshape(-1, 2)
        key = np.round(np.hstack([Vc, Uc]) * 1e6).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        out.append(dict(V=Vc[first], F=inv.reshape(-1, 3), uv=Uc[first], time=dt))
    return out


METHODS = {
    "cluster": run_cluster,
    **{k: (lambda k: lambda *a: run_ours(k, *a))(k) for k in OURS},
    "hybrid": run_hybrid,
    **{k: (lambda k: lambda *a: run_c(k, *a))(k) for k in C_MODES},
    **{k: (lambda k: lambda *a: run_cpar(k, *a))(k) for k in ("cp_soft", "cp_soft_opt", "cp4_soft_opt")},
    "meshopt": run_meshopt,
    "meshopt_attr": lambda *a: run_meshopt(*a, attrs=True),
    "meshlab_tex": run_meshlab,
    "fastsimp": run_fastsimp,
}
