"""
Generate an LOD chain for a textured mesh.

    python -m meshsimplifier.cli model.glb --ratios 0.5 0.25 0.1 --mode soft_opt -o out_prefix

Modes (see README):
  endpoint    seams protected, half-edge collapses -> all LODs share the source vertex buffer
  soft        (default) seams may collapse at an attribute-jump cost (never gets stuck), shared vertex buffer
  soft_opt    soft seams + QEM-optimal placement with UV/normal re-interpolation (best quality)
  protect_opt hard seam protection + optimal placement for interior vertices
  hybrid      'endpoint' down to --switch-at (0.25), then 'soft' for the far LODs
Writes one .glb per LOD (single mesh, base-colour texture carried over when present).
"""
import argparse
import numpy as np
import trimesh
from .reference import Simplifier

MODES = {
    "endpoint":    dict(seams="protect", placement="endpoint"),
    "soft":        dict(seams="soft", placement="endpoint"),
    "soft_opt":    dict(seams="soft", placement="optimal"),
    "protect_opt": dict(seams="protect", placement="optimal"),
    "hybrid":      dict(seams="protect", placement="endpoint"),  # switches to soft below --switch-at
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.25, 0.1])
    ap.add_argument("--mode", choices=MODES, default="soft")
    ap.add_argument("--switch-at", type=float, default=0.25)
    ap.add_argument("--line-weight", type=float, default=1e-3)
    ap.add_argument("--quadric", choices=["plane", "prob"], default="plane")
    ap.add_argument("-o", "--out", default="lod")
    a = ap.parse_args()

    scene = trimesh.load(a.mesh, process=False)
    mesh = max(scene.geometry.values(), key=lambda g: len(g.faces)) if hasattr(scene, "geometry") else scene
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    uv = getattr(mesh.visual, "uv", None)
    N = np.asarray(mesh.vertex_normals)
    attrs = np.hstack([uv, N]) if uv is not None else N
    s = Simplifier(V, F, attrs, quadric=a.quadric, line_w=a.line_weight,
                   attr_dims=2 if uv is not None else 3, **MODES[a.mode])
    ratios = sorted(a.ratios, reverse=True)
    snaps = []
    for r in ratios:
        if a.mode == "hybrid" and r < a.switch_at and s.seams != "soft":
            s.set_mode(seams="soft")
        snaps += s.run([int(len(F) * r)])
    for r, snap in zip(ratios, snaps):
        A = snap["A"]
        if uv is not None:
            vis = trimesh.visual.TextureVisuals(uv=A[:, :2], material=mesh.visual.material)
            n = A[:, 2:5]
        else:
            vis, n = None, A
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        out = trimesh.Trimesh(snap["V"], snap["F"], vertex_normals=n, visual=vis, process=False)
        path = f"{a.out}_{int(round(r * 100))}.glb"
        out.export(path)
        print(f"{path}: {len(snap['F'])} tris, {len(snap['V'])} verts, {snap['time']:.2f}s")


if __name__ == "__main__":
    main()
