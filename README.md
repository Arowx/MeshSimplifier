# MeshSimplifier

MeshSimplifier is a fast triangle mesh simplifier for building game LODs. It is a C99 library with no dependencies beyond the platform's threads, plus a command-line tool that reads and writes glTF/GLB and OBJ, a Python binding and a pure-Python reference implementation.

It works on render meshes, the way an engine stores them: positions, UVs and normals, and an index buffer. It treats UV and normal seams as first-class, so textures don't smear as the mesh gets coarser.

![DamagedHelmet at 10% of its triangles: classic QEM scrambles the texture, MeshSimplifier keeps it](docs/images/fig_DamagedHelmet_10.png)

## Features

- **Seam handling, three modes:** `soft` (default) lets seams collapse but charges for the jump in UVs, so it never stalls. `protect` never crosses a seam. `ignore` is the naive behaviour, kept for comparison.
- **Shared vertex buffer:** with `endpoint` placement (default), every LOD indexes the original vertex buffer, so LODs swap by index buffer alone. `optimal` placement moves vertices to the error minimum and re-interpolates UVs and normals, for the best quality.
- **Error metric:** area-weighted quadrics (Garland & Heckbert), optional probabilistic quadrics (Trettner & Kobbelt 2020), a line-quadric regulariser (Liu et al. 2025), and constraint planes on borders and seams.
- **Fast:** a batched collapse strategy, and multithreaded hierarchical patches for large meshes.
- **Nested LOD chains** from one context, and **vertex locking** (`ms_create_ex`).
- **Error limit:** stop at a maximum error, given as a fraction of the bounding-box diagonal.
- **glTF / GLB in and out:** every triangle primitive in the scene is simplified. Nodes, materials, textures, skins, animations, morph targets, extra UV sets, vertex colours and GPU instancing are kept, and the original geometry is dropped, so LOD files are smaller than the source.

## Results

The benchmark used 10 textured Khronos glTF sample assets, comparing texture PSNR against the original. These are means across the 10 assets; higher is better.

| Target triangles | MeshSimplifier `soft_opt` | MeshSimplifier `soft` | meshoptimizer* | MeshLab (texture) | Classic QEM (seams ignored) |
| --- | --- | --- | --- | --- | --- |
| 50% | **38.7 dB** | 37.9 dB | 36.0 dB | 33.9 dB | 29.4 dB |
| 25% | **30.9 dB** | 30.5 dB | 28.9 dB | 28.5 dB | 24.5 dB |
| 10% | **26.0 dB** | 25.5 dB | 23.2 dB (stalls at 82% of target) | 23.3 dB | 22.0 dB |

Speed, time to reach 10% of the triangles, on a 2-core VM:

| Mesh | Triangles | 1 thread | 2 threads | meshoptimizer* | MeshLab |
| --- | --- | --- | --- | --- | --- |
| ToyCar | 88,837 | 0.15 s | (single-threaded below 100k) | 0.08 s | 0.69 s |
| Corset, subdivided | 293,184 | 0.40 s | 0.30 s | 0.12 s | 2.42 s |
| Corset, subdivided | 1,172,736 | 1.83 s | 1.23 s | 0.58 s | 15.0 s |

\* meshoptimizer here is the PyPI Python binding, which bundles an older core than the current release.

Raw data is in [`benchmark/results`](benchmark/results).

## Building

### Windows (Visual Studio or any CMake generator)

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
```

This produces `meshsimplifier.lib` (static), `meshsimplifier.dll` (for example as a Unity native plugin), `meshsimplify.exe` and `ms_bench.exe`.

### Linux / macOS

```
make            # build/libmeshsimplifier.a, .so, meshsimplify, ms_bench
make test       # full test suite under AddressSanitizer + UndefinedBehaviorSanitizer
make tsan       # multithreaded path under ThreadSanitizer
```

CMake works there too.

## Usage

### Command line (glTF/GLB or OBJ)

```
meshsimplify model.glb lod --ratios 0.5,0.25,0.1               # writes lod_50.glb, lod_25.glb, lod_10.glb
meshsimplify scene.gltf lod --gltf                             # .gltf + .bin output instead of .glb
meshsimplify model.obj lod --mode soft_opt --threads 0         # best quality, all CPU cores
meshsimplify model.glb lod --max-error 0.01                    # stop at 1% of the bounding-box diagonal
```

Modes: `soft` (default), `soft_opt`, `endpoint` (protect seams), `protect_opt`, `ignore`.

glTF notes:

- **Per primitive:** each triangle primitive is simplified separately, to the given ratio.
- **Skinned and morphing primitives:** these always use endpoint placement, so joint weights and morph deltas are never blended.
- **Unsupported:** Draco- and meshopt-compressed files are rejected. Decompress them first, for example with `gltf-transform copy`.
- **Copied unchanged:** points, lines, strips and fans.
- **Tested:** outputs pass the Khronos glTF Validator with no new issues across 20 sample models, including skinned, animated, morph-target, sparse and instanced files.

### C API

```c
#include "meshsimplifier.h"

ms_options o;
ms_default_options(&o);                     /* soft seams, endpoint placement, batched */
o.placement = MS_PLACE_OPTIMAL;             /* optional: best quality */

/* attrs: per-vertex floats, UV first (used for the seam penalty), then normals etc. */
ms_context* c = ms_create(positions, vertex_count, attrs, 5, indices, index_count, &o);
ms_run(c, index_count / 2, -1);             /* LOD1: 50% */
ms_get_indices(c, lod1_indices);
ms_run(c, index_count / 4, -1);             /* LOD2 continues from LOD1 */
ms_get_indices(c, lod2_indices);
ms_get_vertices(c, out_positions, out_attrs);  /* identical to the input with endpoint placement */
ms_destroy(c);

/* large meshes: multithreaded one-shot (0 = all cores) */
ms_simplify_parallel(positions, vertex_count, attrs, 5, indices, index_count,
                     index_count / 10, &o, 0, out_indices, out_positions, out_attrs);
```

See [`include/meshsimplifier.h`](include/meshsimplifier.h) for every option.

### Python

```
pip install -e python          # numpy; the C library is loaded from build/ or MESHSIMPLIFIER_LIB
```

```python
from meshsimplifier import NativeSimplifier, simplify_parallel, Simplifier

s = NativeSimplifier(V, F, attrs, seams="soft", placement="optimal")
lods = s.run([len(F) // 2, len(F) // 4, len(F) // 10])     # list of dicts: V, A, F, src_index

lod = simplify_parallel(V, F, attrs, len(F) // 10, threads=0)
ref = Simplifier(V, F, attrs)                               # pure-Python reference (slow)
```

`python -m meshsimplifier.cli model.glb --ratios 0.5 0.25 0.1` writes glTF LODs. It uses the Python reference and needs `trimesh`.

## How it works

1. **Welding:** vertices are welded by position, and wedges (same position, different UV or normal) are tracked per face corner.
2. **Seam test:** a collapse v → u maps each of v's wedges onto a wedge of u through the faces on edge (u, v). If the mapping is incomplete or ambiguous, the collapse would tear or smear the UVs. `protect` forbids those collapses; `soft` charges for the UV jump instead.
3. **Error:** each vertex holds a quadric (faces + line regulariser + border/seam planes). A candidate's cost is the quadric error at the kept position, plus the seam penalty.
4. **Batched strategy:** score every edge, radix-sort, apply the cheapest half of the remaining collapses that don't share a vertex, and repeat. The last few collapses use an exact priority queue. Every collapse passes the link condition, a flip check and the border rules, so topology is preserved.
5. **Parallel path:** the mesh is cut into Morton-ordered patches, which are simplified on threads with patch boundaries locked. Then it re-cuts into half as many patches, and so on, before a final whole-mesh pass. Quadrics are carried between levels, so error is always measured against the original surface.

### Research it builds on

- Garland & Heckbert, *Surface Simplification Using Quadric Error Metrics*, 1997.
- Hoppe, *New Quadric Metric for Simplifying Meshes with Appearance Attributes*, 1999 (wedges).
- Trettner & Kobbelt, *Fast and Robust QEF Minimization using Probabilistic Quadrics*, 2020.
- Liu, Rahimzadeh & Zordan, *Controlling Quadric Error Simplification with Line Quadrics*, 2025.
- meshoptimizer (Kapoulkine): endpoint collapses, vertex kinds, the attribute-aware and permissive modes.

## Repository layout

```
include/meshsimplifier.h     public C API
src/meshsimplifier.c         the library
tools/meshsimplify.c         command-line tool (glTF/GLB and OBJ)
tools/gltf_lod.c             glTF/GLB reading, per-primitive simplification and writing
tools/ms_bench.c             timing driver
tests/test_meshsimplifier.c  unit, property, fuzz and parallel tests
tests/test_gltf.c            glTF round trip on tests/data/skinned_capsule.gltf (a self-made skinned, animated mesh)
third_party/cgltf/           cgltf (MIT, Johannes Kuhlmann) for glTF parsing and writing
python/meshsimplifier/       Python reference, ctypes binding and glTF CLI
benchmark/                   comparison harness (fetch_assets.py downloads the test models)
docs/images/                 comparison renders
```

## Benchmark

```
pip install -r benchmark/requirements.txt
python benchmark/fetch_assets.py
python benchmark/run.py Duck,DamagedHelmet cb_soft,cb_soft_opt,meshopt,meshlab_tex
python benchmark/speed.py
```

The test models are Khronos glTF sample assets, under their own licences. They are downloaded rather than included here.

## Licence

MeshSimplifier is MIT licensed (see `LICENSE`). The bundled [cgltf](https://github.com/jkuhlmann/cgltf) is also MIT; see `third_party/cgltf/LICENSE`.
