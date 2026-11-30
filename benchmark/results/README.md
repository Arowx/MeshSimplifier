# Benchmark results

Raw rows behind the numbers in the project README. One row per asset × method × LOD ratio, with
triangles, vertices, time, Hausdorff and mean distance (% of bounding-box diagonal), texture and
shading PSNR (dB), triangle quality and reach.

- `all_results.json` is the Python-era comparison of all approaches (cluster, qem, pqem, lqem, game*, hybrid,
  meshoptimizer, MeshLab, fast-simplification). These were recovered from run logs, so values are rounded.
- `results_*__<methods>.json` files are later runs, named by asset list and method list:
  - `c_*` is the C library with the exact greedy queue.
  - `cb*` is the batched strategy.
  - `cp*` is the multithreaded path.
- `speed_results.json` is from the first C port, and `speed_results_v2.json` is from the current C library. Both are on a 2-core VM.

Method names in older files predate the rename (gamesimp → MeshSimplifier); the algorithms are
the same.
