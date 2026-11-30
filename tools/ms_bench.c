/* Standalone timing driver: ms_bench mesh.bin ratio seams placement [reps] [strategy 0=greedy 1=batched] [batch_frac] [threads, 1 = single path, 0 = all CPUs]
 * mesh.bin = u32 nv, u32 ni, u32 na, f32 pos[nv*3], f32 attr[nv*na], u32 idx[ni] */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE   /* full macOS API: _POSIX_C_SOURCE alone hides _SC_NPROCESSORS_ONLN */
#endif
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "meshsimplifier.h"
#include <stdio.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <windows.h>
static double now(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif
int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s mesh.bin ratio seams(0-2) placement(0-1) [reps]\n", argv[0]); return 2; }
    FILE* f = fopen(argv[1], "rb"); if (!f) return 1;
    uint32_t h[3]; if (fread(h, 4, 3, f) != 3) return 1;
    float* v = malloc(12ull * h[0]); float* a = malloc(4ull * h[0] * (h[2] ? h[2] : 1)); uint32_t* idx = malloc(4ull * h[1]);
    if (fread(v, 12, h[0], f) != h[0] || fread(a, 4ull * h[2], h[0], f) != h[0] || fread(idx, 4, h[1], f) != h[1]) return 1;
    fclose(f);
    ms_options o; ms_default_options(&o); o.seams = atoi(argv[3]); o.placement = atoi(argv[4]);
    int reps = argc > 5 ? atoi(argv[5]) : 5;
    if (argc > 6) o.strategy = atoi(argv[6]);
    if (argc > 7) o.batch_frac = (float)atof(argv[7]);
    int threads = argc > 8 ? atoi(argv[8]) : 1;
    size_t target = (size_t)(h[1] / 3 * atof(argv[2])) * 3;
    double best = 1e9, bi = 0; size_t n = 0;
    for (int r = 0; r < reps; ++r) {
        double t0 = now(), t1, t2;
        if (threads != 1) {
            uint32_t* out = malloc(4ull * h[1]);
            n = ms_simplify_parallel(v, h[0], a, h[2], idx, h[1], target, &o, threads, out, NULL, NULL);
            t1 = t2 = now(); free(out);
        } else {
            ms_context* c = ms_create(v, h[0], a, h[2], idx, h[1], &o);
            t1 = now();
            n = ms_run(c, target, -1);
            t2 = now();
            ms_destroy(c);
        }
        if (t2 - t0 < best) { best = t2 - t0; bi = t1 - t0; }
    }
    printf("%u tris -> %zu tris: best %.4f s (init %.4f s)\n", h[1] / 3, n / 3, best, bi);
    return 0;
}
