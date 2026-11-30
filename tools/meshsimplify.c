/* meshsimplify — build an LOD chain from a glTF/GLB or Wavefront OBJ file.
 *
 *   meshsimplify in.glb|in.gltf|in.obj out_prefix [--ratios 0.5,0.25,0.1]
 *                [--mode soft|soft_opt|endpoint|protect_opt|ignore] [--max-error 0.01]
 *                [--line-weight 0.001] [--prob] [--greedy] [--threads N] [--gltf]
 *
 * glTF/GLB: writes out_prefix_<pct>.glb per ratio (or .gltf + .bin with --gltf). Every triangle
 * primitive is simplified; scene, materials, textures, skins, animations and morph targets are kept.
 * OBJ: writes out_prefix_<pct>.obj per ratio, keeping v/vt/vn. Polygons are fan-triangulated;
 * materials and groups are dropped. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE   /* full macOS API: _POSIX_C_SOURCE alone hides _SC_NPROCESSORS_ONLN */
#endif
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "meshsimplifier.h"
#include "gltf_lod.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

typedef struct { float* d; size_t n, cap; } fvec;
typedef struct { long long* d; size_t n, cap; } lvec;
static void fpush(fvec* v, float x) { if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 1024; v->d = realloc(v->d, v->cap * sizeof(float)); } v->d[v->n++] = x; }
static void lpush(lvec* v, long long x) { if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 1024; v->d = realloc(v->d, v->cap * sizeof(long long)); } v->d[v->n++] = x; }

typedef struct { long long key; uint32_t corner; } ck;
static int ck_cmp(const void* a, const void* b) {
    long long x = ((const ck*)a)->key, y = ((const ck*)b)->key;
    return x < y ? -1 : x > y;
}

static long long fix(long long i, size_t n) { return i < 0 ? (long long)n + i : i - 1; }

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s in.glb|in.gltf|in.obj out_prefix [--ratios 0.5,0.25,0.1] [--mode soft|soft_opt|endpoint|protect_opt|ignore]\n"
                        "       [--max-error 0.01] [--line-weight 0.001] [--prob] [--greedy] [--threads N]\n"
                        "  --threads N  N > 1 uses the multithreaded patch path (0 = all CPUs) for each LOD from the source\n"
                        "  --gltf       glTF input: write .gltf + .bin instead of .glb\n", argv[0]);
        return 2;
    }
    const char* ratios = "0.5,0.25,0.1";
    ms_options o; ms_default_options(&o);
    double max_error = -1;
    int threads = 1, write_gltf = 0;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--ratios") && i + 1 < argc) ratios = argv[++i];
        else if (!strcmp(argv[i], "--max-error") && i + 1 < argc) max_error = atof(argv[++i]);
        else if (!strcmp(argv[i], "--line-weight") && i + 1 < argc) o.line_w = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--prob")) o.quadric = MS_QUADRIC_PROB;
        else if (!strcmp(argv[i], "--greedy")) o.strategy = MS_STRATEGY_GREEDY;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gltf")) write_gltf = 1;
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!strcmp(m, "soft")) { o.seams = MS_SEAMS_SOFT; o.placement = MS_PLACE_ENDPOINT; }
            else if (!strcmp(m, "soft_opt")) { o.seams = MS_SEAMS_SOFT; o.placement = MS_PLACE_OPTIMAL; }
            else if (!strcmp(m, "endpoint")) { o.seams = MS_SEAMS_PROTECT; o.placement = MS_PLACE_ENDPOINT; }
            else if (!strcmp(m, "protect_opt")) { o.seams = MS_SEAMS_PROTECT; o.placement = MS_PLACE_OPTIMAL; }
            else if (!strcmp(m, "ignore")) { o.seams = MS_SEAMS_IGNORE; o.placement = MS_PLACE_OPTIMAL; }
            else { fprintf(stderr, "unknown mode %s\n", m); return 2; }
        } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }

    if (ms_gltf_is_gltf_path(argv[1])) {
        double rs[64]; int nr = 0;
        const char* q = ratios;
        while (*q && nr < 64) { rs[nr++] = strtod(q, (char**)&q); if (*q == ',') q++; else break; }
        printf("%s:\n", argv[1]);
        return ms_gltf_lods(argv[1], argv[2], rs, nr, &o, threads, max_error, write_gltf, 1) ? 1 : 0;
    }
    FILE* f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 1; }
    fvec P = {0}, T = {0}, N = {0};
    lvec C = {0};  /* corners: (v, vt, vn) packed as three entries */
    char line[4096];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == 'v' && line[1] == ' ') { float x, y, z; if (sscanf(line + 2, "%f %f %f", &x, &y, &z) == 3) { fpush(&P, x); fpush(&P, y); fpush(&P, z); } }
        else if (line[0] == 'v' && line[1] == 't') { float u = 0, v = 0; sscanf(line + 3, "%f %f", &u, &v); fpush(&T, u); fpush(&T, v); }
        else if (line[0] == 'v' && line[1] == 'n') { float x = 0, y = 0, z = 0; sscanf(line + 3, "%f %f %f", &x, &y, &z); fpush(&N, x); fpush(&N, y); fpush(&N, z); }
        else if (line[0] == 'f' && line[1] == ' ') {
            long long poly[64][3]; int np = 0;
            char* s = line + 2;
            while (*s && np < 64) {
                while (*s == ' ' || *s == '\t') s++;
                if (!*s || *s == '\n' || *s == '\r') break;
                long long vi = 0, ti = 0, ni = 0;
                vi = strtoll(s, &s, 10);
                if (*s == '/') { s++; if (*s != '/') ti = strtoll(s, &s, 10); if (*s == '/') { s++; ni = strtoll(s, &s, 10); } }
                poly[np][0] = fix(vi, P.n / 3); poly[np][1] = ti ? fix(ti, T.n / 2) : -1; poly[np][2] = ni ? fix(ni, N.n / 3) : -1;
                np++;
                while (*s && *s != ' ' && *s != '\t') s++;
            }
            for (int k = 1; k + 1 < np; ++k) {
                int tri[3] = {0, k, k + 1};
                for (int c = 0; c < 3; ++c) for (int j = 0; j < 3; ++j) lpush(&C, poly[tri[c]][j]);
            }
        }
    }
    fclose(f);
    size_t ncorner = C.n / 3;
    int has_t = T.n > 0, has_n = N.n > 0;
    for (size_t i = 0; i < ncorner; ++i) {
        if (C.d[3 * i] < 0 || C.d[3 * i] >= (long long)(P.n / 3)) { fprintf(stderr, "bad vertex index\n"); return 1; }
        if (has_t && (C.d[3 * i + 1] < 0 || C.d[3 * i + 1] >= (long long)(T.n / 2))) has_t = 0;
        if (has_n && (C.d[3 * i + 2] < 0 || C.d[3 * i + 2] >= (long long)(N.n / 3))) has_n = 0;
    }
    /* unique (v, vt, vn) -> render vertex */
    ck* keys = malloc(ncorner * sizeof(ck));
    for (size_t i = 0; i < ncorner; ++i) {
        long long v = C.d[3 * i], t = has_t ? C.d[3 * i + 1] : 0, n = has_n ? C.d[3 * i + 2] : 0;
        keys[i].key = (v << 42) ^ (t << 21) ^ n;  /* < 2M of each */
        keys[i].corner = (uint32_t)i;
    }
    qsort(keys, ncorner, sizeof(ck), ck_cmp);
    int na = (has_t ? 2 : 0) + (has_n ? 3 : 0);
    uint32_t* idx = malloc(ncorner * sizeof(uint32_t));
    float* V = malloc(ncorner * 3 * sizeof(float));
    float* A = malloc(ncorner * (na ? na : 1) * sizeof(float));
    size_t nv = 0;
    for (size_t i = 0; i < ncorner; ++i) {
        if (i == 0 || keys[i].key != keys[i - 1].key) {
            size_t c = keys[i].corner;
            memcpy(V + 3 * nv, P.d + 3 * C.d[3 * c], 12);
            int k = 0;
            if (has_t) { memcpy(A + nv * na, T.d + 2 * C.d[3 * c + 1], 8); k = 2; }
            if (has_n) memcpy(A + nv * na + k, N.d + 3 * C.d[3 * c + 2], 12);
            nv++;
        }
        idx[keys[i].corner] = (uint32_t)(nv - 1);
    }
    free(keys);
    if (!has_t) o.attr_seam_dims = 0;
    printf("%s: %zu triangles, %zu render vertices%s%s\n", argv[1], ncorner / 3, nv, has_t ? ", uv" : "", has_n ? ", normals" : "");

    double t0 = now();
    ms_context* ctx = ms_create(V, nv, na ? A : NULL, (size_t)na, idx, ncorner, &o);
    if (!ctx) { fprintf(stderr, "ms_create failed\n"); return 1; }
    float* Vo = malloc(nv * 3 * sizeof(float));
    float* Ao = malloc(nv * (na ? na : 1) * sizeof(float));
    uint32_t* out = malloc(ncorner * sizeof(uint32_t));
    uint32_t* remap = malloc(nv * sizeof(uint32_t));
    const char* r = ratios;
    while (*r) {
        double ratio = strtod(r, (char**)&r);
        if (*r == ',') r++;
        size_t n;
        if (threads != 1) {   /* each LOD from the source, multithreaded */
            n = ms_simplify_parallel(V, nv, na ? A : NULL, (size_t)na, idx, ncorner, (size_t)(ncorner / 3 * ratio) * 3, &o,
                                     threads, out, Vo, na ? Ao : NULL);
        } else {
            n = ms_run(ctx, (size_t)(ncorner / 3 * ratio) * 3, max_error);
            ms_get_indices(ctx, out);
            ms_get_vertices(ctx, Vo, na ? Ao : NULL);
        }
        double t1 = now();
        char path[1024];
        snprintf(path, sizeof path, "%s_%d.obj", argv[2], (int)(ratio * 100 + 0.5));
        FILE* w = fopen(path, "w");
        if (!w) { perror(path); return 1; }
        for (size_t i = 0; i < nv; ++i) remap[i] = UINT32_MAX;
        uint32_t used = 0;
        for (size_t i = 0; i < n; ++i) if (remap[out[i]] == UINT32_MAX) remap[out[i]] = used++;
        uint32_t* order = malloc((used ? used : 1) * sizeof(uint32_t));
        for (size_t i = 0; i < nv; ++i) if (remap[i] != UINT32_MAX) order[remap[i]] = (uint32_t)i;
        for (uint32_t i = 0; i < used; ++i) fprintf(w, "v %.7g %.7g %.7g\n", Vo[3 * order[i]], Vo[3 * order[i] + 1], Vo[3 * order[i] + 2]);
        if (has_t) for (uint32_t i = 0; i < used; ++i) fprintf(w, "vt %.7g %.7g\n", Ao[order[i] * na], Ao[order[i] * na + 1]);
        if (has_n) for (uint32_t i = 0; i < used; ++i) { const float* q = Ao + order[i] * na + (has_t ? 2 : 0); fprintf(w, "vn %.6g %.6g %.6g\n", q[0], q[1], q[2]); }
        for (size_t i = 0; i < n; i += 3) {
            fputc('f', w);
            for (int k = 0; k < 3; ++k) {
                uint32_t j = remap[out[i + k]] + 1;
                if (has_t && has_n) fprintf(w, " %u/%u/%u", j, j, j);
                else if (has_t) fprintf(w, " %u/%u", j, j);
                else if (has_n) fprintf(w, " %u//%u", j, j);
                else fprintf(w, " %u", j);
            }
            fputc('\n', w);
        }
        fclose(w); free(order);
        if (threads != 1) printf("  %s: %zu triangles, %u vertices, %.3f s cumulative\n", path, n / 3, used, t1 - t0);
        else printf("  %s: %zu triangles, %u vertices, error %.4f%% of diagonal, %.3f s cumulative\n",
                    path, n / 3, used, 100 * ms_last_error(ctx), t1 - t0);
    }
    ms_destroy(ctx);
    free(Vo); free(Ao); free(out); free(remap); free(idx); free(V); free(A);
    free(P.d); free(T.d); free(N.d); free(C.d);
    return 0;
}
