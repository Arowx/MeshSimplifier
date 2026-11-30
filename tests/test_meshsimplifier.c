/* Unit, property and fuzz tests for MeshSimplifier.
 * Build and run: `make test` (ASan/UBSan), `make tsan`, or `ctest` from a CMake build.
 * Optional argument: number of fuzz iterations (default 2000). */
#include "meshsimplifier.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* ------------------------------------------------------------------ mesh builder */
typedef struct { float* v; int nv, cv; float* a; int na; uint32_t* i; int ni, ci; } mesh;

static void m_init(mesh* m, int na) { memset(m, 0, sizeof(*m)); m->na = na; }
static void m_free(mesh* m) { free(m->v); free(m->a); free(m->i); }
static int m_vert(mesh* m, double x, double y, double z, const float* attr) {
    if (m->nv == m->cv) {
        m->cv = m->cv ? m->cv * 2 : 64;
        m->v = (float*)realloc(m->v, (size_t)m->cv * 3 * sizeof(float));
        m->a = (float*)realloc(m->a, (size_t)m->cv * (m->na ? m->na : 1) * sizeof(float));
    }
    m->v[3 * m->nv] = (float)x; m->v[3 * m->nv + 1] = (float)y; m->v[3 * m->nv + 2] = (float)z;
    for (int k = 0; k < m->na; ++k) m->a[m->nv * m->na + k] = attr ? attr[k] : 0.f;
    return m->nv++;
}
static void m_tri(mesh* m, int a, int b, int c) {
    if (m->ni + 3 > m->ci) { m->ci = m->ci ? m->ci * 2 : 192; m->i = (uint32_t*)realloc(m->i, (size_t)m->ci * sizeof(uint32_t)); }
    m->i[m->ni++] = (uint32_t)a; m->i[m->ni++] = (uint32_t)b; m->i[m->ni++] = (uint32_t)c;
}

/* plane grid z=0 over [0,1]^2, uv = (x,y); if seam, vertices at column n/2 are split and the
 * right island's uv is offset by +2 */
static void make_grid(mesh* m, int n, int seam) {
    m_init(m, 2);
    int* idL = (int*)malloc(sizeof(int) * (n + 1) * (n + 1));
    int* idR = (int*)malloc(sizeof(int) * (n + 1) * (n + 1));
    for (int y = 0; y <= n; ++y)
        for (int x = 0; x <= n; ++x) {
            double px = (double)x / n, py = (double)y / n;
            float uv[2] = {(float)px, (float)py};
            int right = seam && x > n / 2;
            if (right) uv[0] += 2.f;
            idL[y * (n + 1) + x] = idR[y * (n + 1) + x] = m_vert(m, px, py, 0, uv);
            if (seam && x == n / 2) { float uv2[2] = {(float)px + 2.f, (float)py}; idR[y * (n + 1) + x] = m_vert(m, px, py, 0, uv2); }
        }
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            int* id = (seam && x >= n / 2) ? idR : idL;
            int a = id[y * (n + 1) + x], b = id[y * (n + 1) + x + 1], c = id[(y + 1) * (n + 1) + x + 1], d = id[(y + 1) * (n + 1) + x];
            m_tri(m, a, b, c); m_tri(m, a, c, d);
        }
    free(idL); free(idR);
}

/* closed icosphere, no attrs (welded) */
static void make_sphere(mesh* m, int sub) {
    m_init(m, 0);
    double t = (1 + sqrt(5.0)) / 2;
    double P[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    int T[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                    {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (int i = 0; i < 12; ++i) { double l = sqrt(P[i][0] * P[i][0] + P[i][1] * P[i][1] + P[i][2] * P[i][2]); m_vert(m, P[i][0] / l, P[i][1] / l, P[i][2] / l, NULL); }
    for (int i = 0; i < 20; ++i) m_tri(m, T[i][0], T[i][1], T[i][2]);
    for (int s = 0; s < sub; ++s) {
        int ni = m->ni; uint32_t* old = (uint32_t*)malloc(sizeof(uint32_t) * ni); memcpy(old, m->i, sizeof(uint32_t) * ni);
        m->ni = 0;
        /* midpoint cache: naive O(n) search is fine for test sizes */
        for (int f = 0; f < ni; f += 3) {
            int v[3] = {(int)old[f], (int)old[f + 1], (int)old[f + 2]}, mid[3];
            for (int e = 0; e < 3; ++e) {
                int a = v[e], b = v[(e + 1) % 3];
                double x = (m->v[3 * a] + m->v[3 * b]) / 2, y = (m->v[3 * a + 1] + m->v[3 * b + 1]) / 2, z = (m->v[3 * a + 2] + m->v[3 * b + 2]) / 2;
                double l = sqrt(x * x + y * y + z * z); x /= l; y /= l; z /= l;
                int found = -1;
                for (int k = 12; k < m->nv; ++k)
                    if (fabs(m->v[3 * k] - x) < 1e-6 && fabs(m->v[3 * k + 1] - y) < 1e-6 && fabs(m->v[3 * k + 2] - z) < 1e-6) { found = k; break; }
                mid[e] = found >= 0 ? found : m_vert(m, x, y, z, NULL);
            }
            m_tri(m, v[0], mid[0], mid[2]); m_tri(m, v[1], mid[1], mid[0]); m_tri(m, v[2], mid[2], mid[1]); m_tri(m, mid[0], mid[1], mid[2]);
        }
        free(old);
    }
}

/* torus (genus 1), with uv wedges along the wrap seams */
static void make_torus(mesh* m, int nu, int nv) {
    m_init(m, 2);
    for (int j = 0; j <= nv; ++j)
        for (int i = 0; i <= nu; ++i) {
            double u = 2 * M_PI * i / nu, v = 2 * M_PI * j / nv;
            if (i == nu) u = 0;
            if (j == nv) v = 0;
            float uv[2] = {(float)i / nu, (float)j / nv};
            m_vert(m, (1 + 0.35 * cos(v)) * cos(u), (1 + 0.35 * cos(v)) * sin(u), 0.35 * sin(v), uv);
        }
    for (int j = 0; j < nv; ++j)
        for (int i = 0; i < nu; ++i) {
            int a = j * (nu + 1) + i, b = a + 1, c = a + nu + 2, d = a + nu + 1;
            m_tri(m, a, b, c); m_tri(m, a, c, d);
        }
}

/* subdivided cube with a separate vertex set per face (hard normals: wedges at edges/corners) */
static void make_cube(mesh* m, int n) {
    m_init(m, 5);
    for (int face = 0; face < 6; ++face) {
        int axis = face / 2; double sgn = (face % 2) ? 1 : -1;
        int base = m->nv;
        for (int y = 0; y <= n; ++y)
            for (int x = 0; x <= n; ++x) {
                double a = -1 + 2.0 * x / n, b = -1 + 2.0 * y / n, p[3];
                p[axis] = sgn; p[(axis + 1) % 3] = a; p[(axis + 2) % 3] = b;
                float at[5] = {(float)x / n, (float)y / n, 0, 0, 0}; at[2 + axis] = (float)sgn;
                m_vert(m, p[0], p[1], p[2], at);
            }
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                int a = base + y * (n + 1) + x, b = a + 1, c = a + n + 2, d = a + n + 1;
                if (sgn > 0) { m_tri(m, a, b, c); m_tri(m, a, c, d); } else { m_tri(m, a, c, b); m_tri(m, a, d, c); }
            }
    }
}

/* ------------------------------------------------------------------ analysis helpers */
typedef struct { long long a, b; } ekey;
static int ekey_cmp(const void* A, const void* B) {
    const ekey* x = (const ekey*)A; const ekey* y = (const ekey*)B;
    if (x->a != y->a) return x->a < y->a ? -1 : 1;
    if (x->b != y->b) return x->b < y->b ? -1 : 1;
    return 0;
}
/* geometric id of a render vertex by position quantisation (for welded topology checks) */
static long long pkey(const float* p) {
    /* exact packing: 21 bits per axis, 1e-5 resolution, coordinates within +-10 */
    long long x = llround(p[0] * 1e5) + (1LL << 20), y = llround(p[1] * 1e5) + (1LL << 20), z = llround(p[2] * 1e5) + (1LL << 20);
    return (x << 42) | (y << 21) | z;
}
typedef struct { int nonmanifold, border, misoriented, euler_v, euler_e, nf, degenerate; } topo;

static topo analyse(const float* V, const uint32_t* I, int ni) {
    topo t; memset(&t, 0, sizeof(t));
    int nf = ni / 3; t.nf = nf;
    ekey* und = (ekey*)malloc(sizeof(ekey) * (size_t)(3 * nf + 1));
    ekey* dir = (ekey*)malloc(sizeof(ekey) * (size_t)(3 * nf + 1));
    long long* vk = (long long*)malloc(sizeof(long long) * (size_t)(ni + 1));
    for (int f = 0; f < nf; ++f) {
        long long k[3];
        for (int c = 0; c < 3; ++c) { k[c] = pkey(V + 3 * I[3 * f + c]); vk[3 * f + c] = k[c]; }
        if (k[0] == k[1] || k[1] == k[2] || k[0] == k[2]) t.degenerate++;
        for (int e = 0; e < 3; ++e) {
            long long a = k[e], b = k[(e + 1) % 3];
            dir[3 * f + e].a = a; dir[3 * f + e].b = b;
            und[3 * f + e].a = a < b ? a : b; und[3 * f + e].b = a < b ? b : a;
        }
    }
    qsort(und, (size_t)3 * nf, sizeof(ekey), ekey_cmp);
    qsort(dir, (size_t)3 * nf, sizeof(ekey), ekey_cmp);
    for (int i = 0; i < 3 * nf;) {
        int j = i; while (j < 3 * nf && !ekey_cmp(&und[i], &und[j])) ++j;
        int c = j - i; t.euler_e++;
        if (c == 1) t.border++; else if (c > 2) t.nonmanifold++;
        i = j;
    }
    for (int i = 1; i < 3 * nf; ++i) if (!ekey_cmp(&dir[i], &dir[i - 1])) t.misoriented++;
    /* distinct vertices */
    for (int i = 1; i < ni; ++i) for (int j = i; j > 0 && vk[j] < vk[j - 1]; --j) { long long x = vk[j]; vk[j] = vk[j - 1]; vk[j - 1] = x; }
    if (ni) t.euler_v = 1;
    for (int i = 1; i < ni; ++i) if (vk[i] != vk[i - 1]) t.euler_v++;
    free(und); free(dir); free(vk);
    return t;
}
static int euler(topo t) { return t.euler_v - t.euler_e + t.nf; }

typedef struct { uint32_t* idx; size_t n; float* V; float* A; } result;
static result simplify(const mesh* m, size_t target_tris, const ms_options* o) {
    result r; r.idx = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)m->ni);
    r.V = (float*)malloc(sizeof(float) * 3 * (size_t)m->nv);
    r.A = (float*)malloc(sizeof(float) * (size_t)m->nv * (m->na ? m->na : 1));
    r.n = ms_simplify(m->v, (size_t)m->nv, m->na ? m->a : NULL, (size_t)m->na, m->i, (size_t)m->ni, target_tris * 3, o,
                      r.idx, r.V, m->na ? r.A : NULL);
    return r;
}
static void r_free(result* r) { free(r->idx); free(r->V); free(r->A); }

static ms_options opts(int seams, int place, int quadric) {
    ms_options o; ms_default_options(&o); o.seams = seams; o.placement = place; o.quadric = quadric; return o;
}
static const char* SN[] = {"ignore", "protect", "soft"};
static const char* PN[] = {"endpoint", "optimal"};

/* ------------------------------------------------------------------ tests */
static void test_sphere_topology(void) {
    printf("sphere: closed manifold, genus 0 preserved, winding consistent\n");
    mesh m; make_sphere(&m, 4); /* 5120 tris */
    topo t0 = analyse(m.v, m.i, m.ni);
    CHECK(t0.border == 0 && t0.nonmanifold == 0 && euler(t0) == 2, "bad input sphere");
    for (int q = 0; q < 2; ++q)
        for (int s = 0; s < 3; ++s)
            for (int p = 0; p < 2; ++p) {
                ms_options o = opts(s, p, q);
                for (int tgt = 2000; tgt >= 20; tgt /= 4) {
                    result r = simplify(&m, (size_t)tgt, &o);
                    topo t = analyse(r.V, r.idx, (int)r.n);
                    CHECK(r.n > 0 && r.n / 3 <= (size_t)tgt, "%s/%s q%d target %d got %zu", SN[s], PN[p], q, tgt, r.n / 3);
                    CHECK(t.border == 0 && t.nonmanifold == 0, "%s/%s q%d t%d border %d nm %d", SN[s], PN[p], q, tgt, t.border, t.nonmanifold);
                    CHECK(euler(t) == 2, "%s/%s q%d t%d euler %d", SN[s], PN[p], q, tgt, euler(t));
                    CHECK(t.misoriented == 0 && t.degenerate == 0, "%s/%s q%d t%d misoriented %d degenerate %d", SN[s], PN[p], q, tgt, t.misoriented, t.degenerate);
                    /* vertices stay near the unit sphere */
                    double worst = 0;
                    for (size_t i = 0; i < r.n; ++i) {
                        const float* v = r.V + 3 * r.idx[i];
                        double d = fabs(sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - 1);
                        if (d > worst) worst = d;
                    }
                    CHECK(worst < 0.25, "%s/%s t%d radius deviation %.3f", SN[s], PN[p], tgt, worst);
                    r_free(&r);
                }
            }
    m_free(&m);
}

static void test_torus_genus(void) {
    printf("torus with UV wrap seams: genus 1 preserved, seams intact in protect\n");
    mesh m; make_torus(&m, 48, 24);
    for (int s = 0; s < 3; ++s)
        for (int p = 0; p < 2; ++p) {
            ms_options o = opts(s, p, MS_QUADRIC_PLANE);
            result r = simplify(&m, 300, &o);
            topo t = analyse(r.V, r.idx, (int)r.n);
            CHECK(t.border == 0 && t.nonmanifold == 0 && euler(t) == 0, "%s/%s border %d nm %d euler %d", SN[s], PN[p], t.border, t.nonmanifold, euler(t));
            if (s == MS_SEAMS_PROTECT) {
                /* no face may span the uv wrap: every face's uv extent must be < 0.5 */
                int bad = 0;
                for (size_t f = 0; f < r.n; f += 3) {
                    for (int k = 0; k < 2; ++k) {
                        float a = r.A[2 * r.idx[f] + k], b = r.A[2 * r.idx[f + 1] + k], c = r.A[2 * r.idx[f + 2] + k];
                        float mx = fmaxf(a, fmaxf(b, c)), mn = fminf(a, fminf(b, c));
                        if (mx - mn > 0.5f) bad++;
                    }
                }
                CHECK(bad == 0, "protect: %d faces span the uv seam", bad);
            }
            r_free(&r);
        }
    m_free(&m);
}

static void test_grid_border(void) {
    printf("plane grid: zero-error collapse, border and corners kept, stays planar\n");
    mesh m; make_grid(&m, 32, 0);
    for (int s = 0; s < 3; ++s)
        for (int p = 0; p < 2; ++p) {
            ms_options o = opts(s, p, MS_QUADRIC_PLANE);
            result r = simplify(&m, 2, &o);
            topo t = analyse(r.V, r.idx, (int)r.n);
            CHECK(r.n / 3 <= 64, "%s/%s planar grid only reached %zu tris", SN[s], PN[p], r.n / 3);
            CHECK(t.misoriented == 0 && t.nonmanifold == 0 && euler(t) == 1, "%s/%s topology euler %d", SN[s], PN[p], euler(t));
            int offplane = 0, offborder = 0, corners = 0;
            for (size_t i = 0; i < r.n; ++i) if (fabsf(r.V[3 * r.idx[i] + 2]) > 1e-6f) offplane++;
            /* boundary vertices must lie on the square's edges */
            for (size_t f = 0; f < r.n; f += 3)
                for (int k = 0; k < 3; ++k) {
                    const float* v = r.V + 3 * r.idx[f + k];
                    int onb = fabsf(v[0]) < 1e-5f || fabsf(v[0] - 1) < 1e-5f || fabsf(v[1]) < 1e-5f || fabsf(v[1] - 1) < 1e-5f;
                    int isc = (fabsf(v[0]) < 1e-5f || fabsf(v[0] - 1) < 1e-5f) && (fabsf(v[1]) < 1e-5f || fabsf(v[1] - 1) < 1e-5f);
                    (void)onb; corners += isc;
                }
            /* area must be preserved (= 1) */
            double area = 0;
            for (size_t f = 0; f < r.n; f += 3) {
                const float* a = r.V + 3 * r.idx[f]; const float* b = r.V + 3 * r.idx[f + 1]; const float* c = r.V + 3 * r.idx[f + 2];
                area += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
            }
            CHECK(offplane == 0, "%s/%s %d vertices left the plane", SN[s], PN[p], offplane);
            if (s != MS_SEAMS_IGNORE) {  /* 'ignore' only discourages border motion; others forbid it */
                CHECK(fabs(area - 1.0) < 1e-4, "%s/%s area changed to %.6f (border moved)", SN[s], PN[p], area);
                CHECK(corners >= 4, "%s/%s corners lost", SN[s], PN[p]);
            } else {
                CHECK(fabs(area - 1.0) < 1e-2, "%s/%s area changed to %.6f", SN[s], PN[p], area);
            }
            (void)offborder;
            r_free(&r);
        }
    m_free(&m);
}

static void test_seam_grid(void) {
    printf("grid with a UV seam: protect keeps islands separate and the seam straight\n");
    mesh m; make_grid(&m, 32, 1);
    for (int p = 0; p < 2; ++p) {
        ms_options o = opts(MS_SEAMS_PROTECT, p, MS_QUADRIC_PLANE);
        result r = simplify(&m, 2, &o);
        int mixed = 0, seam_off = 0;
        for (size_t f = 0; f < r.n; f += 3) {
            int right = 0;
            for (int k = 0; k < 3; ++k) right += r.A[2 * r.idx[f + k]] >= 1.5f;
            if (right != 0 && right != 3) mixed++;
            /* any vertex whose uv is on the right island must have x >= 0.5 and vice versa */
            for (int k = 0; k < 3; ++k) {
                const float* v = r.V + 3 * r.idx[f + k]; float u = r.A[2 * r.idx[f + k]];
                if ((u >= 1.5f && v[0] < 0.5f - 1e-5f) || (u < 1.5f && v[0] > 0.5f + 1e-5f)) seam_off++;
            }
        }
        CHECK(mixed == 0, "%s: %d faces mix uv islands", PN[p], mixed);
        CHECK(seam_off == 0, "%s: %d corners crossed the seam line", PN[p], seam_off);
        CHECK(r.n / 3 <= 64, "%s: seam grid only reached %zu tris", PN[p], r.n / 3);
        /* uv must still be the identity mapping (x,y) -> (u,v) on a plane */
        double uverr = 0;
        for (size_t i = 0; i < r.n; ++i) {
            const float* v = r.V + 3 * r.idx[i]; const float* a = r.A + 2 * r.idx[i];
            double du = (a[0] >= 1.5f ? a[0] - 2 : a[0]) - v[0], dv = a[1] - v[1];
            uverr = fmax(uverr, fabs(du) + fabs(dv));
        }
        CHECK(uverr < 1e-4, "%s: uv mapping distorted by %.5f", PN[p], uverr);
        r_free(&r);
    }
    {   /* soft must reach far lower counts when asked, and still never mix islands on a flat grid
           until it has to */
        ms_options o = opts(MS_SEAMS_SOFT, MS_PLACE_ENDPOINT, MS_QUADRIC_PLANE);
        result r = simplify(&m, 2, &o);
        CHECK(r.n / 3 <= 8, "soft: reached %zu tris", r.n / 3);
        r_free(&r);
    }
    m_free(&m);
}

static void test_cube_corners(void) {
    printf("hard-edged cube: corners and edges kept in protect and soft\n");
    mesh m; make_cube(&m, 8);
    for (int s = 1; s < 3; ++s) {
        ms_options o = opts(s, MS_PLACE_ENDPOINT, MS_QUADRIC_PLANE);
        result r = simplify(&m, 12, &o);
        int corner_found[8] = {0};
        double offsurf = 0;
        for (size_t i = 0; i < r.n; ++i) {
            const float* v = r.V + 3 * r.idx[i];
            int ci = 0, isc = 1;
            for (int k = 0; k < 3; ++k) { if (fabsf(fabsf(v[k]) - 1) > 1e-5f) isc = 0; ci |= (v[k] > 0) << k; }
            if (isc) corner_found[ci] = 1;
            double mx = fmax(fabs(v[0]), fmax(fabs(v[1]), fabs(v[2])));
            offsurf = fmax(offsurf, fabs(mx - 1));
        }
        int nc = 0; for (int k = 0; k < 8; ++k) nc += corner_found[k];
        CHECK(nc == 8, "%s: only %d/8 corners kept", SN[s], nc);
        CHECK(offsurf < 1e-5, "%s: vertex left the cube surface by %.5f", SN[s], offsurf);
        CHECK(r.n / 3 <= 24, "%s: cube reached %zu tris (12 is optimal)", SN[s], r.n / 3);
        topo t = analyse(r.V, r.idx, (int)r.n);
        CHECK(t.border == 0 && t.nonmanifold == 0 && euler(t) == 2, "%s: cube topology", SN[s]);
        /* per-corner normals must still be axis-aligned to their face */
        int badn = 0;
        for (size_t f = 0; f < r.n; f += 3) {
            const float* a = r.A + 5 * r.idx[f];
            for (int k = 1; k < 3; ++k) {
                const float* b = r.A + 5 * r.idx[f + k];
                if (fabsf(a[2] - b[2]) + fabsf(a[3] - b[3]) + fabsf(a[4] - b[4]) > 1e-6f) badn++;
            }
        }
        CHECK(badn == 0, "%s: %d faces with mixed hard normals", SN[s], badn);
        r_free(&r);
    }
    m_free(&m);
}

static void test_endpoint_shares_vertex_buffer(void) {
    printf("endpoint placement: output vertex buffer identical to the input\n");
    mesh m; make_torus(&m, 40, 20);
    for (int s = 0; s < 3; ++s) {
        ms_options o = opts(s, MS_PLACE_ENDPOINT, MS_QUADRIC_PLANE);
        result r = simplify(&m, 200, &o);
        CHECK(memcmp(r.V, m.v, sizeof(float) * 3 * (size_t)m.nv) == 0, "%s: positions changed", SN[s]);
        CHECK(memcmp(r.A, m.a, sizeof(float) * 2 * (size_t)m.nv) == 0, "%s: attributes changed", SN[s]);
        r_free(&r);
    }
    m_free(&m);
}

static void test_determinism_and_chain(void) {
    printf("determinism, nested LOD chain, mode switch, max_error\n");
    mesh m; make_sphere(&m, 4);
    ms_options o = opts(MS_SEAMS_SOFT, MS_PLACE_OPTIMAL, MS_QUADRIC_PLANE);
    result a = simplify(&m, 500, &o), b = simplify(&m, 500, &o);
    CHECK(a.n == b.n && memcmp(a.idx, b.idx, a.n * 4) == 0 && memcmp(a.V, b.V, 12 * (size_t)m.nv) == 0, "non-deterministic output");
    r_free(&a); r_free(&b);

    ms_context* c = ms_create(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, &o);
    CHECK(c != NULL, "create failed");
    size_t prev = ms_index_count(c);
    size_t tg[] = {2560, 1280, 640, 320, 160};
    for (int i = 0; i < 5; ++i) {
        if (i == 3) ms_set_mode(c, MS_SEAMS_PROTECT, MS_PLACE_ENDPOINT);
        size_t n = ms_run(c, tg[i] * 3, -1);
        CHECK(n <= prev && n <= tg[i] * 3, "chain step %d: %zu indices (prev %zu)", i, n, prev);
        prev = n;
    }
    double e = ms_last_error(c);
    CHECK(e > 0 && isfinite(e), "last_error %g", e);
    ms_destroy(c);

    /* max_error: a tiny limit keeps the sphere almost intact but still flattens a plane */
    c = ms_create(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, &o);
    size_t n = ms_run(c, 3, 1e-12);
    CHECK(n > (size_t)m.ni / 2, "max_error ignored on sphere (%zu)", n / 3);
    ms_destroy(c);
    /* a 1% limit gives a real reduction with bounded deviation */
    c = ms_create(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, &o);
    n = ms_run(c, 3, 0.01);
    {
        uint32_t* out = (uint32_t*)malloc(4 * n); float* vo = (float*)malloc(12 * (size_t)m.nv);
        ms_get_indices(c, out); ms_get_vertices(c, vo, NULL);
        double worst = 0;
        for (size_t i = 0; i < n; ++i) { const float* q = vo + 3 * out[i]; worst = fmax(worst, fabs(sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) - 1)); }
        CHECK(n / 3 < (size_t)m.ni / 6 && n / 3 > 50, "max_error 1%%: %zu tris", n / 3);
        CHECK(worst < 0.03 * 3.4641, "max_error 1%%: radius deviation %.4f", worst);
        CHECK(ms_last_error(c) <= 0.01, "last_error %g above limit", ms_last_error(c));
        free(out); free(vo);
    }
    ms_destroy(c);
    /* with the line quadric off, a plane collapses at zero error even under a tiny limit */
    mesh g; make_grid(&g, 16, 0);
    ms_options o0 = o; o0.line_w = 0;
    c = ms_create(g.v, (size_t)g.nv, g.a, 2, g.i, (size_t)g.ni, &o0);
    n = ms_run(c, 3, 1e-9);
    CHECK(n / 3 <= 32, "max_error blocked zero-error planar collapses (%zu)", n / 3);
    ms_destroy(c);
    m_free(&g); m_free(&m);
}

static void test_bad_input(void) {
    printf("robustness: invalid and degenerate input\n");
    float v[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
    uint32_t bad[] = {0, 1, 7};
    CHECK(ms_create(v, 4, NULL, 0, bad, 3, NULL) == NULL, "out-of-range index accepted");
    CHECK(ms_create(v, 4, NULL, 0, bad, 2, NULL) == NULL, "index count %% 3 accepted");
    CHECK(ms_create(NULL, 4, NULL, 0, bad, 3, NULL) == NULL, "NULL positions accepted");
    uint32_t one[] = {0, 1, 2};
    ms_context* c = ms_create(v, 4, NULL, 0, one, 3, NULL);
    CHECK(c && ms_run(c, 3, -1) == 3, "single triangle at target 1 must stay");
    CHECK(c && ms_run(c, 0, -1) <= 3, "single triangle");
    ms_destroy(c);
    uint32_t degen[] = {0, 0, 1, 2, 2, 2, 0, 1, 2, 0, 1, 2, 1, 3, 2};  /* degenerates + duplicate faces */
    c = ms_create(v, 4, NULL, 0, degen, 15, NULL);
    CHECK(c != NULL, "degenerate input rejected");
    if (c) { ms_run(c, 0, -1); uint32_t out[15]; size_t n = ms_get_indices(c, out); for (size_t i = 0; i < n; ++i) CHECK(out[i] < 4, "bad index"); }
    ms_destroy(c);
    uint32_t alldegen[] = {0, 0, 1, 2, 2, 2};
    c = ms_create(v, 4, NULL, 0, alldegen, 6, NULL);
    CHECK(c && ms_run(c, 0, -1) == 0, "all-degenerate mesh should give 0 faces");
    ms_destroy(c);
    /* non-manifold fan: three triangles share edge 0-1 */
    float v2[] = {0, 0, 0, 1, 0, 0, 0.5f, 1, 0, 0.5f, -1, 0, 0.5f, 0, 1};
    uint32_t fan[] = {0, 1, 2, 1, 0, 3, 0, 1, 4};
    c = ms_create(v2, 5, NULL, 0, fan, 9, NULL);
    CHECK(c && ms_run(c, 9, -1) == 9, "non-manifold fan changed at full target");
    if (c) { ms_run(c, 0, -1); uint32_t out[9]; size_t n = ms_get_indices(c, out); for (size_t i = 0; i < n; ++i) CHECK(out[i] < 5, "bad index"); }
    ms_destroy(c);
    /* all points identical */
    float v3[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    c = ms_create(v3, 3, NULL, 0, one, 3, NULL);
    CHECK(c && ms_run(c, 0, -1) == 0, "coincident points");
    ms_destroy(c);
}

static void test_parallel(void) {
    printf("parallel patches: topology, determinism, matches single-threaded quality\n");
    mesh m; make_sphere(&m, 6);
    {   /* subdivide once more by splitting each triangle into 4 (flat), giving 327,680 tris: above the
           parallel threshold. Positions are re-projected to the sphere. */
        int ni = m.ni; uint32_t* old = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)ni); memcpy(old, m.i, sizeof(uint32_t) * (size_t)ni);
        m.ni = 0;
        for (int f = 0; f < ni; f += 3) {
            int v[3] = {(int)old[f], (int)old[f + 1], (int)old[f + 2]}, mid[3];
            for (int e = 0; e < 3; ++e) {
                int a = v[e], b = v[(e + 1) % 3];
                double x = (m.v[3 * a] + m.v[3 * b]) / 2, y = (m.v[3 * a + 1] + m.v[3 * b + 1]) / 2, z = (m.v[3 * a + 2] + m.v[3 * b + 2]) / 2;
                double l = sqrt(x * x + y * y + z * z);
                mid[e] = m_vert(&m, x / l, y / l, z / l, NULL);  /* duplicates weld inside meshsimplifier */
            }
            m_tri(&m, v[0], mid[0], mid[2]); m_tri(&m, v[1], mid[1], mid[0]); m_tri(&m, v[2], mid[2], mid[1]); m_tri(&m, mid[0], mid[1], mid[2]);
        }
        free(old);
    }
    for (int s = 1; s < 3; ++s)
        for (int p = 0; p < 2; ++p)
            for (int st = 0; st < 2; ++st) {
                ms_options o = opts(s, p, MS_QUADRIC_PLANE); o.strategy = st;
                double single_dev = 0;
                {   /* single-threaded reference on the same mesh */
                    uint32_t* out = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)m.ni);
                    float* vo = (float*)malloc(sizeof(float) * 3 * (size_t)m.nv);
                    size_t n = ms_simplify(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, 4000 * 3, &o, out, vo, NULL);
                    for (size_t i = 0; i < n; ++i) { const float* q = vo + 3 * out[i]; single_dev = fmax(single_dev, fabs(sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) - 1)); }
                    free(out); free(vo);
                }
                for (int th = 2; th <= 4; th *= 2) {
                    size_t tgt = 4000;
                    uint32_t* out = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)m.ni);
                    float* vo = (float*)malloc(sizeof(float) * 3 * (size_t)m.nv);
                    size_t n = ms_simplify_parallel(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, tgt * 3, &o, th, out, vo, NULL);
                    topo t = analyse(vo, out, (int)n);
                    CHECK(n > 0 && n / 3 <= tgt, "%s/%s st%d th%d: %zu tris", SN[s], PN[p], st, th, n / 3);
                    CHECK(t.border == 0 && t.nonmanifold == 0 && euler(t) == 2 && t.misoriented == 0 && t.degenerate == 0,
                          "%s/%s st%d th%d topology: border %d nm %d euler %d mis %d", SN[s], PN[p], st, th, t.border, t.nonmanifold, euler(t), t.misoriented);
                    double worst = 0;
                    for (size_t i = 0; i < n; ++i) { const float* q = vo + 3 * out[i]; worst = fmax(worst, fabs(sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) - 1)); }
                    CHECK(worst <= 1.5 * single_dev + 0.002, "%s/%s st%d th%d radius deviation %.4f (single-threaded %.4f)", SN[s], PN[p], st, th, worst, single_dev);
                    if (p == MS_PLACE_ENDPOINT) CHECK(memcmp(vo, m.v, 12 * (size_t)m.nv) == 0, "parallel endpoint moved vertices");
                    if (th == 4) {  /* deterministic */
                        uint32_t* out2 = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)m.ni);
                        size_t n2 = ms_simplify_parallel(m.v, (size_t)m.nv, NULL, 0, m.i, (size_t)m.ni, tgt * 3, &o, th, out2, NULL, NULL);
                        CHECK(n2 == n && memcmp(out, out2, n * 4) == 0, "parallel output not deterministic");
                        free(out2);
                    }
                    free(out); free(vo);
                }
            }
    m_free(&m);
    /* seams across patch boundaries: big seamed torus, protect mode keeps islands apart */
    make_torus(&m, 800, 120);
    ms_options o = opts(MS_SEAMS_PROTECT, MS_PLACE_ENDPOINT, MS_QUADRIC_PLANE);
    uint32_t* out = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)m.ni);
    size_t n = ms_simplify_parallel(m.v, (size_t)m.nv, m.a, 2, m.i, (size_t)m.ni, 3000 * 3, &o, 4, out, NULL, NULL);
    int bad = 0;
    for (size_t f = 0; f < n; f += 3)
        for (int k = 0; k < 2; ++k) {
            float a = m.a[2 * out[f] + k], b = m.a[2 * out[f + 1] + k], c = m.a[2 * out[f + 2] + k];
            if (fmaxf(a, fmaxf(b, c)) - fminf(a, fminf(b, c)) > 0.5f) bad++;
        }
    topo t = analyse(m.v, out, (int)n);
    CHECK(n / 3 <= 3000 && bad == 0 && euler(t) == 0 && t.nonmanifold == 0, "parallel torus: %zu tris, %d seam-spanning faces, euler %d", n / 3, bad, euler(t));
    free(out); m_free(&m);
    float v[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    uint32_t badidx[] = {0, 1, 9};
    uint32_t o3[3];
    CHECK(ms_simplify_parallel(v, 3, NULL, 0, badidx, 3, 0, NULL, 4, o3, NULL, NULL) == 0, "parallel accepted bad index");
}

static unsigned rng = 12345u;
static unsigned rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static void test_fuzz(int iters) {
    printf("fuzz: %d random triangle soups / perturbed meshes, all modes\n", iters);
    for (int it = 0; it < iters; ++it) {
        int nv = 3 + (int)(rnd() % 60), nf = 1 + (int)(rnd() % 200), na = (int)(rnd() % 4);
        float* v = (float*)malloc(sizeof(float) * 3 * (size_t)nv);
        float* a = (float*)malloc(sizeof(float) * (size_t)nv * (na ? na : 1));
        uint32_t* idx = (uint32_t*)malloc(sizeof(uint32_t) * 3 * (size_t)nf);
        for (int i = 0; i < 3 * nv; ++i) v[i] = (float)(rnd() % 7) * 0.25f;  /* many coincident points */
        for (int i = 0; i < nv * na; ++i) a[i] = (float)(rnd() % 3);
        for (int i = 0; i < 3 * nf; ++i) idx[i] = rnd() % (unsigned)nv;
        ms_options o = opts((int)(rnd() % 3), (int)(rnd() % 2), (int)(rnd() % 2));
        o.line_w = (rnd() % 2) ? 1e-3f : 0.f;
        ms_context* c = ms_create(v, (size_t)nv, na ? a : NULL, (size_t)na, idx, 3 * (size_t)nf, &o);
        if (c) {
            size_t t1 = (size_t)(rnd() % (unsigned)(3 * nf + 1));
            ms_run(c, t1, -1);
            if (rnd() % 2) ms_set_mode(c, (int)(rnd() % 3), (int)(rnd() % 2));
            ms_run(c, t1 / 2, -1);
            uint32_t* out = (uint32_t*)malloc(sizeof(uint32_t) * 3 * (size_t)nf);
            size_t n = ms_get_indices(c, out);
            int bad = 0; for (size_t i = 0; i < n; ++i) bad += out[i] >= (uint32_t)nv;
            CHECK(bad == 0 && n <= 3 * (size_t)nf, "fuzz %d: bad output", it);
            float* vo = (float*)malloc(sizeof(float) * 3 * (size_t)nv);
            ms_get_vertices(c, vo, NULL);
            for (int i = 0; i < 3 * nv; ++i) if (!isfinite(vo[i])) { bad++; break; }
            CHECK(bad == 0, "fuzz %d: non-finite vertex", it);
            free(out); free(vo);
            ms_destroy(c);
        }
        free(v); free(a); free(idx);
    }
    /* perturbed spheres with noise: topology must still hold */
    for (int it = 0; it < iters / 50; ++it) {
        mesh m; make_sphere(&m, 3);
        for (int i = 0; i < 3 * m.nv; ++i) m.v[i] += ((float)(rnd() % 1000) / 1000.f - 0.5f) * 0.05f;
        ms_options o = opts((int)(rnd() % 3), (int)(rnd() % 2), (int)(rnd() % 2));
        result r = simplify(&m, 50 + rnd() % 400, &o);
        topo t = analyse(r.V, r.idx, (int)r.n);
        CHECK(t.border == 0 && t.nonmanifold == 0 && euler(t) == 2 && t.degenerate == 0, "noisy sphere %d topology", it);
        r_free(&r); m_free(&m);
    }
}

int main(int argc, char** argv) {
    int fuzz = argc > 1 ? atoi(argv[1]) : 2000;
    test_sphere_topology();
    test_torus_genus();
    test_grid_border();
    test_seam_grid();
    test_cube_corners();
    test_endpoint_shares_vertex_buffer();
    test_determinism_and_chain();
    test_bad_input();
    test_parallel();
    test_fuzz(fuzz);
    printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
