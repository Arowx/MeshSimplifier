#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE   /* full macOS API: _POSIX_C_SOURCE alone hides _SC_NPROCESSORS_ONLN */
#endif
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
/* MeshSimplifier — C99 implementation. See include/meshsimplifier.h.
 *
 * Data layout (v2): vertex->face adjacency lives in one shared pool; each entry packs the face
 * id with the vertex's corner slot in that face, (f << 2) | k, so a vertex's wedge in a face is
 * read directly (W[3f+k]) instead of being searched for. Lists grow by relocating to the end of
 * the pool; the pool is compacted when more than half of it is dead space. */
#include "meshsimplifier.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ small vectors */
typedef struct { int* d; int n, cap; } ivec;

static int iv_push(ivec* v, int x) {
    if (v->n == v->cap) {
        int nc = v->cap ? v->cap * 2 : 16;
        int* nd = (int*)realloc(v->d, (size_t)nc * sizeof(int));
        if (!nd) return 0;
        v->d = nd; v->cap = nc;
    }
    v->d[v->n++] = x;
    return 1;
}

/* ------------------------------------------------------------------ quadric (sym 4x4) */
/* layout: 0 a00 1 a01 2 a02 3 a03 4 a11 5 a12 6 a13 7 a22 8 a23 9 a33 */
typedef struct { double q[10]; } quad;

static void q_plane(quad* Q, double a, double b, double c, double d, double w) {
    Q->q[0] = w * a * a; Q->q[1] = w * a * b; Q->q[2] = w * a * c; Q->q[3] = w * a * d;
    Q->q[4] = w * b * b; Q->q[5] = w * b * c; Q->q[6] = w * b * d;
    Q->q[7] = w * c * c; Q->q[8] = w * c * d; Q->q[9] = w * d * d;
}
static void q_add(quad* A, const quad* B) { for (int i = 0; i < 10; ++i) A->q[i] += B->q[i]; }
static void q_addw(quad* A, const quad* B, double w) { for (int i = 0; i < 10; ++i) A->q[i] += w * B->q[i]; }
static double q_eval(const quad* Q, const double* p) {
    const double* q = Q->q;
    double x = p[0], y = p[1], z = p[2];
    return q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x
         + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y
         + q[7] * z * z + 2 * q[8] * z + q[9];
}
static int q_solve(const quad* Q, double* out) {
    const double* q = Q->q;
    double a = q[0], b = q[1], c = q[2], d = q[4], e = q[5], f = q[7];
    double r0 = -q[3], r1 = -q[6], r2 = -q[8];
    double det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
    double tr = a + d + f;
    if (!(fabs(det) > 1e-12 * (tr * tr * tr + 1e-300))) return 0;
    double i00 = d * f - e * e, i01 = c * e - b * f, i02 = b * e - c * d;
    double i11 = a * f - c * c, i12 = b * c - a * e, i22 = a * d - b * b;
    out[0] = (i00 * r0 + i01 * r1 + i02 * r2) / det;
    out[1] = (i01 * r0 + i11 * r1 + i12 * r2) / det;
    out[2] = (i02 * r0 + i12 * r1 + i22 * r2) / det;
    return 1;
}

/* ------------------------------------------------------------------ vec helpers */
static void v_sub(const double* a, const double* b, double* o) { o[0] = a[0] - b[0]; o[1] = a[1] - b[1]; o[2] = a[2] - b[2]; }
static void v_cross(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static double v_dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static double v_len(const double* a) { return sqrt(v_dot(a, a)); }
static void tri_normal(const double* a, const double* b, const double* c, double* n) {
    double e1[3], e2[3]; v_sub(b, a, e1); v_sub(c, a, e2); v_cross(e1, e2, n);
}

/* ------------------------------------------------------------------ heap */
/* Candidate payloads live in a pool with a free list; the heap holds 16-byte nodes
 * (cost, insertion counter for deterministic tie-breaks, pool slot) so sifting stays cheap. */
typedef struct {
    double cost, geo, p[3];   /* cost = geo + soft-seam penalty; geo = quadric error */
    int keep, rem;
    unsigned vk, vr;
} hentry;
typedef struct { double cost; uint32_t ctr, slot; } hnode;
typedef struct {
    hnode* d; size_t n, cap;
    hentry* pool; uint32_t* freel; size_t pn, pcap, fn;
    uint32_t ctr;
} heap;

static int n_less(const hnode* a, const hnode* b) {
    return a->cost < b->cost || (a->cost == b->cost && a->ctr < b->ctr);
}
static int h_push(heap* h, const hentry* e) {
    uint32_t slot;
    if (h->fn) slot = h->freel[--h->fn];
    else {
        if (h->pn == h->pcap) {
            size_t nc = h->pcap ? h->pcap * 2 : 1024;
            hentry* np_ = (hentry*)realloc(h->pool, nc * sizeof(hentry));
            if (np_) h->pool = np_;
            uint32_t* nf = (uint32_t*)realloc(h->freel, nc * sizeof(uint32_t));
            if (nf) h->freel = nf;
            if (!np_ || !nf) return 0;
            h->pcap = nc;
        }
        slot = (uint32_t)h->pn++;
    }
    h->pool[slot] = *e;
    if (h->n == h->cap) {
        size_t nc = h->cap ? h->cap * 2 : 1024;
        hnode* nd = (hnode*)realloc(h->d, nc * sizeof(hnode));
        if (!nd) return 0;
        h->d = nd; h->cap = nc;
    }
    hnode x; x.cost = e->cost; x.ctr = h->ctr++; x.slot = slot;
    size_t i = h->n++;               /* 4-ary heap: shallower, children share a cache line */
    while (i > 0) {
        size_t p = (i - 1) / 4;
        if (!n_less(&x, &h->d[p])) break;
        h->d[i] = h->d[p]; i = p;
    }
    h->d[i] = x;
    return 1;
}
static void h_pop(heap* h, hentry* out) {
    uint32_t slot = h->d[0].slot;
    *out = h->pool[slot];
    h->freel[h->fn++] = slot;
    hnode last = h->d[--h->n];
    size_t i = 0, n = h->n;
    if (n == 0) return;
    for (;;) {
        size_t l = 4 * i + 1, m = l;
        if (l >= n) break;
        size_t end = l + 4 < n ? l + 4 : n;
        for (size_t j = l + 1; j < end; ++j) if (n_less(&h->d[j], &h->d[m])) m = j;
        if (!n_less(&h->d[m], &last)) break;
        h->d[i] = h->d[m]; i = m;
    }
    h->d[i] = last;
}
static void h_clear(heap* h) { h->n = 0; h->pn = 0; h->fn = 0; h->ctr = 0; }

/* ------------------------------------------------------------------ context */
struct ms_context {
    ms_options o;
    size_t nv;            /* render vertices */
    int na;               /* attr floats per vertex */
    float* attrs;         /* working copy, nv*na (may be NULL) */
    int* wpid;            /* render vertex -> geometric vertex */
    int np;               /* geometric vertices */
    double* P;            /* np*3 */
    quad* Q;              /* np: full quadric (base + border/seam constraint planes) */
    quad* Qb;             /* np: base quadric (faces + line terms), transferable between contexts */
    double* qa;           /* np: total face area folded into Q (for distance-normalised error) */
    /* adjacency pool: entries (f << 2) | corner slot */
    int* adj; size_t adj_n, adj_cap, adj_live;
    int* aoff; int* an; int* acap;
    unsigned* ver;
    unsigned char* valive;
    unsigned char* vborder;   /* cached: vertex touches an open/non-manifold edge */
    unsigned char* vmulti;    /* cached: vertex has more than one wedge */
    unsigned char* vlock;     /* vertex may not be removed or moved */
    int nf_total, nf;     /* faces allocated / alive */
    int* F;               /* nf_total*3 geometric */
    int* W;               /* nf_total*3 wedges (render idx) */
    unsigned char* falive;
    heap h;
    double diag, max_cost;
    /* scratch */
    int* mark; int stamp;     /* per geometric vertex */
    int* mark2; int stamp2;
    int* cnt;                 /* per geometric vertex counter */
    ivec s_ring, s_nb, s_tmp, s_ef, s_mapv, s_mapu, s_w;
    int oom;
};

#define AF(e) ((e) >> 2)
#define AK(e) ((e) & 3)
#define ADJ(c, v, i) ((c)->adj[(c)->aoff[v] + (i)])

static void next_stamp(ms_context* c) {
    if (++c->stamp == 0x7fffffff) { memset(c->mark, 0, (size_t)c->np * sizeof(int)); c->stamp = 1; }
}
static void next_stamp2(ms_context* c) {
    if (++c->stamp2 == 0x7fffffff) { memset(c->mark2, 0, (size_t)c->np * sizeof(int)); c->stamp2 = 1; }
}

/* ---- adjacency pool */
static int adj_compact(ms_context* c, size_t need) {
    size_t cap = c->adj_live + 4 * (size_t)c->np + need + 1024;
    int* nd = (int*)malloc(cap * sizeof(int));
    if (!nd) return 0;
    size_t o = 0;
    for (int v = 0; v < c->np; ++v) {
        int n = c->an[v], cp = n + 4;
        memcpy(nd + o, c->adj + c->aoff[v], (size_t)n * sizeof(int));
        c->aoff[v] = (int)o; c->acap[v] = cp; o += (size_t)cp;
    }
    free(c->adj);
    c->adj = nd; c->adj_n = o; c->adj_cap = cap;
    return 1;
}
static int adj_push(ms_context* c, int v, int e) {
    if (c->an[v] == c->acap[v]) {
        int nc = c->acap[v] ? c->acap[v] * 2 : 8;
        if (c->adj_n + (size_t)nc > c->adj_cap) {
            if (c->adj_n > 2 * c->adj_live + 4096) {
                if (!adj_compact(c, (size_t)nc)) return 0;
                if (c->an[v] < c->acap[v]) goto store;
            }
            if (c->adj_n + (size_t)nc > c->adj_cap) {
                size_t cap = (c->adj_cap + (size_t)nc) * 2;
                int* nd = (int*)realloc(c->adj, cap * sizeof(int));
                if (!nd) return 0;
                c->adj = nd; c->adj_cap = cap;
            }
        }
        memcpy(c->adj + c->adj_n, c->adj + c->aoff[v], (size_t)c->an[v] * sizeof(int));
        c->aoff[v] = (int)c->adj_n; c->acap[v] = nc; c->adj_n += (size_t)nc;
    }
store:
    c->adj[c->aoff[v] + c->an[v]++] = e;
    c->adj_live++;
    return 1;
}
static void adj_remove_face(ms_context* c, int v, int f) {
    int* L = c->adj + c->aoff[v];
    for (int i = 0; i < c->an[v]; ++i)
        if (AF(L[i]) == f) { L[i] = L[--c->an[v]]; c->adj_live--; return; }
}

static int face_slot(const ms_context* c, int f, int v) {
    const int* t = c->F + 3 * f;
    return t[0] == v ? 0 : (t[1] == v ? 1 : (t[2] == v ? 2 : -1));
}

/* faces containing both a and b -> s_ef as entries (f << 2) | slot-of-a; slot of b via face_slot */
static void edge_faces(ms_context* c, int a, int b) {
    c->s_ef.n = 0;
    const int* L = c->adj + c->aoff[a];
    for (int i = 0; i < c->an[a]; ++i) {
        const int* t = c->F + 3 * AF(L[i]);
        if (t[0] == b || t[1] == b || t[2] == b) c->oom |= !iv_push(&c->s_ef, L[i]);
    }
}

/* distinct neighbours of v into out; uses mark (stamp) and cnt (faces shared) */
static void gather_neighbors(ms_context* c, int v, ivec* out) {
    out->n = 0;
    next_stamp(c);
    const int* L = c->adj + c->aoff[v];
    for (int i = 0; i < c->an[v]; ++i) {
        const int* t = c->F + 3 * AF(L[i]);
        int k = AK(L[i]);
        int w1 = t[(k + 1) % 3], w2 = t[(k + 2) % 3];
        if (c->mark[w1] != c->stamp) { c->mark[w1] = c->stamp; c->cnt[w1] = 0; c->oom |= !iv_push(out, w1); }
        c->cnt[w1]++;
        if (c->mark[w2] != c->stamp) { c->mark[w2] = c->stamp; c->cnt[w2] = 0; c->oom |= !iv_push(out, w2); }
        c->cnt[w2]++;
    }
}

static int is_border_raw(ms_context* c, int v) {
    gather_neighbors(c, v, &c->s_tmp);
    for (int i = 0; i < c->s_tmp.n; ++i)
        if (c->cnt[c->s_tmp.d[i]] == 1) return 1;
    return 0;
}

static int num_wedges_raw(const ms_context* c, int v) {
    const int* L = c->adj + c->aoff[v];
    if (c->an[v] == 0) return 0;
    int w0 = c->W[3 * AF(L[0]) + AK(L[0])];
    for (int i = 1; i < c->an[v]; ++i)
        if (c->W[3 * AF(L[i]) + AK(L[i])] != w0) return 2;
    return 1;
}

static int is_border(const ms_context* c, int v) { return c->vborder[v]; }
static int num_wedges(const ms_context* c, int v) { return c->vmulti[v] ? 2 : 1; }
static void update_flags(ms_context* c, int v) {
    c->vborder[v] = (unsigned char)is_border_raw(c, v);
    c->vmulti[v] = (unsigned char)(num_wedges_raw(c, v) > 1);
}

/* edge kind: 0 interior, 1 border/non-manifold, 2 attribute seam */
static int edge_kind(ms_context* c, int a, int b) {
    edge_faces(c, a, b);
    if (c->s_ef.n != 2) return 1;
    int e1 = c->s_ef.d[0], e2 = c->s_ef.d[1];
    int f1 = AF(e1), f2 = AF(e2);
    if (c->W[3 * f1 + AK(e1)] != c->W[3 * f2 + AK(e2)]) return 2;
    if (c->W[3 * f1 + face_slot(c, f1, b)] != c->W[3 * f2 + face_slot(c, f2, b)]) return 2;
    return 0;
}

static int map_find(const ivec* keys, int k) {
    for (int i = 0; i < keys->n; ++i) if (keys->d[i] == k) return i;
    return -1;
}
/* wedge map v->u into s_mapv/s_mapu. returns 1 if clean (every v wedge mapped, no conflict) */
static int wedge_map(ms_context* c, int v, int u) {
    int ok = 1;
    c->s_mapv.n = c->s_mapu.n = 0;
    edge_faces(c, v, u);
    for (int i = 0; i < c->s_ef.n; ++i) {
        int f = AF(c->s_ef.d[i]);
        int wv = c->W[3 * f + AK(c->s_ef.d[i])], wu = c->W[3 * f + face_slot(c, f, u)];
        int j = map_find(&c->s_mapv, wv);
        if (j >= 0) { if (c->s_mapu.d[j] != wu) ok = 0; }
        else { c->oom |= !iv_push(&c->s_mapv, wv); c->oom |= !iv_push(&c->s_mapu, wu); }
    }
    const int* L = c->adj + c->aoff[v];
    for (int i = 0; i < c->an[v]; ++i)
        if (map_find(&c->s_mapv, c->W[3 * AF(L[i]) + AK(L[i])]) < 0) { ok = 0; break; }
    return ok;
}

static double attr_d2(const ms_context* c, int a, int b) {
    int dims = c->o.attr_seam_dims > 0 && c->o.attr_seam_dims < c->na ? c->o.attr_seam_dims : c->na;
    const float* x = c->attrs + (size_t)a * c->na;
    const float* y = c->attrs + (size_t)b * c->na;
    double s = 0;
    for (int i = 0; i < dims; ++i) { double d = (double)x[i] - y[i]; s += d * d; }
    return s;
}

/* soft-seam penalty; with need_map also fills s_mapv/s_mapu (nearest-wedge fallback) */
static double seam_penalty(ms_context* c, int v, int u, int need_map) {
    c->s_mapv.n = c->s_mapu.n = 0;
    if (!need_map && !c->vmulti[v] && !c->vmulti[u]) return 0.0;  /* single wedges: clean map */
    if (!c->attrs) { wedge_map(c, v, u); return 0.0; }
    double pen = 0.0;
    int have_uw = 0;
    edge_faces(c, v, u);
    for (int i = 0; i < c->s_ef.n; ++i) {
        int f = AF(c->s_ef.d[i]);
        int wv = c->W[3 * f + AK(c->s_ef.d[i])], wu = c->W[3 * f + face_slot(c, f, u)];
        int j = map_find(&c->s_mapv, wv);
        if (j >= 0) { if (c->s_mapu.d[j] != wu) pen += attr_d2(c, c->s_mapu.d[j], wu); }
        else { c->oom |= !iv_push(&c->s_mapv, wv); c->oom |= !iv_push(&c->s_mapu, wu); }
    }
    const int* L = c->adj + c->aoff[v];
    for (int i = 0; i < c->an[v]; ++i) {
        int wv = c->W[3 * AF(L[i]) + AK(L[i])];
        if (map_find(&c->s_mapv, wv) >= 0) continue;
        if (!have_uw) {  /* wedges of u, gathered only when a seam is actually crossed */
            have_uw = 1;
            c->s_w.n = 0;
            const int* Lu = c->adj + c->aoff[u];
            for (int j = 0; j < c->an[u]; ++j) {
                int w = c->W[3 * AF(Lu[j]) + AK(Lu[j])];
                if (map_find(&c->s_w, w) < 0) c->oom |= !iv_push(&c->s_w, w);
            }
        }
        double best = 1e300; int bw = c->s_w.n ? c->s_w.d[0] : wv;
        for (int j = 0; j < c->s_w.n; ++j) {
            double d = attr_d2(c, wv, c->s_w.d[j]);
            if (d < best) { best = d; bw = c->s_w.d[j]; }
        }
        c->oom |= !iv_push(&c->s_mapv, wv); c->oom |= !iv_push(&c->s_mapu, bw);
        if (best < 1e300) pen += best;
    }
    if (pen == 0.0) return 0.0;
    double ring = 0.0;  /* one-ring area of v, only needed when a seam is crossed */
    for (int i = 0; i < c->an[v]; ++i) {
        const int* t = c->F + 3 * AF(L[i]); double n[3];
        tri_normal(c->P + 3 * t[0], c->P + 3 * t[1], c->P + 3 * t[2], n);
        ring += 0.5 * v_len(n);
    }
    return c->o.attr_w * pen * ring * c->diag * c->diag;
}

static int allowed(ms_context* c, int v, int u) {
    if (c->vlock && c->vlock[v]) return 0;
    if (c->o.seams == MS_SEAMS_IGNORE) return 1;
    if (is_border(c, v)) { edge_faces(c, v, u); if (c->s_ef.n != 1) return 0; }
    if (c->o.seams == MS_SEAMS_SOFT) return 1;
    return wedge_map(c, v, u);
}

static int plan(ms_context* c, int a, int b, hentry* e) {
    quad Q = c->Q[a]; q_add(&Q, &c->Q[b]);
    const double* pa = c->P + 3 * a; const double* pb = c->P + 3 * b;
    int free_ = 0;
    if (c->o.placement == MS_PLACE_OPTIMAL && !(c->vlock && (c->vlock[a] || c->vlock[b]))) {
        if (c->o.seams == MS_SEAMS_IGNORE) free_ = 1;
        else free_ = num_wedges(c, a) == 1 && num_wedges(c, b) == 1 && !is_border(c, a) && !is_border(c, b);
    }
    if (free_) {
        double cand[4][3]; int nc = 3;
        memcpy(cand[0], pa, sizeof(double) * 3); memcpy(cand[1], pb, sizeof(double) * 3);
        for (int k = 0; k < 3; ++k) cand[2][k] = 0.5 * (pa[k] + pb[k]);
        if (q_solve(&Q, cand[3])) nc = 4;
        double best = 0; int bi = -1;
        for (int i = 0; i < nc; ++i) {
            double err = q_eval(&Q, cand[i]);
            if (bi < 0 || err < best) { best = err; bi = i; }
        }
        e->cost = e->geo = best > 0 ? best : 0; e->keep = a; e->rem = b;
        memcpy(e->p, cand[bi], sizeof(double) * 3);
        return 1;
    }
    int found = 0;
    for (int dir = 0; dir < 2; ++dir) {
        int keep = dir ? b : a, rem = dir ? a : b;
        if (!allowed(c, rem, keep)) continue;
        double geo = q_eval(&Q, c->P + 3 * keep), err = geo;
        if (found && err >= e->cost) continue;  /* penalty >= 0 cannot help */
        if (c->o.seams == MS_SEAMS_SOFT) err += seam_penalty(c, rem, keep, 0);
        if (!found || err < e->cost) {
            found = 1; e->cost = err; e->geo = geo > 0 ? geo : 0; e->keep = keep; e->rem = rem;
            memcpy(e->p, c->P + 3 * keep, sizeof(double) * 3);
        }
    }
    if (found && e->cost < 0) e->cost = 0;
    return found;
}

static void push_edge(ms_context* c, int a, int b) {
    hentry e;
    if (!plan(c, a, b, &e)) return;
    e.vk = c->ver[e.keep]; e.vr = c->ver[e.rem];
    c->oom |= !h_push(&c->h, &e);
}

static int valid(ms_context* c, int u, int v, const double* p) {
    edge_faces(c, u, v);
    int nef = c->s_ef.n;
    if (nef == 0 || nef > 2) return 0;
    int ef0 = AF(c->s_ef.d[0]), ef1 = nef > 1 ? AF(c->s_ef.d[1]) : -1;
    /* opposite vertices of the edge faces (at most 2) */
    int opp[2] = {-1, -1}, nopp = 0;
    for (int i = 0; i < nef; ++i) {
        const int* t = c->F + 3 * AF(c->s_ef.d[i]);
        for (int k = 0; k < 3; ++k)
            if (t[k] != u && t[k] != v && t[k] != opp[0]) { if (nopp < 2) opp[nopp] = t[k]; nopp++; }
    }
    if (nopp > 2) return 0;
    if (nef == 2 && is_border(c, u) && is_border(c, v)) return 0;
    if (c->o.seams != MS_SEAMS_IGNORE && !allowed(c, v, u)) return 0;
    /* link condition: N(u) ∩ N(v) == opp. mark N(u), then walk N(v) once */
    next_stamp(c);
    {
        const int* L = c->adj + c->aoff[u];
        for (int i = 0; i < c->an[u]; ++i) {
            const int* t = c->F + 3 * AF(L[i]);
            for (int k = 0; k < 3; ++k) c->mark[t[k]] = c->stamp;
        }
    }
    next_stamp2(c);
    int common = 0;
    {
        const int* L = c->adj + c->aoff[v];
        for (int i = 0; i < c->an[v]; ++i) {
            const int* t = c->F + 3 * AF(L[i]);
            for (int k = 0; k < 3; ++k) {
                int w = t[k];
                if (w == u || w == v || c->mark2[w] == c->stamp2) continue;
                c->mark2[w] = c->stamp2;
                if (c->mark[w] == c->stamp) {
                    if (w != opp[0] && w != opp[1]) return 0;
                    common++;
                }
            }
        }
    }
    if (common != nopp) return 0;
    /* flip / degeneracy */
    double eps = 1e-14 * c->diag * c->diag;
    for (int pass = 0; pass < 2; ++pass) {
        int x = pass ? v : u;
        for (int i = 0; i < c->an[x]; ++i) {
            int f = AF(ADJ(c, x, i));
            if (f == ef0 || f == ef1) continue;
            const int* t = c->F + 3 * f;
            const double* o[3]; const double* nw[3];
            for (int k = 0; k < 3; ++k) {
                o[k] = c->P + 3 * t[k];
                nw[k] = (t[k] == u || t[k] == v) ? p : o[k];
            }
            double no[3], nn[3];
            tri_normal(o[0], o[1], o[2], no);
            tri_normal(nw[0], nw[1], nw[2], nn);
            double lo = v_len(no), ln = v_len(nn);
            if (ln < eps) return 0;
            if (v_dot(no, nn) < c->o.flip_dot * lo * ln) return 0;
        }
    }
    return 1;
}

static void interp_attrs(ms_context* c, int u, int v, const double* p) {
    if (!c->attrs || c->an[u] == 0) return;
    double best = -1e300, bc[3] = {0, 0, 0}; int bf = -1;
    for (int pass = 0; pass < 2; ++pass) {
        int x = pass ? v : u;
        for (int i = 0; i < c->an[x]; ++i) {
            int f = AF(ADJ(c, x, i)); const int* t = c->F + 3 * f;
            const double* a = c->P + 3 * t[0]; const double* b = c->P + 3 * t[1]; const double* cc = c->P + 3 * t[2];
            double v0[3], v1[3], v2[3];
            v_sub(b, a, v0); v_sub(cc, a, v1); v_sub(p, a, v2);
            double d00 = v_dot(v0, v0), d01 = v_dot(v0, v1), d11 = v_dot(v1, v1);
            double d20 = v_dot(v2, v0), d21 = v_dot(v2, v1);
            double den = d00 * d11 - d01 * d01;
            if (fabs(den) < 1e-30) continue;
            double l1 = (d11 * d20 - d01 * d21) / den, l2 = (d00 * d21 - d01 * d20) / den;
            double l0 = 1 - l1 - l2;
            double sc = l0 < l1 ? (l0 < l2 ? l0 : l2) : (l1 < l2 ? l1 : l2);
            if (sc > best) { best = sc; bf = f; bc[0] = l0; bc[1] = l1; bc[2] = l2; }
        }
    }
    if (bf < 0) return;
    double s = 0;
    for (int k = 0; k < 3; ++k) { if (bc[k] < 0) bc[k] = 0; s += bc[k]; }
    if (s <= 0) return;
    for (int k = 0; k < 3; ++k) bc[k] /= s;
    int e0 = ADJ(c, u, 0);
    int wu = c->W[3 * AF(e0) + AK(e0)];
    const int* w = c->W + 3 * bf;
    float* dst = c->attrs + (size_t)wu * c->na;
    for (int i = 0; i < c->na; ++i)
        dst[i] = (float)(bc[0] * c->attrs[(size_t)w[0] * c->na + i] + bc[1] * c->attrs[(size_t)w[1] * c->na + i]
                       + bc[2] * c->attrs[(size_t)w[2] * c->na + i]);
}

static void collapse(ms_context* c, int u, int v, const double* p, int push) {
    if (c->o.seams == MS_SEAMS_SOFT) seam_penalty(c, v, u, 1); else wedge_map(c, v, u);
    if (c->o.placement == MS_PLACE_OPTIMAL && c->o.seams != MS_SEAMS_IGNORE) {
        const double* pu = c->P + 3 * u;
        if (p[0] != pu[0] || p[1] != pu[1] || p[2] != pu[2]) interp_attrs(c, u, v, p);
    }
    int fallback = c->s_mapu.n ? c->s_mapu.d[0] : -1;
    edge_faces(c, u, v);
    /* only u and the opposite vertices of the removed faces can change border/wedge status */
    int opp[2] = {-1, -1}, nopp = 0;
    for (int i = 0; i < c->s_ef.n; ++i) {
        int f = AF(c->s_ef.d[i]);
        const int* t = c->F + 3 * f;
        for (int k = 0; k < 3; ++k) if (t[k] != u && t[k] != v && nopp < 2) opp[nopp++] = t[k];
        c->falive[f] = 0; c->nf--;
        for (int k = 0; k < 3; ++k) adj_remove_face(c, t[k], f);
    }
    /* move v's faces to u (index-based: adj_push may relocate the pool) */
    int nvf = c->an[v];
    for (int i = 0; i < nvf; ++i) {
        int e = ADJ(c, v, i), f = AF(e), k = AK(e);
        c->F[3 * f + k] = u;
        int wv = c->W[3 * f + k];
        int j = map_find(&c->s_mapv, wv);
        c->W[3 * f + k] = j >= 0 ? c->s_mapu.d[j] : (fallback >= 0 ? fallback : wv);
        c->oom |= !adj_push(c, u, e);
    }
    c->adj_live -= (size_t)c->an[v];
    c->an[v] = 0;
    c->valive[v] = 0;
    memcpy(c->P + 3 * u, p, sizeof(double) * 3);
    q_add(&c->Q[u], &c->Q[v]);
    q_add(&c->Qb[u], &c->Qb[v]);
    c->qa[u] += c->qa[v];
    c->ver[u]++; c->ver[v]++;
    update_flags(c, u);
    for (int i = 0; i < nopp; ++i) update_flags(c, opp[i]);
    if (!push) return;
    gather_neighbors(c, u, &c->s_ring);
    for (int i = 0; i < c->s_ring.n; ++i) push_edge(c, u, c->s_ring.d[i]);
}

static int h_reserve(heap* h, size_t n) {
    if (n > h->cap) {
        hnode* nd = (hnode*)realloc(h->d, n * sizeof(hnode));
        if (!nd) return 0;
        h->d = nd; h->cap = n;
    }
    if (n > h->pcap) {
        hentry* np_ = (hentry*)realloc(h->pool, n * sizeof(hentry));
        if (np_) h->pool = np_;
        uint32_t* nf = (uint32_t*)realloc(h->freel, n * sizeof(uint32_t));
        if (nf) h->freel = nf;
        if (!np_ || !nf) return 0;
        h->pcap = n;
    }
    return 1;
}

static void rebuild_queue(ms_context* c) {
    h_clear(&c->h);
    /* one candidate per edge (~1.5 x faces) plus headroom for re-pushes: avoids repeated
     * realloc-and-copy of very large arrays */
    c->oom |= !h_reserve(&c->h, (size_t)c->nf * 2 + 1024);
    for (int v = 0; v < c->np; ++v) if (c->valive[v]) c->ver[v]++;
    for (int v = 0; v < c->np; ++v) {
        if (!c->valive[v]) continue;
        gather_neighbors(c, v, &c->s_ring);
        for (int i = 0; i < c->s_ring.n; ++i) if (c->s_ring.d[i] > v) push_edge(c, v, c->s_ring.d[i]);
    }
}

/* ------------------------------------------------------------------ weld (hash) */
static uint64_t hmix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

/* ------------------------------------------------------------------ spatial ordering */
static uint64_t part1by2(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2) & 0x1249249249249249ULL;
    return x;
}
/* LSD radix sort of (key, idx) by key, 16-bit digits; returns idx order in `idx` */
static int radix_sort(uint64_t* key, uint32_t* idx, size_t n) {
    uint64_t* k2 = (uint64_t*)malloc(n * sizeof(uint64_t));
    uint32_t* i2 = (uint32_t*)malloc(n * sizeof(uint32_t));
    size_t* cnt = (size_t*)malloc(65536 * sizeof(size_t));
    if (!k2 || !i2 || !cnt) { free(k2); free(i2); free(cnt); return 0; }
    for (int pass = 0; pass < 4; ++pass) {
        int sh = pass * 16;
        memset(cnt, 0, 65536 * sizeof(size_t));
        for (size_t i = 0; i < n; ++i) cnt[(key[i] >> sh) & 0xffff]++;
        size_t sum = 0;
        for (int d = 0; d < 65536; ++d) { size_t t = cnt[d]; cnt[d] = sum; sum += t; }
        for (size_t i = 0; i < n; ++i) { size_t o = cnt[(key[i] >> sh) & 0xffff]++; k2[o] = key[i]; i2[o] = idx[i]; }
        memcpy(key, k2, n * sizeof(uint64_t)); memcpy(idx, i2, n * sizeof(uint32_t));
    }
    free(k2); free(i2); free(cnt);
    return 1;
}

/* ------------------------------------------------------------------ public */
void ms_default_options(ms_options* o) {
    o->quadric = MS_QUADRIC_PLANE; o->seams = MS_SEAMS_SOFT; o->placement = MS_PLACE_ENDPOINT;
    o->line_w = 1e-3f; o->border_w = 10.f; o->seam_w = 10.f; o->flip_dot = 0.2f;
    o->sigma_p_rel = 0.05f; o->sigma_n = 0.05f; o->weld_rel = 1e-5f; o->attr_w = 1.f; o->attr_seam_dims = 2;
    o->strategy = MS_STRATEGY_BATCHED; o->batch_frac = 0.5f;
}

void ms_destroy(ms_context* c) {
    if (!c) return;
    free(c->adj); free(c->aoff); free(c->an); free(c->acap);
    free(c->attrs); free(c->wpid); free(c->P); free(c->Q); free(c->Qb); free(c->qa); free(c->ver); free(c->valive);
    free(c->vborder); free(c->vmulti); free(c->vlock);
    free(c->F); free(c->W); free(c->falive); free(c->h.d); free(c->h.pool); free(c->h.freel);
    free(c->mark); free(c->mark2); free(c->cnt);
    free(c->s_ring.d); free(c->s_nb.d); free(c->s_tmp.d); free(c->s_ef.d); free(c->s_mapv.d); free(c->s_mapu.d); free(c->s_w.d);
    free(c);
}

static ms_context* create_impl(const float* pos, size_t nv, const float* attrs, size_t na,
                               const uint32_t* idx, size_t ni, const unsigned char* vertex_lock,
                               const double* init_q, const ms_options* opt) {
    if (!pos || !idx || nv == 0 || ni < 3 || ni % 3 || nv > 0x1fffffff || ni / 3 > 0x1fffffff) return NULL;
    for (size_t i = 0; i < ni; ++i) if (idx[i] >= nv) return NULL;
    ms_context* c = (ms_context*)calloc(1, sizeof(ms_context));
    if (!c) return NULL;
    if (opt) c->o = *opt; else ms_default_options(&c->o);
    c->nv = nv; c->na = attrs ? (int)na : 0;
    if (c->na) {
        c->attrs = (float*)malloc(nv * na * sizeof(float));
        if (!c->attrs) goto fail;
        memcpy(c->attrs, attrs, nv * na * sizeof(float));
    }
    /* bbox / weld: open-addressing hash on quantised positions; geometric ids are assigned in
     * order of first occurrence, so the representative is the lowest render index */
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < nv; ++i)
        for (int k = 0; k < 3; ++k) { double x = pos[3 * i + k]; if (x < lo[k]) lo[k] = x; if (x > hi[k]) hi[k] = x; }
    double dd[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    c->diag = v_len(dd);
    if (!(c->diag > 0) || !isfinite(c->diag)) c->diag = 1.0;
    double eps = c->diag * c->o.weld_rel; if (eps < 1e-12) eps = 1e-12;
    c->wpid = (int*)malloc(nv * sizeof(int));
    c->P = (double*)malloc(nv * 3 * sizeof(double));
    size_t hcap = 1; while (hcap < nv * 2) hcap <<= 1;
    long long* hk = (long long*)malloc(hcap * 3 * sizeof(long long));
    int* hv = (int*)malloc(hcap * sizeof(int));
    if (!c->wpid || !c->P || !hk || !hv) { free(hk); free(hv); goto fail; }
    for (size_t i = 0; i < hcap; ++i) hv[i] = -1;
    int np = 0;
    for (size_t i = 0; i < nv; ++i) {
        long long k[3];
        for (int j = 0; j < 3; ++j) k[j] = (long long)llround(pos[3 * i + j] / eps);
        uint64_t h = hmix((uint64_t)k[0] * 0x9E3779B97F4A7C15ULL ^ hmix((uint64_t)k[1] + 0x632BE59BD9B4E019ULL) ^ hmix((uint64_t)k[2] * 31));
        size_t s = (size_t)h & (hcap - 1);
        for (;;) {
            if (hv[s] < 0) {
                hv[s] = np; memcpy(hk + 3 * s, k, sizeof(k));
                for (int j = 0; j < 3; ++j) c->P[3 * np + j] = pos[3 * i + j];
                c->wpid[i] = np++;
                break;
            }
            if (hk[3 * s] == k[0] && hk[3 * s + 1] == k[1] && hk[3 * s + 2] == k[2]) { c->wpid[i] = hv[s]; break; }
            s = (s + 1) & (hcap - 1);
        }
    }
    free(hk); free(hv);
    c->np = np;
    /* renumber geometric vertices in Morton order so neighbours sit close in memory */
    {
        uint64_t* key = (uint64_t*)malloc((size_t)np * sizeof(uint64_t));
        uint32_t* ord = (uint32_t*)malloc((size_t)np * sizeof(uint32_t));
        int* rank = (int*)malloc((size_t)np * sizeof(int));
        double* P2 = (double*)malloc((size_t)np * 3 * sizeof(double));
        if (!key || !ord || !rank || !P2) { free(key); free(ord); free(rank); free(P2); goto fail; }
        double ext = fmax(dd[0], fmax(dd[1], dd[2])); if (!(ext > 0)) ext = 1;
        for (int v = 0; v < np; ++v) {
            uint64_t q[3];
            for (int j = 0; j < 3; ++j) {
                double t = (c->P[3 * v + j] - lo[j]) / ext * 2097151.0;
                q[j] = (uint64_t)(t < 0 ? 0 : (t > 2097151.0 ? 2097151.0 : t));
            }
            key[v] = part1by2(q[0]) | part1by2(q[1]) << 1 | part1by2(q[2]) << 2;
            ord[v] = (uint32_t)v;
        }
        if (!radix_sort(key, ord, (size_t)np)) { free(key); free(ord); free(rank); free(P2); goto fail; }
        for (int i = 0; i < np; ++i) { rank[ord[i]] = i; memcpy(P2 + 3 * i, c->P + 3 * ord[i], 3 * sizeof(double)); }
        for (size_t i = 0; i < nv; ++i) c->wpid[i] = rank[c->wpid[i]];
        free(c->P); c->P = P2;
        free(key); free(ord); free(rank);
    }
    /* faces */
    size_t m0 = ni / 3;
    c->F = (int*)malloc(m0 * 3 * sizeof(int)); c->W = (int*)malloc(m0 * 3 * sizeof(int));
    c->falive = (unsigned char*)malloc(m0 ? m0 : 1);
    if (!c->F || !c->W || !c->falive) goto fail;
    int m = 0;
    for (size_t f = 0; f < m0; ++f) {
        int a = c->wpid[idx[3 * f]], b = c->wpid[idx[3 * f + 1]], d = c->wpid[idx[3 * f + 2]];
        if (a == b || b == d || a == d) continue;
        c->F[3 * m] = a; c->F[3 * m + 1] = b; c->F[3 * m + 2] = d;
        for (int k = 0; k < 3; ++k) c->W[3 * m + k] = (int)idx[3 * f + k];
        c->falive[m] = 1; m++;
    }
    c->nf_total = c->nf = m;
    {   /* order faces by their smallest (Morton-ranked) vertex: counting sort */
        int* cntv = (int*)calloc((size_t)np + 1, sizeof(int));
        int* F2 = (int*)malloc((size_t)(m ? m : 1) * 3 * sizeof(int));
        int* W2 = (int*)malloc((size_t)(m ? m : 1) * 3 * sizeof(int));
        if (!cntv || !F2 || !W2) { free(cntv); free(F2); free(W2); goto fail; }
        for (int f = 0; f < m; ++f) {
            const int* t = c->F + 3 * f; int mn = t[0] < t[1] ? t[0] : t[1]; if (t[2] < mn) mn = t[2];
            cntv[mn + 1]++;
        }
        for (int v = 0; v < np; ++v) cntv[v + 1] += cntv[v];
        for (int f = 0; f < m; ++f) {
            const int* t = c->F + 3 * f; int mn = t[0] < t[1] ? t[0] : t[1]; if (t[2] < mn) mn = t[2];
            int o = cntv[mn]++;
            memcpy(F2 + 3 * o, t, 3 * sizeof(int)); memcpy(W2 + 3 * o, c->W + 3 * f, 3 * sizeof(int));
        }
        free(c->F); free(c->W); c->F = F2; c->W = W2;
        free(cntv);
    }
    c->aoff = (int*)calloc((size_t)np, sizeof(int)); c->an = (int*)calloc((size_t)np, sizeof(int));
    c->acap = (int*)calloc((size_t)np, sizeof(int));
    c->ver = (unsigned*)calloc((size_t)np, sizeof(unsigned));
    c->valive = (unsigned char*)calloc((size_t)np, 1);
    c->vborder = (unsigned char*)calloc((size_t)np, 1);
    c->vmulti = (unsigned char*)calloc((size_t)np, 1);
    c->Q = (quad*)calloc((size_t)np, sizeof(quad));
    c->Qb = (quad*)calloc((size_t)np, sizeof(quad));
    c->qa = (double*)calloc((size_t)np, sizeof(double));
    c->mark = (int*)calloc((size_t)np, sizeof(int)); c->mark2 = (int*)calloc((size_t)np, sizeof(int));
    c->cnt = (int*)calloc((size_t)np, sizeof(int));
    if (!c->aoff || !c->an || !c->acap || !c->ver || !c->valive || !c->vborder || !c->vmulti || !c->Q || !c->Qb || !c->qa ||
        !c->mark || !c->mark2 || !c->cnt) goto fail;
    if (vertex_lock) {
        c->vlock = (unsigned char*)calloc((size_t)np, 1);
        if (!c->vlock) goto fail;
        for (size_t i = 0; i < nv; ++i) if (vertex_lock[i]) c->vlock[c->wpid[i]] = 1;
    }
    /* adjacency pool, CSR-style with slack */
    for (int f = 0; f < m; ++f) for (int k = 0; k < 3; ++k) c->acap[c->F[3 * f + k]]++;
    {
        size_t o = 0;
        for (int v = 0; v < np; ++v) { c->aoff[v] = (int)o; c->acap[v] += 2; o += (size_t)c->acap[v]; }
        c->adj_cap = o + o / 2 + 1024;
        c->adj = (int*)malloc(c->adj_cap * sizeof(int));
        if (!c->adj) goto fail;
        c->adj_n = o;
        for (int f = 0; f < m; ++f)
            for (int k = 0; k < 3; ++k) { int v = c->F[3 * f + k]; c->adj[c->aoff[v] + c->an[v]++] = (f << 2) | k; }
        c->adj_live = (size_t)m * 3;
    }
    for (int v = 0; v < np; ++v) { c->valive[v] = c->an[v] > 0; if (c->valive[v]) update_flags(c, v); }

    /* face quadrics */
    double el = 0;
    for (int f = 0; f < m; ++f) { double e[3]; v_sub(c->P + 3 * c->F[3 * f], c->P + 3 * c->F[3 * f + 1], e); el += v_len(e); }
    el = m ? el / m : 1;
    double sp2 = (c->o.sigma_p_rel * el) * (c->o.sigma_p_rel * el), sn2 = (double)c->o.sigma_n * c->o.sigma_n;
    double* fn = (double*)malloc((size_t)(m ? m : 1) * 3 * sizeof(double));
    double* farea = (double*)malloc((size_t)(m ? m : 1) * sizeof(double));
    if (!fn || !farea) { free(fn); free(farea); goto fail; }
    for (int f = 0; f < m; ++f) {
        const double* a = c->P + 3 * c->F[3 * f]; const double* b = c->P + 3 * c->F[3 * f + 1]; const double* d = c->P + 3 * c->F[3 * f + 2];
        double n[3]; tri_normal(a, b, d, n);
        double ln = v_len(n), area = 0.5 * ln;
        double s = ln > 1e-30 ? 1.0 / ln : 0.0;
        n[0] *= s; n[1] *= s; n[2] *= s;
        memcpy(fn + 3 * f, n, sizeof(n)); farea[f] = area;
        quad Qf;
        if (c->o.quadric == MS_QUADRIC_PLANE) {
            q_plane(&Qf, n[0], n[1], n[2], -v_dot(n, a), area);
        } else {
            double pm[3] = {(a[0] + b[0] + d[0]) / 3, (a[1] + b[1] + d[1]) / 3, (a[2] + b[2] + d[2]) / 3};
            double nTp = v_dot(n, pm);
            double bv[3] = {n[0] * nTp + sn2 * pm[0], n[1] * nTp + sn2 * pm[1], n[2] * nTp + sn2 * pm[2]};
            double cv = nTp * nTp + sn2 * v_dot(pm, pm) + sp2 * v_dot(n, n) + 3 * sn2 * sp2;
            Qf.q[0] = (n[0] * n[0] + sn2) * area; Qf.q[1] = n[0] * n[1] * area; Qf.q[2] = n[0] * n[2] * area; Qf.q[3] = -bv[0] * area;
            Qf.q[4] = (n[1] * n[1] + sn2) * area; Qf.q[5] = n[1] * n[2] * area; Qf.q[6] = -bv[1] * area;
            Qf.q[7] = (n[2] * n[2] + sn2) * area; Qf.q[8] = -bv[2] * area; Qf.q[9] = cv * area;
        }
        if (!init_q) for (int k = 0; k < 3; ++k) { q_add(&c->Q[c->F[3 * f + k]], &Qf); c->qa[c->F[3 * f + k]] += area; }
    }
    if (init_q) {
        /* quadrics carried over from an earlier context, summed over every wedge of a position */
        for (size_t i = 0; i < nv; ++i) {
            int v = c->wpid[i];
            const double* q = init_q + 11 * i;
            for (int k = 0; k < 10; ++k) c->Q[v].q[k] += q[k];
            c->qa[v] += q[10];
        }
    } else if (c->o.line_w > 0) {
        for (int v = 0; v < np; ++v) {
            double vn[3] = {0, 0, 0}, va = 0;
            for (int i = 0; i < c->an[v]; ++i) {
                int f = AF(ADJ(c, v, i));
                for (int k = 0; k < 3; ++k) vn[k] += fn[3 * f + k] * farea[f];
                va += farea[f] / 3.0;
            }
            double l = v_len(vn); if (l < 1e-30) l = 1e-30;
            for (int k = 0; k < 3; ++k) vn[k] /= l;
            int ax = 0;
            if (fabs(vn[1]) < fabs(vn[ax])) ax = 1;
            if (fabs(vn[2]) < fabs(vn[ax])) ax = 2;
            double x[3] = {0, 0, 0}; x[ax] = 1;
            double dp = v_dot(x, vn);
            for (int k = 0; k < 3; ++k) x[k] -= vn[k] * dp;
            l = v_len(x); if (l < 1e-30) l = 1e-30;
            for (int k = 0; k < 3; ++k) x[k] /= l;
            double y[3]; v_cross(vn, x, y);
            const double* pv = c->P + 3 * v;
            quad Qx, Qy;
            q_plane(&Qx, x[0], x[1], x[2], -v_dot(x, pv), 1.0);
            q_plane(&Qy, y[0], y[1], y[2], -v_dot(y, pv), 1.0);
            q_addw(&c->Q[v], &Qx, c->o.line_w * va);
            q_addw(&c->Q[v], &Qy, c->o.line_w * va);
        }
    }
    memcpy(c->Qb, c->Q, (size_t)np * sizeof(quad));
    /* border / seam constraint planes (never carried over: recomputed from the current topology).
     * Edges between two locked vertices are patch cuts in parallel mode, not real borders. */
    for (int f = 0; f < m; ++f) {
        for (int k = 0; k < 3; ++k) {
            int a = c->F[3 * f + k], b = c->F[3 * f + (k + 1) % 3];
            if (c->vlock && c->vlock[a] && c->vlock[b]) continue;
            int kind = edge_kind(c, a, b);
            if (kind == 0) continue;
            double w = kind == 1 ? c->o.border_w : (c->o.seams != MS_SEAMS_IGNORE ? c->o.seam_w : 0.0);
            if (w == 0) continue;
            double e[3], mm[3]; v_sub(c->P + 3 * b, c->P + 3 * a, e);
            v_cross(e, fn + 3 * f, mm);
            double l = v_len(mm);
            if (l < 1e-30) continue;
            for (int i = 0; i < 3; ++i) mm[i] /= l;
            quad Qe; q_plane(&Qe, mm[0], mm[1], mm[2], -v_dot(mm, c->P + 3 * a), w * v_dot(e, e));
            q_add(&c->Q[a], &Qe); q_add(&c->Q[b], &Qe);
        }
    }
    free(fn); free(farea);
    if (c->o.strategy != MS_STRATEGY_BATCHED) rebuild_queue(c);
    if (c->oom) goto fail;
    return c;
fail:
    ms_destroy(c);
    return NULL;
}

ms_context* ms_create_ex(const float* pos, size_t nv, const float* attrs, size_t na,
                         const uint32_t* idx, size_t ni, const unsigned char* vertex_lock, const ms_options* opt) {
    return create_impl(pos, nv, attrs, na, idx, ni, vertex_lock, NULL, opt);
}

ms_context* ms_create(const float* pos, size_t nv, const float* attrs, size_t na,
                      const uint32_t* idx, size_t ni, const ms_options* opt) {
    return create_impl(pos, nv, attrs, na, idx, ni, NULL, NULL, opt);
}

/* per render vertex: base quadric (10) + area (1) of its live geometric vertex, written to one
 * representative wedge only (zeros elsewhere) so that summing over wedges is exact */
static void export_quadrics(ms_context* c, double* out) {
    memset(out, 0, c->nv * 11 * sizeof(double));
    next_stamp(c);
    /* walk live corners so the row lands on a wedge that is actually referenced */
    for (int f = 0; f < c->nf_total; ++f) {
        if (!c->falive[f]) continue;
        for (int k = 0; k < 3; ++k) {
            int v = c->F[3 * f + k];
            if (c->mark[v] == c->stamp) continue;
            c->mark[v] = c->stamp;
            int i = c->W[3 * f + k];
            memcpy(out + 11 * (size_t)i, c->Qb[v].q, 10 * sizeof(double));
            out[11 * (size_t)i + 10] = c->qa[v];
        }
    }
}

static size_t run_batched(ms_context* c, size_t target, double max_error);

static size_t run_greedy(ms_context* c, size_t target, double max_error) {
    while ((size_t)c->nf > target && c->h.n > 0 && !c->oom) {
        hentry e; h_pop(&c->h, &e);
        int u = e.keep, v = e.rem;
        if (!c->valive[u] || !c->valive[v] || c->ver[u] != e.vk || c->ver[v] != e.vr) continue;
        /* error as an RMS distance relative to the bbox diagonal */
        double a = c->qa[u] + c->qa[v];
        double d = sqrt(e.geo / (a > 1e-300 ? a : 1e-300)) / c->diag;
        if (max_error >= 0 && d > max_error) { h_clear(&c->h); break; }
        if (!valid(c, u, v, e.p)) continue;
        collapse(c, u, v, e.p, 1);
        if (d > c->max_cost) c->max_cost = d;
    }
    return (size_t)c->nf * 3;
}

size_t ms_run(ms_context* c, size_t target_index_count, double max_error) {
    if (!c) return 0;
    size_t target = target_index_count / 3;
    if (c->o.strategy == MS_STRATEGY_BATCHED) return run_batched(c, target, max_error);
    if (c->h.n == 0 && c->h.pcap == 0) rebuild_queue(c);   /* context was created batched */
    return run_greedy(c, target, max_error);
}

/* ---- batched strategy */
static size_t run_greedy(ms_context* c, size_t target, double max_error);
static size_t run_batched(ms_context* c, size_t target, double max_error) {
    size_t cap = 0; hentry* cand = NULL; uint64_t* key = NULL; uint32_t* ord = NULL;
    unsigned char* touched = (unsigned char*)calloc((size_t)c->np, 1);
    if (!touched) { c->oom = 1; return (size_t)c->nf * 3; }
    int greedy_tail = 0;
    while ((size_t)c->nf > target && !c->oom) {
        /* when only a few collapses remain, re-scoring every edge each pass costs more than an
         * exact priority queue: finish greedily */
        size_t need0 = ((size_t)c->nf - target + 1) / 2;
        if ((double)need0 * c->o.batch_frac < (double)c->nf / 32.0) { greedy_tail = 1; break; }
        /* 1. score every edge once */
        size_t n = 0;
        for (int v = 0; v < c->np; ++v) {
            if (!c->valive[v]) continue;
            gather_neighbors(c, v, &c->s_ring);
            for (int i = 0; i < c->s_ring.n; ++i) {
                int w = c->s_ring.d[i];
                if (w < v) continue;
                hentry e;
                if (!plan(c, v, w, &e)) continue;
                if (n == cap) {
                    size_t nc = cap ? cap * 2 : (size_t)c->nf * 2 + 1024;
                    hentry* nd = (hentry*)realloc(cand, nc * sizeof(hentry));
                    uint64_t* nk = (uint64_t*)realloc(key, nc * sizeof(uint64_t));
                    uint32_t* no = (uint32_t*)realloc(ord, nc * sizeof(uint32_t));
                    if (nd) cand = nd;
                    if (nk) key = nk;
                    if (no) ord = no;
                    if (!nd || !nk || !no) { c->oom = 1; break; }
                    cap = nc;
                }
                cand[n] = e;
                double cst = e.cost > 0 ? e.cost : 0;
                memcpy(&key[n], &cst, sizeof(cst));  /* non-negative doubles sort as integers */
                ord[n] = (uint32_t)n;
                n++;
            }
            if (c->oom) break;
        }
        if (n == 0 || c->oom) break;
        if (!radix_sort(key, ord, n)) { c->oom = 1; break; }
        /* 2. apply the cheapest non-conflicting collapses */
        size_t need = ((size_t)c->nf - target + 1) / 2;
        size_t goal = (size_t)((double)need * c->o.batch_frac);
        if (goal < 1) goal = 1;
        size_t done = 0;
        int stop = 0;
        memset(touched, 0, (size_t)c->np);
        for (size_t i = 0; i < n && done < goal && (size_t)c->nf > target; ++i) {
            hentry* e = &cand[ord[i]];
            int u = e->keep, v = e->rem;
            if (touched[u] || touched[v] || !c->valive[u] || !c->valive[v]) continue;
            double a = c->qa[u] + c->qa[v];
            double d = sqrt(e->geo / (a > 1e-300 ? a : 1e-300)) / c->diag;
            if (max_error >= 0 && d > max_error) { stop = 1; break; }
            if (!valid(c, u, v, e->p)) continue;
            collapse(c, u, v, e->p, 0);
            touched[u] = touched[v] = 1;
            if (d > c->max_cost) c->max_cost = d;
            done++;
        }
        if (stop || done == 0) break;
    }
    free(cand); free(key); free(ord); free(touched);
    if (greedy_tail && !c->oom) {
        rebuild_queue(c);
        run_greedy(c, target, max_error);
        h_clear(&c->h);
    }
    return (size_t)c->nf * 3;
}

void ms_set_mode(ms_context* c, int seams, int placement) {
    if (!c) return;
    if (seams >= 0) c->o.seams = seams;
    if (placement >= 0) c->o.placement = placement;
    if (c->o.strategy != MS_STRATEGY_BATCHED) rebuild_queue(c);
}

size_t ms_index_count(const ms_context* c) { return c ? (size_t)c->nf * 3 : 0; }

size_t ms_get_indices(const ms_context* c, uint32_t* out) {
    size_t n = 0;
    for (int f = 0; f < c->nf_total; ++f)
        if (c->falive[f]) for (int k = 0; k < 3; ++k) out[n++] = (uint32_t)c->W[3 * f + k];
    return n;
}

void ms_get_vertices(const ms_context* c, float* out_pos, float* out_attrs) {
    if (out_pos)
        for (size_t i = 0; i < c->nv; ++i)
            for (int k = 0; k < 3; ++k) out_pos[3 * i + k] = (float)c->P[3 * c->wpid[i] + k];
    if (out_attrs && c->attrs) memcpy(out_attrs, c->attrs, c->nv * (size_t)c->na * sizeof(float));
}

double ms_last_error(const ms_context* c) { return c->max_cost; }

size_t ms_simplify(const float* pos, size_t nv, const float* attrs, size_t na,
                   const uint32_t* idx, size_t ni, size_t target, const ms_options* opt,
                   uint32_t* out_idx, float* out_pos, float* out_attrs) {
    ms_context* c = ms_create(pos, nv, attrs, na, idx, ni, opt);
    if (!c) return 0;
    ms_run(c, target, -1);
    size_t n = ms_get_indices(c, out_idx);
    ms_get_vertices(c, out_pos, out_attrs);
    ms_destroy(c);
    return n;
}

/* ------------------------------------------------------------------ parallel (patches) */
/* Hierarchical patch simplification. Level 0 cuts the mesh into K spatially coherent patches
 * (a Morton-ordered split of the faces) and simplifies them on worker threads with every vertex on
 * a patch boundary locked. Each next level re-cuts the merged result into half as many patches,
 * unlocking the old boundaries, and finally one pass over the whole mesh reaches the exact target.
 * Accumulated base quadrics are carried between levels, so error memory is never lost. */
#if defined(_WIN32)
#include <windows.h>
typedef HANDLE ms_thread;
typedef CRITICAL_SECTION ms_mutex;
#else
#include <pthread.h>
#include <unistd.h>
typedef pthread_t ms_thread;
typedef pthread_mutex_t ms_mutex;
#endif

static void mu_init(ms_mutex* m) {
#if defined(_WIN32)
    InitializeCriticalSection(m);
#else
    pthread_mutex_init(m, NULL);
#endif
}
static void mu_lock(ms_mutex* m) {
#if defined(_WIN32)
    EnterCriticalSection(m);
#else
    pthread_mutex_lock(m);
#endif
}
static void mu_unlock(ms_mutex* m) {
#if defined(_WIN32)
    LeaveCriticalSection(m);
#else
    pthread_mutex_unlock(m);
#endif
}
static void mu_free(ms_mutex* m) {
#if defined(_WIN32)
    DeleteCriticalSection(m);
#else
    pthread_mutex_destroy(m);
#endif
}

typedef struct {
    /* inputs for this level */
    const float* pos; const float* attrs; size_t na, nv;   /* current vertex data (also written) */
    const uint32_t* idx;                                   /* current index buffer */
    const uint32_t* face_order; const size_t* patch_start;
    const unsigned char* plock;    /* per geometric vertex */
    const int* wpid;
    const int* rowowner;           /* per render vertex: patch that carries its quadric row */
    const double* q_in;            /* nv*11 or NULL on level 0 */
    double ratio;
    ms_options opt;
    int npatch, next;
    ms_mutex mu;
    /* outputs */
    uint32_t* out_idx; size_t* out_count;
    float* out_pos; float* out_attrs;
    double* q_out;
    double** bq; uint32_t** bqi; size_t* bqn;
    int failed;
} par_job;

static void* par_worker(void* arg) {
    par_job* J = (par_job*)arg;
    int* map = (int*)malloc(J->nv * sizeof(int));   /* global render vertex -> local */
    if (!map) { J->failed = 1; return NULL; }
    for (size_t i = 0; i < J->nv; ++i) map[i] = -1;
    for (;;) {
        mu_lock(&J->mu);
        int p = J->next++;
        mu_unlock(&J->mu);
        if (p >= J->npatch) break;
        size_t f0 = J->patch_start[p], f1 = J->patch_start[p + 1], nf = f1 - f0;
        J->out_count[p] = 0;
        if (nf == 0) continue;
        uint32_t* lidx = (uint32_t*)malloc(nf * 3 * sizeof(uint32_t));
        uint32_t* l2g = (uint32_t*)malloc(nf * 3 * sizeof(uint32_t));
        if (!lidx || !l2g) { free(lidx); free(l2g); J->failed = 1; continue; }
        size_t lnv = 0;
        for (size_t i = 0; i < nf; ++i) {
            const uint32_t* t = J->idx + 3 * (size_t)J->face_order[f0 + i];
            for (int k = 0; k < 3; ++k) {
                uint32_t g = t[k];
                if (map[g] < 0) { map[g] = (int)lnv; l2g[lnv++] = g; }
                lidx[3 * i + k] = (uint32_t)map[g];
            }
        }
        float* lpos = (float*)malloc(lnv * 3 * sizeof(float));
        float* lat = J->na ? (float*)malloc(lnv * J->na * sizeof(float)) : NULL;
        unsigned char* llock = (unsigned char*)malloc(lnv ? lnv : 1);
        double* lq = (double*)malloc(lnv * 11 * sizeof(double));
        ms_context* c = NULL;
        size_t nlk = 0;
        if (lpos && llock && lq && (!J->na || lat)) {
            for (size_t i = 0; i < lnv; ++i) {
                uint32_t g = l2g[i];
                memcpy(lpos + 3 * i, J->pos + 3 * (size_t)g, 3 * sizeof(float));
                if (J->na) memcpy(lat + i * J->na, J->attrs + (size_t)g * J->na, J->na * sizeof(float));
                llock[i] = J->plock[J->wpid[g]];
                nlk += llock[i] != 0;
                if (J->q_in) {
                    if (J->rowowner[g] == p) memcpy(lq + 11 * i, J->q_in + 11 * (size_t)g, 11 * sizeof(double));
                    else memset(lq + 11 * i, 0, 11 * sizeof(double));
                }
            }
            c = create_impl(lpos, lnv, lat, J->na, lidx, nf * 3, llock, J->q_in ? lq : NULL, &J->opt);
        }
        if (c) {
            /* locked boundary vertices cannot be removed here, so leave room for a strip of about
             * two triangles per boundary vertex; otherwise the interior is over-collapsed into fans */
            size_t ptgt = (size_t)((double)nf * J->ratio) + 2 * nlk;
            if (ptgt > nf) ptgt = nf;
            ms_run(c, ptgt * 3, -1);
            size_t n = ms_get_indices(c, lidx);
            for (size_t i = 0; i < n; ++i) J->out_idx[f0 * 3 + i] = l2g[lidx[i]];
            J->out_count[p] = n;
            ms_get_vertices(c, lpos, lat);
            export_quadrics(c, lq);
            J->bq[p] = (double*)malloc((nlk ? nlk : 1) * 11 * sizeof(double));
            J->bqi[p] = (uint32_t*)malloc((nlk ? nlk : 1) * sizeof(uint32_t));
            if (!J->bq[p] || !J->bqi[p]) J->failed = 1;
            else {
                size_t b = 0;
                for (size_t i = 0; i < lnv; ++i) {
                    uint32_t g = l2g[i];
                    if (llock[i]) {   /* shared boundary vertex: unchanged; its quadric merged later */
                        memcpy(J->bq[p] + 11 * b, lq + 11 * i, 11 * sizeof(double)); J->bqi[p][b++] = g;
                        continue;
                    }
                    memcpy(J->out_pos + 3 * (size_t)g, lpos + 3 * i, 3 * sizeof(float));
                    if (J->na) memcpy(J->out_attrs + (size_t)g * J->na, lat + i * J->na, J->na * sizeof(float));
                    memcpy(J->q_out + 11 * (size_t)g, lq + 11 * i, 11 * sizeof(double));
                }
                J->bqn[p] = b;
            }
            ms_destroy(c);
        } else {
            J->failed = 1;
        }
        for (size_t i = 0; i < lnv; ++i) map[l2g[i]] = -1;
        free(lidx); free(l2g); free(lpos); free(lat); free(llock); free(lq);
    }
    free(map);
    return NULL;
}
#if defined(_WIN32)
static DWORD WINAPI ms_thread_tramp(LPVOID p) { par_worker(p); return 0; }
#endif

static int ms_cpu_count(void) {
#if defined(_WIN32)
    SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors;
#else
#if defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1;
#else
    return 1;
#endif
#endif
}

static int run_threads(par_job* J, int threads) {
    ms_thread* th = (ms_thread*)malloc((size_t)threads * sizeof(ms_thread));
    int started = 0;
    if (th)
        for (int t = 0; t < threads; ++t) {
#if defined(_WIN32)
            th[t] = CreateThread(NULL, 0, ms_thread_tramp, J, 0, NULL);
            if (!th[t]) break;
#else
            if (pthread_create(&th[t], NULL, par_worker, J) != 0) break;
#endif
            started++;
        }
    if (started == 0) par_worker(J);
    for (int t = 0; t < started; ++t) {
#if defined(_WIN32)
        WaitForSingleObject(th[t], INFINITE); CloseHandle(th[t]);
#else
        pthread_join(th[t], NULL);
#endif
    }
    free(th);
    return !J->failed;
}

size_t ms_simplify_parallel(const float* pos, size_t nv, const float* attrs, size_t na,
                            const uint32_t* idx, size_t ni, size_t target, const ms_options* opt_in,
                            int threads, uint32_t* out_idx, float* out_pos, float* out_attrs) {
    ms_options opt; if (opt_in) opt = *opt_in; else ms_default_options(&opt);
    if (threads <= 0) threads = ms_cpu_count();
    size_t m0 = ni / 3;
    if (!pos || !idx || ni % 3) return 0;
    for (size_t i = 0; i < ni; ++i) if (idx[i] >= nv) return 0;
    /* below ~100k triangles the extra levels cost about what the threads save */
    if (threads <= 1 || m0 < 100000 || target >= ni)
        return ms_simplify(pos, nv, attrs, na, idx, ni, target, &opt, out_idx, out_pos, out_attrs);
    if (!attrs) na = 0;
    int K = threads * 2;                           /* oversubscribe for load balance */
    if ((size_t)K > m0 / 8000) K = (int)(m0 / 8000);
    if (K < 2) K = 2;

    size_t result = 0;
    int* wpid = (int*)malloc(nv * sizeof(int));
    uint32_t* cur = (uint32_t*)malloc(ni * sizeof(uint32_t));
    uint32_t* nxt = (uint32_t*)malloc(ni * sizeof(uint32_t));
    uint64_t* key = (uint64_t*)malloc(m0 * sizeof(uint64_t));
    uint32_t* ford = (uint32_t*)malloc(m0 * sizeof(uint32_t));
    size_t* pstart = (size_t*)malloc(((size_t)K + 1) * sizeof(size_t));
    size_t* pcount = (size_t*)calloc((size_t)K, sizeof(size_t));
    float* wpos = (float*)malloc(nv * 3 * sizeof(float));
    float* wat = na ? (float*)malloc(nv * na * sizeof(float)) : NULL;
    double* qa_ = (double*)calloc(nv * 11, sizeof(double));
    double* qb_ = (double*)calloc(nv * 11, sizeof(double));
    int* rowowner = (int*)malloc(nv * sizeof(int));
    int* owner = NULL; unsigned char* plock = NULL;
    double** bq = (double**)calloc((size_t)K, sizeof(double*));
    uint32_t** bqi = (uint32_t**)calloc((size_t)K, sizeof(uint32_t*));
    size_t* bqn = (size_t*)calloc((size_t)K, sizeof(size_t));
    if (!wpid || !cur || !nxt || !key || !ford || !pstart || !pcount || !wpos || (na && !wat) || !qa_ || !qb_ ||
        !rowowner || !bq || !bqi || !bqn) goto done;

    /* weld positions (same tolerance as ms_create) */
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < nv; ++i)
        for (int k = 0; k < 3; ++k) { double x = pos[3 * i + k]; if (x < lo[k]) lo[k] = x; if (x > hi[k]) hi[k] = x; }
    double dd[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    double diag = v_len(dd); if (!(diag > 0) || !isfinite(diag)) diag = 1.0;
    double ext = fmax(dd[0], fmax(dd[1], dd[2])); if (!(ext > 0)) ext = 1;
    double eps = diag * opt.weld_rel; if (eps < 1e-12) eps = 1e-12;
    int np = 0;
    {
        size_t hcap = 1; while (hcap < nv * 2) hcap <<= 1;
        long long* hk = (long long*)malloc(hcap * 3 * sizeof(long long));
        int* hv = (int*)malloc(hcap * sizeof(int));
        if (!hk || !hv) { free(hk); free(hv); goto done; }
        for (size_t i = 0; i < hcap; ++i) hv[i] = -1;
        for (size_t i = 0; i < nv; ++i) {
            long long k[3];
            for (int j = 0; j < 3; ++j) k[j] = (long long)llround(pos[3 * i + j] / eps);
            uint64_t h = hmix((uint64_t)k[0] * 0x9E3779B97F4A7C15ULL ^ hmix((uint64_t)k[1] + 0x632BE59BD9B4E019ULL) ^ hmix((uint64_t)k[2] * 31));
            size_t sl = (size_t)h & (hcap - 1);
            for (;;) {
                if (hv[sl] < 0) { hv[sl] = np; memcpy(hk + 3 * sl, k, sizeof(k)); wpid[i] = np++; break; }
                if (hk[3 * sl] == k[0] && hk[3 * sl + 1] == k[1] && hk[3 * sl + 2] == k[2]) { wpid[i] = hv[sl]; break; }
                sl = (sl + 1) & (hcap - 1);
            }
        }
        free(hk); free(hv);
    }
    owner = (int*)malloc((size_t)np * sizeof(int));
    plock = (unsigned char*)malloc((size_t)np);
    if (!owner || !plock) goto done;
    memcpy(cur, idx, ni * sizeof(uint32_t));
    memcpy(wpos, pos, nv * 3 * sizeof(float));
    if (na) memcpy(wat, attrs, nv * na * sizeof(float));
    size_t ncur = ni;
    double* q_in = NULL;           /* level 0 computes its own quadrics */
    double* q_out = qa_;

    for (; K >= 2; K /= 2) {
        size_t m = ncur / 3;
        if (m < (size_t)K * 2000 || ncur <= target) break;
        /* Morton order of the current faces' centroids, cut into K equal runs */
        for (size_t f = 0; f < m; ++f) {
            uint64_t q[3];
            for (int j = 0; j < 3; ++j) {
                double cc = (wpos[3 * cur[3 * f] + j] + wpos[3 * cur[3 * f + 1] + j] + wpos[3 * cur[3 * f + 2] + j]) / 3.0;
                double t = (cc - lo[j]) / ext * 2097151.0;
                q[j] = (uint64_t)(t < 0 ? 0 : (t > 2097151.0 ? 2097151.0 : t));
            }
            key[f] = part1by2(q[0]) | part1by2(q[1]) << 1 | part1by2(q[2]) << 2;
            ford[f] = (uint32_t)f;
        }
        if (!radix_sort(key, ford, m)) goto done;
        for (int p = 0; p <= K; ++p) pstart[p] = m * (size_t)p / (size_t)K;
        /* boundaries: geometric vertices used by more than one patch; one owner per quadric row */
        for (int v = 0; v < np; ++v) { owner[v] = -1; plock[v] = 0; }
        for (size_t i = 0; i < nv; ++i) rowowner[i] = -1;
        for (int p = 0; p < K; ++p)
            for (size_t i = pstart[p]; i < pstart[p + 1]; ++i)
                for (int k = 0; k < 3; ++k) {
                    uint32_t r = cur[3 * (size_t)ford[i] + k];
                    int g = wpid[r];
                    if (owner[g] < 0) owner[g] = p; else if (owner[g] != p) plock[g] = 1;
                    if (rowowner[r] < 0) rowowner[r] = p;
                }
        memset(q_out, 0, nv * 11 * sizeof(double));
        par_job J;
        memset(&J, 0, sizeof(J));
        J.pos = wpos; J.attrs = wat; J.na = na; J.nv = nv; J.idx = cur;
        J.face_order = ford; J.patch_start = pstart; J.plock = plock; J.wpid = wpid; J.rowowner = rowowner;
        J.q_in = q_in; J.ratio = (double)target / (double)ncur; J.opt = opt; J.npatch = K;
        J.out_idx = nxt; J.out_count = pcount; J.out_pos = wpos; J.out_attrs = wat; J.q_out = q_out;
        J.bq = bq; J.bqi = bqi; J.bqn = bqn;
        for (int p = 0; p < K; ++p) { bq[p] = NULL; bqi[p] = NULL; bqn[p] = 0; }
        mu_init(&J.mu);
        int ok = run_threads(&J, threads < K ? threads : K);
        mu_free(&J.mu);
        for (int p = 0; p < K; ++p) {
            for (size_t b = 0; b < bqn[p]; ++b)
                for (int k = 0; k < 11; ++k) q_out[11 * (size_t)bqi[p][b] + k] += bq[p][11 * b + k];
            free(bq[p]); free(bqi[p]); bq[p] = NULL; bqi[p] = NULL;
        }
        if (!ok) goto done;
        size_t n = 0;
        for (int p = 0; p < K; ++p) {
            memmove(nxt + n, nxt + pstart[p] * 3, pcount[p] * sizeof(uint32_t));
            n += pcount[p];
        }
        uint32_t* t = cur; cur = nxt; nxt = t;
        ncur = n;
        q_in = q_out;
        q_out = (q_out == qa_) ? qb_ : qa_;
    }
    /* final pass over the whole mesh, no locks */
    {
        /* compact to the vertices still referenced, so the final pass does not scan the whole
         * original vertex buffer */
        int* remap = (int*)malloc(nv * sizeof(int));
        uint32_t* back = (uint32_t*)malloc((ncur ? ncur : 1) * sizeof(uint32_t));
        float* cpos = (float*)malloc((ncur ? ncur : 1) * 3 * sizeof(float));
        float* cat = na ? (float*)malloc((ncur ? ncur : 1) * na * sizeof(float)) : NULL;
        double* cq = q_in ? (double*)malloc((ncur ? ncur : 1) * 11 * sizeof(double)) : NULL;
        ms_context* c = NULL;
        if (remap && back && cpos && (!na || cat) && (!q_in || cq)) {
            for (size_t i = 0; i < nv; ++i) remap[i] = -1;
            size_t cn = 0;
            for (size_t i = 0; i < ncur; ++i) {
                uint32_t g = cur[i];
                if (remap[g] < 0) {
                    remap[g] = (int)cn; back[cn] = g;
                    memcpy(cpos + 3 * cn, wpos + 3 * (size_t)g, 3 * sizeof(float));
                    if (na) memcpy(cat + cn * na, wat + (size_t)g * na, na * sizeof(float));
                    cn++;
                }
                nxt[i] = (uint32_t)remap[g];
            }
            /* rows of positions that lost every referenced wedge are folded onto a live wedge of the
             * same position by create_impl's per-position sum; unreferenced rows elsewhere drop out */
            if (q_in) {
                memset(cq, 0, cn * 11 * sizeof(double));
                int* posrow = (int*)malloc((size_t)np * sizeof(int));
                if (posrow) {
                    for (int v = 0; v < np; ++v) posrow[v] = -1;
                    for (size_t i = 0; i < cn; ++i) if (posrow[wpid[back[i]]] < 0) posrow[wpid[back[i]]] = (int)i;
                    for (size_t g = 0; g < nv; ++g) {
                        int r = posrow[wpid[g]];
                        if (r < 0) continue;
                        for (int k = 0; k < 11; ++k) cq[11 * (size_t)r + k] += q_in[11 * g + k];
                    }
                    free(posrow);
                    c = create_impl(cpos, cn, cat, na, nxt, ncur, NULL, cq, &opt);
                }
            } else {
                c = create_impl(cpos, cn, cat, na, nxt, ncur, NULL, NULL, &opt);
            }
            if (c) {
                ms_run(c, target, -1);
                result = ms_get_indices(c, out_idx);
                for (size_t i = 0; i < result; ++i) out_idx[i] = back[out_idx[i]];
                ms_get_vertices(c, cpos, cat);
                if (out_pos) {
                    memcpy(out_pos, wpos, nv * 3 * sizeof(float));
                    for (size_t i = 0; i < cn; ++i) memcpy(out_pos + 3 * (size_t)back[i], cpos + 3 * i, 3 * sizeof(float));
                }
                if (out_attrs && na) {
                    memcpy(out_attrs, wat, nv * na * sizeof(float));
                    for (size_t i = 0; i < cn; ++i) memcpy(out_attrs + (size_t)back[i] * na, cat + i * na, na * sizeof(float));
                }
                ms_destroy(c);
            }
        }
        free(remap); free(back); free(cpos); free(cat); free(cq);
        if (!c) result = 0;
    }
done:
    free(wpid); free(cur); free(nxt); free(key); free(ford); free(pstart); free(pcount); free(wpos); free(wat);
    free(qa_); free(qb_); free(rowowner); free(owner); free(plock); free(bq); free(bqi); free(bqn);
    return result;
}
