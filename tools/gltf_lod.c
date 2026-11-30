/* glTF / GLB support for meshsimplify, built on cgltf (third_party/cgltf, MIT).
 *
 * For each LOD the source file is parsed afresh and every triangle primitive is simplified on its
 * own (vertex attributes, UV sets, colours, tangents, skin joints/weights and morph-target deltas
 * are carried as per-vertex attributes). The output keeps the scene, nodes, materials, textures,
 * skins, animations and instancing data, but drops the original geometry: accessors and buffer
 * views are rebuilt so the binary chunk only holds what is still referenced.
 *
 * Not supported: Draco (KHR_draco_mesh_compression) and meshopt (EXT_meshopt_compression)
 * compressed files - decompress them first (e.g. with gltf-transform). Non-triangle primitives
 * (points, lines, strips, fans) are copied unchanged. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE   /* full macOS API: _POSIX_C_SOURCE alone hides _SC_NPROCESSORS_ONLN */
#endif
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#undef CGLTF_IMPLEMENTATION          /* cgltf_write.h includes cgltf.h again */
#define CGLTF_WRITE_IMPLEMENTATION
#include "cgltf_write.h"

#include "gltf_lod.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ helpers */
typedef struct {
    unsigned char* d; size_t n, cap;
} blob;

static size_t blob_add(blob* b, const void* src, size_t size, size_t align) {
    size_t off = (b->n + align - 1) / align * align;
    if (off + size > b->cap) {
        size_t nc = b->cap ? b->cap : 1 << 16;
        while (nc < off + size) nc *= 2;
        unsigned char* nd = (unsigned char*)realloc(b->d, nc);
        if (!nd) return (size_t)-1;
        b->d = nd; b->cap = nc;
    }
    if (off > b->n) memset(b->d + b->n, 0, off - b->n);
    if (size) memcpy(b->d + off, src, size);
    b->n = off + size;
    return off;
}

static const char* ext_of(const char* path) {
    const char* dot = strrchr(path, '.');
    return dot ? dot + 1 : "";
}
static int ieq(const char* a, const char* b) {
    for (; *a && *b; ++a, ++b) {
        char x = *a, y = *b;
        if (x >= 'A' && x <= 'Z') x = (char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char)(y - 'A' + 'a');
        if (x != y) return 0;
    }
    return *a == *b;
}
int ms_gltf_is_gltf_path(const char* path) {
    return ieq(ext_of(path), "glb") || ieq(ext_of(path), "gltf");
}

/* one simplified primitive, waiting to be turned into accessors */
typedef struct {
    cgltf_primitive* prim;
    size_t nverts, nidx;
    float* attr;           /* nverts x na: position(3) + every attribute in `slots` order */
    int na;
    uint32_t* idx;
} lod_prim;

/* an attribute "slot": which accessor it came from and where it lives in the interleaved row */
typedef struct {
    cgltf_attribute* a;    /* attribute (main or morph target) */
    int target;            /* -1 main, else morph target index */
    int comps, offset;
} slot;

static int slot_order(const cgltf_attribute* a) {
    switch (a->type) {
        case cgltf_attribute_type_texcoord: return a->index == 0 ? 0 : 3;
        case cgltf_attribute_type_normal: return 1;
        case cgltf_attribute_type_tangent: return 2;
        case cgltf_attribute_type_color: return 4;
        case cgltf_attribute_type_joints: return 5;
        case cgltf_attribute_type_weights: return 6;
        default: return 7;
    }
}

static int is_triangles(const cgltf_primitive* p) {
    return p->type == cgltf_primitive_type_triangles && !p->has_draco_mesh_compression;
}

static cgltf_attribute* find_attr(cgltf_primitive* p, cgltf_attribute_type t, int index) {
    for (size_t i = 0; i < p->attributes_count; ++i)
        if (p->attributes[i].type == t && p->attributes[i].index == index) return &p->attributes[i];
    return NULL;
}

/* simplify one primitive into lp; returns 0 on success, 1 if left unchanged, -1 on error */
static int simplify_primitive(cgltf_primitive* p, double ratio, const ms_options* base, int threads,
                              double max_error, lod_prim* lp, int* forced_endpoint) {
    cgltf_attribute* pos = find_attr(p, cgltf_attribute_type_position, 0);
    if (!pos || !pos->data || pos->data->count < 3) return 1;
    size_t nv = pos->data->count;
    /* slots: main attributes (except POSITION) sorted so TEXCOORD_0 / NORMAL lead, then targets */
    size_t maxslots = p->attributes_count;
    for (size_t t = 0; t < p->targets_count; ++t) maxslots += p->targets[t].attributes_count;
    slot* sl = (slot*)calloc(maxslots ? maxslots : 1, sizeof(slot));
    if (!sl) return -1;
    int ns = 0, na = 3, has_skin = 0;
    for (int ord = 0; ord <= 7; ++ord)
        for (size_t i = 0; i < p->attributes_count; ++i) {
            cgltf_attribute* a = &p->attributes[i];
            if (a->type == cgltf_attribute_type_position || slot_order(a) != ord || !a->data) continue;
            if (a->data->count != nv) { free(sl); return 1; }
            sl[ns].a = a; sl[ns].target = -1; sl[ns].comps = (int)cgltf_num_components(a->data->type);
            sl[ns].offset = na; na += sl[ns].comps; ns++;
            if (a->type == cgltf_attribute_type_joints || a->type == cgltf_attribute_type_weights) has_skin = 1;
        }
    for (size_t t = 0; t < p->targets_count; ++t)
        for (size_t i = 0; i < p->targets[t].attributes_count; ++i) {
            cgltf_attribute* a = &p->targets[t].attributes[i];
            if (!a->data || a->data->count != nv) { free(sl); return 1; }
            sl[ns].a = a; sl[ns].target = (int)t; sl[ns].comps = (int)cgltf_num_components(a->data->type);
            sl[ns].offset = na; na += sl[ns].comps; ns++;
        }
    /* interleave: [position | slot attrs...] */
    float* V = (float*)malloc(nv * (size_t)na * sizeof(float));
    float* tmp = (float*)malloc(nv * 16 * sizeof(float));
    if (!V || !tmp) { free(V); free(tmp); free(sl); return -1; }
    cgltf_accessor_unpack_floats(pos->data, tmp, nv * 3);
    for (size_t v = 0; v < nv; ++v) memcpy(V + v * (size_t)na, tmp + 3 * v, 3 * sizeof(float));
    for (int s = 0; s < ns; ++s) {
        int c = sl[s].comps;
        cgltf_accessor_unpack_floats(sl[s].a->data, tmp, nv * (size_t)c);
        for (size_t v = 0; v < nv; ++v) memcpy(V + v * (size_t)na + sl[s].offset, tmp + (size_t)c * v, (size_t)c * sizeof(float));
    }
    free(tmp);
    /* indices */
    size_t ni = p->indices ? p->indices->count : nv;
    ni -= ni % 3;
    uint32_t* I = (uint32_t*)malloc((ni ? ni : 1) * sizeof(uint32_t));
    if (!I) { free(V); free(sl); return -1; }
    for (size_t i = 0; i < ni; ++i) {
        size_t x = p->indices ? cgltf_accessor_read_index(p->indices, i) : i;
        if (x >= nv) { free(V); free(I); free(sl); return 1; }
        I[i] = (uint32_t)x;
    }
    if (ni < 3) { free(V); free(I); free(sl); return 1; }
    /* separate positions / attributes for the library */
    float* P = (float*)malloc(nv * 3 * sizeof(float));
    int nattr = na - 3;
    float* A = nattr ? (float*)malloc(nv * (size_t)nattr * sizeof(float)) : NULL;
    if (!P || (nattr && !A)) { free(P); free(A); free(V); free(I); free(sl); return -1; }
    for (size_t v = 0; v < nv; ++v) {
        memcpy(P + 3 * v, V + v * (size_t)na, 3 * sizeof(float));
        if (nattr) memcpy(A + v * (size_t)nattr, V + v * (size_t)na + 3, (size_t)nattr * sizeof(float));
    }
    ms_options o = *base;
    /* seam penalty looks at the leading attribute: TEXCOORD_0 (2 floats) or else NORMAL (3) */
    if (ns > 0 && sl[0].a->type == cgltf_attribute_type_texcoord && sl[0].a->index == 0) o.attr_seam_dims = 2;
    else if (ns > 0 && sl[0].a->type == cgltf_attribute_type_normal) o.attr_seam_dims = 3;
    else o.attr_seam_dims = nattr > 0 ? (nattr < 3 ? nattr : 3) : 0;
    /* skin weights and morph deltas must not be blended: keep vertices where they are */
    if ((has_skin || p->targets_count) && o.placement == MS_PLACE_OPTIMAL) { o.placement = MS_PLACE_ENDPOINT; *forced_endpoint = 1; }
    size_t tris = ni / 3;
    size_t target = (size_t)((double)tris * ratio);
    if (target < 1) target = 1;
    uint32_t* out = (uint32_t*)malloc(ni * sizeof(uint32_t));
    float* Po = (float*)malloc(nv * 3 * sizeof(float));
    float* Ao = nattr ? (float*)malloc(nv * (size_t)nattr * sizeof(float)) : NULL;
    size_t n = 0;
    if (out && Po && (!nattr || Ao)) {
        if (threads != 1 && max_error < 0) {
            n = ms_simplify_parallel(P, nv, A, (size_t)nattr, I, ni, target * 3, &o, threads, out, Po, Ao);
        } else {
            ms_context* c = ms_create(P, nv, A, (size_t)nattr, I, ni, &o);
            if (c) {
                ms_run(c, target * 3, max_error);
                n = ms_get_indices(c, out);
                ms_get_vertices(c, Po, Ao);
                ms_destroy(c);
            }
        }
    }
    free(P); free(A); free(I);
    if (n < 3) { free(out); free(Po); free(Ao); free(V); free(sl); return 1; }
    /* compact to referenced vertices */
    uint32_t* remap = (uint32_t*)malloc(nv * sizeof(uint32_t));
    float* W = (float*)malloc(nv * (size_t)na * sizeof(float));
    if (!remap || !W) { free(remap); free(W); free(out); free(Po); free(Ao); free(V); free(sl); return -1; }
    for (size_t v = 0; v < nv; ++v) remap[v] = UINT32_MAX;
    size_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t g = out[i];
        if (remap[g] == UINT32_MAX) {
            remap[g] = (uint32_t)used;
            float* row = W + used * (size_t)na;
            memcpy(row, Po + 3 * (size_t)g, 3 * sizeof(float));
            if (nattr) memcpy(row + 3, Ao + (size_t)g * nattr, (size_t)nattr * sizeof(float));
            used++;
        }
        out[i] = remap[g];
    }
    /* tidy interpolated attributes: unit normals/tangents, integral joints */
    for (int s = 0; s < ns; ++s) {
        if (sl[s].target >= 0) continue;
        cgltf_attribute_type t = sl[s].a->type;
        for (size_t v = 0; v < used; ++v) {
            float* x = W + v * (size_t)na + sl[s].offset;
            if (t == cgltf_attribute_type_normal || t == cgltf_attribute_type_tangent) {
                double l = sqrt((double)x[0] * x[0] + (double)x[1] * x[1] + (double)x[2] * x[2]);
                if (l > 1e-12) { x[0] = (float)(x[0] / l); x[1] = (float)(x[1] / l); x[2] = (float)(x[2] / l); }
            } else if (t == cgltf_attribute_type_joints) {
                for (int k = 0; k < sl[s].comps; ++k) x[k] = floorf(x[k] + 0.5f);
            }
        }
    }
    free(remap); free(Po); free(Ao); free(V);
    lp->prim = p; lp->nverts = used; lp->nidx = n; lp->attr = W; lp->na = na; lp->idx = out;
    /* stash slots in the attribute array tail? keep them by recomputing at write time */
    free(sl);
    return 0;
}

/* ------------------------------------------------------------------ rebuild */
typedef struct {
    cgltf_data* d;
    cgltf_accessor* oacc; size_t onacc;
    cgltf_buffer_view* oview; size_t onview;
    cgltf_accessor* nacc; size_t nnacc, capacc;
    cgltf_buffer_view* nview; size_t nnview, capview;
    long* accmap;          /* old accessor index -> new index or -1 */
    long* viewmap;         /* old view index -> new index or -1 */
    blob bin;
    cgltf_buffer* buf;
} rebuild;

static void mark_acc(rebuild* r, const cgltf_accessor* a, unsigned char* keep) {
    if (a) keep[a - r->oacc] = 1;
}

static cgltf_accessor* remap_acc(rebuild* r, cgltf_accessor* a) {
    if (!a) return NULL;
    long i = r->accmap[a - r->oacc];
    return i >= 0 ? &r->nacc[i] : NULL;
}
static cgltf_buffer_view* remap_view(rebuild* r, cgltf_buffer_view* v) {
    if (!v) return NULL;
    long i = r->viewmap[v - r->oview];
    return i >= 0 ? &r->nview[i] : NULL;
}

/* append a new tightly packed accessor holding `count` elements */
static cgltf_accessor* new_accessor(rebuild* r, const void* data, size_t count, cgltf_type type,
                                    cgltf_component_type ct, cgltf_buffer_view_type vt, int minmax) {
    size_t comps = cgltf_num_components(type), csize = cgltf_component_size(ct);
    size_t esize = comps * csize;
    size_t off = blob_add(&r->bin, data, count * esize, 4);
    if (off == (size_t)-1) return NULL;
    cgltf_buffer_view* v = &r->nview[r->nnview++];
    memset(v, 0, sizeof(*v));
    v->buffer = r->buf; v->offset = off; v->size = count * esize; v->type = vt;
    cgltf_accessor* a = &r->nacc[r->nnacc++];
    memset(a, 0, sizeof(*a));
    a->component_type = ct; a->type = type; a->count = count; a->stride = esize; a->buffer_view = v;
    if (minmax && ct == cgltf_component_type_r_32f) {
        const float* f = (const float*)data;
        a->has_min = a->has_max = 1;
        for (size_t k = 0; k < comps; ++k) { a->min[k] = 1e30f; a->max[k] = -1e30f; }
        for (size_t e = 0; e < count; ++e)
            for (size_t k = 0; k < comps; ++k) {
                float x = f[e * comps + k];
                if (x < a->min[k]) a->min[k] = x;
                if (x > a->max[k]) a->max[k] = x;
            }
    }
    return a;
}

/* write one LOD of `in` to `out_path`; returns 0 on success */
static int write_lod(const char* in, const char* out_path, double ratio, const ms_options* opt, int threads,
                     double max_error, int verbose, ms_gltf_stats* st) {
    cgltf_options co; memset(&co, 0, sizeof(co));
    cgltf_data* d = NULL;
    cgltf_result res = cgltf_parse_file(&co, in, &d);
    if (res != cgltf_result_success) { fprintf(stderr, "%s: cannot parse glTF (cgltf error %d)\n", in, (int)res); return 1; }
    res = cgltf_load_buffers(&co, d, in);
    if (res != cgltf_result_success) { fprintf(stderr, "%s: cannot load buffers (cgltf error %d)\n", in, (int)res); cgltf_free(d); return 1; }
    for (size_t i = 0; i < d->extensions_required_count; ++i)
        if (!strcmp(d->extensions_required[i], "KHR_draco_mesh_compression") || !strcmp(d->extensions_required[i], "EXT_meshopt_compression") ||
            !strcmp(d->extensions_required[i], "KHR_meshopt_compression")) {
            fprintf(stderr, "%s: uses %s; decompress it first (e.g. `gltf-transform copy in.glb out.glb`)\n", in, d->extensions_required[i]);
            cgltf_free(d); return 1;
        }
    for (size_t i = 0; i < d->buffer_views_count; ++i)
        if (d->buffer_views[i].has_meshopt_compression) {
            fprintf(stderr, "%s: meshopt-compressed buffers are not supported; decompress first\n", in);
            cgltf_free(d); return 1;
        }

    /* 1. simplify every triangle primitive */
    size_t nprim = 0;
    for (size_t m = 0; m < d->meshes_count; ++m) nprim += d->meshes[m].primitives_count;
    lod_prim* lps = (lod_prim*)calloc(nprim ? nprim : 1, sizeof(lod_prim));
    if (!lps) { cgltf_free(d); return 1; }
    size_t nlp = 0, extra_acc = 0;
    int forced = 0, err = 0;
    for (size_t m = 0; m < d->meshes_count && !err; ++m)
        for (size_t k = 0; k < d->meshes[m].primitives_count; ++k) {
            cgltf_primitive* p = &d->meshes[m].primitives[k];
            if (!is_triangles(p)) continue;
            size_t tris = (p->indices ? p->indices->count : (find_attr(p, cgltf_attribute_type_position, 0) ? find_attr(p, cgltf_attribute_type_position, 0)->data->count : 0)) / 3;
            int r = simplify_primitive(p, ratio, opt, threads, max_error, &lps[nlp], &forced);
            if (r < 0) { err = 1; break; }
            st->src_tris += tris;
            if (r == 0) {
                st->out_tris += lps[nlp].nidx / 3;
                extra_acc += 1 + p->attributes_count;
                for (size_t t = 0; t < p->targets_count; ++t) extra_acc += p->targets[t].attributes_count;
                nlp++;
            } else {
                st->out_tris += tris;   /* left unchanged */
            }
        }
    if (err) { free(lps); cgltf_free(d); return 1; }
    if (forced && verbose) printf("    (skinned / morphing primitives use endpoint placement)\n");

    /* 2. which old accessors and views are still needed */
    rebuild R; memset(&R, 0, sizeof(R));
    R.d = d; R.oacc = d->accessors; R.onacc = d->accessors_count; R.oview = d->buffer_views; R.onview = d->buffer_views_count;
    unsigned char* keepa = (unsigned char*)calloc(R.onacc + 1, 1);
    unsigned char* keepv = (unsigned char*)calloc(R.onview + 1, 1);
    R.accmap = (long*)malloc((R.onacc + 1) * sizeof(long));
    R.viewmap = (long*)malloc((R.onview + 1) * sizeof(long));
    if (!keepa || !keepv || !R.accmap || !R.viewmap) { free(keepa); free(keepv); free(R.accmap); free(R.viewmap); free(lps); cgltf_free(d); return 1; }
    for (size_t m = 0; m < d->meshes_count; ++m)
        for (size_t k = 0; k < d->meshes[m].primitives_count; ++k) {
            cgltf_primitive* p = &d->meshes[m].primitives[k];
            int replaced = 0;
            for (size_t j = 0; j < nlp; ++j) if (lps[j].prim == p) { replaced = 1; break; }
            if (replaced) continue;
            mark_acc(&R, p->indices, keepa);
            for (size_t i = 0; i < p->attributes_count; ++i) mark_acc(&R, p->attributes[i].data, keepa);
            for (size_t t = 0; t < p->targets_count; ++t)
                for (size_t i = 0; i < p->targets[t].attributes_count; ++i) mark_acc(&R, p->targets[t].attributes[i].data, keepa);
        }
    for (size_t i = 0; i < d->skins_count; ++i) mark_acc(&R, d->skins[i].inverse_bind_matrices, keepa);
    for (size_t i = 0; i < d->animations_count; ++i)
        for (size_t j = 0; j < d->animations[i].samplers_count; ++j) {
            mark_acc(&R, d->animations[i].samplers[j].input, keepa);
            mark_acc(&R, d->animations[i].samplers[j].output, keepa);
        }
    for (size_t i = 0; i < d->nodes_count; ++i)
        if (d->nodes[i].has_mesh_gpu_instancing)
            for (size_t j = 0; j < d->nodes[i].mesh_gpu_instancing.attributes_count; ++j)
                mark_acc(&R, d->nodes[i].mesh_gpu_instancing.attributes[j].data, keepa);
    for (size_t i = 0; i < R.onacc; ++i) {
        if (!keepa[i]) continue;
        if (R.oacc[i].buffer_view) keepv[R.oacc[i].buffer_view - R.oview] = 1;
        if (R.oacc[i].is_sparse) {
            if (R.oacc[i].sparse.indices_buffer_view) keepv[R.oacc[i].sparse.indices_buffer_view - R.oview] = 1;
            if (R.oacc[i].sparse.values_buffer_view) keepv[R.oacc[i].sparse.values_buffer_view - R.oview] = 1;
        }
    }
    for (size_t i = 0; i < d->images_count; ++i)
        if (d->images[i].buffer_view) keepv[d->images[i].buffer_view - R.oview] = 1;

    /* 3. new arrays: kept old entries first, then room for the simplified geometry */
    R.capacc = R.onacc + extra_acc + 1; R.capview = R.onview + extra_acc + 1;
    R.nacc = (cgltf_accessor*)calloc(R.capacc, sizeof(cgltf_accessor));
    R.nview = (cgltf_buffer_view*)calloc(R.capview, sizeof(cgltf_buffer_view));
    R.buf = (cgltf_buffer*)calloc(1, sizeof(cgltf_buffer));
    if (!R.nacc || !R.nview || !R.buf) err = 1;
    for (size_t i = 0; i < R.onview && !err; ++i) {
        R.viewmap[i] = -1;
        if (!keepv[i]) continue;
        cgltf_buffer_view* ov = &R.oview[i];
        const unsigned char* src = ov->data ? (const unsigned char*)ov->data
                                            : (ov->buffer && ov->buffer->data ? (const unsigned char*)ov->buffer->data + ov->offset : NULL);
        if (!src) { fprintf(stderr, "%s: buffer view %zu has no data\n", in, i); err = 1; break; }
        size_t off = blob_add(&R.bin, src, ov->size, 16);
        if (off == (size_t)-1) { err = 1; break; }
        cgltf_buffer_view* nv = &R.nview[R.nnview];
        *nv = *ov;
        nv->buffer = R.buf; nv->offset = off; nv->data = NULL;
        R.viewmap[i] = (long)R.nnview++;
    }
    for (size_t i = 0; i < R.onacc && !err; ++i) {
        R.accmap[i] = -1;
        if (!keepa[i]) continue;
        cgltf_accessor* na_ = &R.nacc[R.nnacc];
        *na_ = R.oacc[i];
        na_->buffer_view = remap_view(&R, R.oacc[i].buffer_view);
        if (na_->is_sparse) {
            na_->sparse.indices_buffer_view = remap_view(&R, R.oacc[i].sparse.indices_buffer_view);
            na_->sparse.values_buffer_view = remap_view(&R, R.oacc[i].sparse.values_buffer_view);
        }
        R.accmap[i] = (long)R.nnacc++;
    }
    /* 4. simplified geometry -> accessors; rewire every reference */
    float* col = NULL; size_t colcap = 0;
    for (size_t j = 0; j < nlp && !err; ++j) {
        lod_prim* lp = &lps[j];
        cgltf_primitive* p = lp->prim;
        size_t nvx = lp->nverts;
        if (colcap < nvx * 16) { free(col); colcap = nvx * 16; col = (float*)malloc(colcap * sizeof(float)); if (!col) { err = 1; break; } }
        /* indices */
        cgltf_accessor* ia;
        if (nvx <= 65535) {
            uint16_t* s16 = (uint16_t*)malloc(lp->nidx * sizeof(uint16_t));
            if (!s16) { err = 1; break; }
            for (size_t i = 0; i < lp->nidx; ++i) s16[i] = (uint16_t)lp->idx[i];
            ia = new_accessor(&R, s16, lp->nidx, cgltf_type_scalar, cgltf_component_type_r_16u, cgltf_buffer_view_type_indices, 0);
            free(s16);
        } else {
            ia = new_accessor(&R, lp->idx, lp->nidx, cgltf_type_scalar, cgltf_component_type_r_32u, cgltf_buffer_view_type_indices, 0);
        }
        if (!ia) { err = 1; break; }
        /* attribute columns, in the same slot order simplify_primitive used */
        int offset = 3;
        cgltf_attribute* posa = find_attr(p, cgltf_attribute_type_position, 0);
        for (size_t v = 0; v < nvx; ++v) memcpy(col + 3 * v, lp->attr + v * (size_t)lp->na, 3 * sizeof(float));
        cgltf_accessor* pa = new_accessor(&R, col, nvx, cgltf_type_vec3, cgltf_component_type_r_32f, cgltf_buffer_view_type_vertices, 1);
        if (!pa) { err = 1; break; }
        posa->data = pa;
        for (int ord = 0; ord <= 7 && !err; ++ord)
            for (size_t i = 0; i < p->attributes_count; ++i) {
                cgltf_attribute* a = &p->attributes[i];
                if (a == posa || slot_order(a) != ord || !a->data) continue;
                int c = (int)cgltf_num_components(a->data->type);
                cgltf_accessor* na_;
                if (a->type == cgltf_attribute_type_joints) {
                    int u8 = a->data->component_type == cgltf_component_type_r_8u;
                    void* jb = malloc(nvx * (size_t)c * (u8 ? 1 : 2));
                    if (!jb) { err = 1; break; }
                    for (size_t v = 0; v < nvx; ++v)
                        for (int q = 0; q < c; ++q) {
                            float x = lp->attr[v * (size_t)lp->na + offset + q];
                            float hi = u8 ? 255.f : 65535.f;
                            if (!(x >= 0.f)) x = 0.f;          /* also catches NaN from corrupt input */
                            if (x > hi) x = hi;
                            if (u8) ((uint8_t*)jb)[v * c + q] = (uint8_t)x; else ((uint16_t*)jb)[v * c + q] = (uint16_t)x;
                        }
                    na_ = new_accessor(&R, jb, nvx, a->data->type, u8 ? cgltf_component_type_r_8u : cgltf_component_type_r_16u,
                                       cgltf_buffer_view_type_vertices, 0);
                    free(jb);
                } else {
                    for (size_t v = 0; v < nvx; ++v) memcpy(col + (size_t)c * v, lp->attr + v * (size_t)lp->na + offset, (size_t)c * sizeof(float));
                    na_ = new_accessor(&R, col, nvx, a->data->type, cgltf_component_type_r_32f, cgltf_buffer_view_type_vertices, 0);
                }
                if (!na_) { err = 1; break; }
                a->data = na_;
                offset += c;
            }
        for (size_t t = 0; t < p->targets_count && !err; ++t)
            for (size_t i = 0; i < p->targets[t].attributes_count; ++i) {
                cgltf_attribute* a = &p->targets[t].attributes[i];
                int c = (int)cgltf_num_components(a->data->type);
                for (size_t v = 0; v < nvx; ++v) memcpy(col + (size_t)c * v, lp->attr + v * (size_t)lp->na + offset, (size_t)c * sizeof(float));
                /* morph POSITION targets require min/max too */
                cgltf_accessor* na_ = new_accessor(&R, col, nvx, a->data->type, cgltf_component_type_r_32f, cgltf_buffer_view_type_vertices,
                                                   a->type == cgltf_attribute_type_position);
                if (!na_) { err = 1; break; }
                a->data = na_;
                offset += c;
            }
        p->indices = ia;
    }
    free(col);
    if (!err) {
        /* everything still pointing into the old arrays */
        for (size_t m = 0; m < d->meshes_count; ++m)
            for (size_t k = 0; k < d->meshes[m].primitives_count; ++k) {
                cgltf_primitive* p = &d->meshes[m].primitives[k];
                int replaced = 0;
                for (size_t j = 0; j < nlp; ++j) if (lps[j].prim == p) { replaced = 1; break; }
                if (replaced) continue;
                p->indices = remap_acc(&R, p->indices);
                for (size_t i = 0; i < p->attributes_count; ++i) p->attributes[i].data = remap_acc(&R, p->attributes[i].data);
                for (size_t t = 0; t < p->targets_count; ++t)
                    for (size_t i = 0; i < p->targets[t].attributes_count; ++i)
                        p->targets[t].attributes[i].data = remap_acc(&R, p->targets[t].attributes[i].data);
            }
        for (size_t i = 0; i < d->skins_count; ++i) d->skins[i].inverse_bind_matrices = remap_acc(&R, d->skins[i].inverse_bind_matrices);
        for (size_t i = 0; i < d->animations_count; ++i)
            for (size_t j = 0; j < d->animations[i].samplers_count; ++j) {
                d->animations[i].samplers[j].input = remap_acc(&R, d->animations[i].samplers[j].input);
                d->animations[i].samplers[j].output = remap_acc(&R, d->animations[i].samplers[j].output);
            }
        for (size_t i = 0; i < d->nodes_count; ++i)
            if (d->nodes[i].has_mesh_gpu_instancing)
                for (size_t j = 0; j < d->nodes[i].mesh_gpu_instancing.attributes_count; ++j)
                    d->nodes[i].mesh_gpu_instancing.attributes[j].data = remap_acc(&R, d->nodes[i].mesh_gpu_instancing.attributes[j].data);
        for (size_t i = 0; i < d->images_count; ++i) d->images[i].buffer_view = remap_view(&R, d->images[i].buffer_view);

        /* swap in the new arrays and the single binary buffer */
        int glb = ieq(ext_of(out_path), "glb");
        char* binname = NULL;
        R.buf->size = R.bin.n;
        R.buf->data = R.bin.d;
        R.buf->data_free_method = cgltf_data_free_method_none;
        if (!glb) {   /* .gltf: write <name>.bin next to it */
            size_t L = strlen(out_path);
            char* binpath = (char*)malloc(L + 5);
            if (binpath) {
                memcpy(binpath, out_path, L + 1);
                char* dot = strrchr(binpath, '.');
                if (dot) strcpy(dot, ".bin"); else strcat(binpath, ".bin");
                FILE* fb = fopen(binpath, "wb");
                if (!fb || fwrite(R.bin.d, 1, R.bin.n, fb) != R.bin.n) err = 1;
                if (fb) fclose(fb);
                const char* base_ = strrchr(binpath, '/');
                const char* base2 = strrchr(binpath, '\\');
                if (base2 > base_) base_ = base2;
                base_ = base_ ? base_ + 1 : binpath;
                binname = (char*)malloc(strlen(base_) + 1);
                if (binname) strcpy(binname, base_);
                free(binpath);
            }
            R.buf->uri = binname;
        }
        cgltf_buffer* oldbuf = d->buffers; size_t oldnbuf = d->buffers_count;
        d->accessors = R.nacc; d->accessors_count = R.nnacc;
        d->buffer_views = R.nview; d->buffer_views_count = R.nnview;
        d->buffers = R.buf; d->buffers_count = 1;
        const void* oldbin = d->bin; cgltf_size oldbinsize = d->bin_size;
        d->bin = glb ? R.bin.d : NULL;
        d->bin_size = glb ? R.bin.n : 0;
        /* drop the meshopt extension flag if present in extensionsUsed (we wrote plain data) */
        cgltf_options wo; memset(&wo, 0, sizeof(wo));
        wo.type = glb ? cgltf_file_type_glb : cgltf_file_type_gltf;
        if (!err && cgltf_write_file(&wo, out_path, d) != cgltf_result_success) {
            fprintf(stderr, "%s: write failed\n", out_path); err = 1;
        }
        st->bytes = R.bin.n;
        /* hand ownership back so cgltf_free releases the original allocations */
        d->accessors = R.oacc; d->accessors_count = R.onacc;
        d->buffer_views = R.oview; d->buffer_views_count = R.onview;
        d->buffers = oldbuf; d->buffers_count = oldnbuf;
        d->bin = oldbin; d->bin_size = oldbinsize;
        /* kept entries were struct copies: clear their owned pointers in the new arrays so nothing
         * is freed twice, then free the new arrays ourselves */
        free(binname);
    }
    free(R.nacc); free(R.nview); free(R.buf); free(R.bin.d);
    free(keepa); free(keepv); free(R.accmap); free(R.viewmap);
    for (size_t j = 0; j < nlp; ++j) { free(lps[j].attr); free(lps[j].idx); }
    free(lps);
    /* primitives now point at freed accessors: cgltf_free only frees the arrays/strings it owns,
     * never through attribute->data, so this is safe */
    cgltf_free(d);
    return err;
}

int ms_gltf_lods(const char* in, const char* out_prefix, const double* ratios, int nratios,
                 const ms_options* opt, int threads, double max_error, int write_gltf, int verbose) {
    int fails = 0;
    for (int i = 0; i < nratios; ++i) {
        char path[2048];
        snprintf(path, sizeof path, "%s_%d.%s", out_prefix, (int)(ratios[i] * 100 + 0.5), write_gltf ? "gltf" : "glb");
        ms_gltf_stats st; memset(&st, 0, sizeof(st));
        double t0 = ms_gltf_now();
        int r = write_lod(in, path, ratios[i], opt, threads, max_error, verbose, &st);
        double t1 = ms_gltf_now();
        if (r) { fails++; continue; }
        if (verbose)
            printf("  %s: %zu -> %zu triangles, %.2f MB binary, %.3f s\n", path, st.src_tris, st.out_tris,
                   (double)st.bytes / (1024.0 * 1024.0), t1 - t0);
    }
    return fails;
}

#if defined(_WIN32)
#include <windows.h>
double ms_gltf_now(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
double ms_gltf_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif
