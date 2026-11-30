/*
 * MeshSimplifier — game-oriented triangle mesh simplifier (C99).
 * https://github.com/Arowx/MeshSimplifier
 *
 * Edge-collapse simplification of a *render* mesh (positions + per-vertex attributes +
 * index buffer). Vertices sharing a position but differing in attributes are wedges of one
 * geometric vertex; seams between them are handled per `seams`:
 *
 *   MS_SEAMS_IGNORE   collapse anywhere (naive; textures smear)
 *   MS_SEAMS_PROTECT  seams/borders only collapse along themselves (can stall)
 *   MS_SEAMS_SOFT     seams may collapse, paying an attribute-jump cost (recommended)
 *
 * Placement:
 *   MS_PLACE_ENDPOINT half-edge collapses: every LOD reuses the input vertex buffer unchanged
 *   MS_PLACE_OPTIMAL  quadric-optimal position (+ attribute re-interpolation for interior
 *                     single-wedge vertices when seams != IGNORE); vertex data is modified
 *
 * Error metric: area-weighted plane quadrics (Garland & Heckbert 1997) or probabilistic plane
 * quadrics (Trettner & Kobbelt 2020), plus optional line-quadric regularisation
 * (Liu et al. 2025), plus constraint planes on open borders and attribute seams.
 *
 * Not thread-safe per context; separate contexts are independent.
 */
#ifndef MESHSIMPLIFIER_H
#define MESHSIMPLIFIER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(MS_BUILD_DLL)
#define MS_API __declspec(dllexport)
#else
#define MS_API
#endif

enum { MS_QUADRIC_PLANE = 0, MS_QUADRIC_PROB = 1 };
enum { MS_SEAMS_IGNORE = 0, MS_SEAMS_PROTECT = 1, MS_SEAMS_SOFT = 2 };
enum { MS_PLACE_ENDPOINT = 0, MS_PLACE_OPTIMAL = 1 };

typedef struct ms_options {
    int quadric;        /* MS_QUADRIC_*                         default PLANE    */
    int seams;          /* MS_SEAMS_*                           default SOFT     */
    int placement;      /* MS_PLACE_*                           default ENDPOINT */
    float line_w;       /* line-quadric weight                  default 1e-3     */
    float border_w;     /* open-border constraint plane weight  default 10       */
    float seam_w;       /* attribute-seam constraint weight     default 10       */
    float flip_dot;     /* reject if cos(face normal change) <  default 0.2      */
    float sigma_p_rel;  /* prob. quadric position sigma x mean edge  default .05 */
    float sigma_n;      /* prob. quadric normal sigma           default 0.05     */
    float weld_rel;     /* position weld tolerance x bbox diag  default 1e-5     */
    float attr_w;       /* soft-seam penalty weight             default 1        */
    int attr_seam_dims; /* leading attribute floats used for the soft-seam penalty
                           (e.g. 2 = UV only). 0 = all.         default 2        */
    int strategy;       /* MS_STRATEGY_*                        default BATCHED  */
    float batch_frac;   /* BATCHED: fraction of the remaining collapses attempted per pass,
                           cheapest first.                      default 0.5      */
} ms_options;

/* GREEDY: exact priority queue, always collapses the globally cheapest edge next.
 * BATCHED: score all edges, sort, apply the cheapest non-conflicting collapses, repeat
 * (meshoptimizer-style; faster, near-identical quality). */
enum { MS_STRATEGY_GREEDY = 0, MS_STRATEGY_BATCHED = 1 };

typedef struct ms_context ms_context;

MS_API void ms_default_options(ms_options* opt);

/* positions: vertex_count x 3 floats. attrs: vertex_count x attr_count floats or NULL.
 * indices: index_count (multiple of 3). Returns NULL on bad input / out of memory. */
MS_API ms_context* ms_create(const float* positions, size_t vertex_count,
                             const float* attrs, size_t attr_count,
                             const uint32_t* indices, size_t index_count,
                             const ms_options* opt);

/* As ms_create, plus an optional per-render-vertex lock mask (vertex_count bytes, nonzero =
 * locked). A locked vertex (any wedge of its position) is never removed or moved. */
MS_API ms_context* ms_create_ex(const float* positions, size_t vertex_count,
                                const float* attrs, size_t attr_count,
                                const uint32_t* indices, size_t index_count,
                                const unsigned char* vertex_lock, const ms_options* opt);

/* Simplify until <= target_index_count indices remain, no valid collapse is left, or the next
 * collapse would exceed max_error (pass a negative value for no limit). max_error is an RMS
 * distance relative to the bounding-box diagonal (e.g. 0.01 = 1% of the diagonal), estimated from
 * the area-weighted quadric (geometric only: the soft-seam penalty affects ordering, not this). Can be called repeatedly
 * with decreasing targets to build a nested LOD chain. Returns the current index count. */
MS_API size_t ms_run(ms_context* ctx, size_t target_index_count, double max_error);

/* Change seam/placement policy mid-chain; rebuilds the collapse queue. */
MS_API void ms_set_mode(ms_context* ctx, int seams, int placement);

MS_API size_t ms_index_count(const ms_context* ctx);
/* Writes the current index buffer (indices into the input vertex buffer). Returns count. */
MS_API size_t ms_get_indices(const ms_context* ctx, uint32_t* out_indices);
/* Writes the full vertex buffer (vertex_count entries; same layout as the input). With
 * MS_PLACE_ENDPOINT this equals the input. Either pointer may be NULL. */
MS_API void ms_get_vertices(const ms_context* ctx, float* out_positions, float* out_attrs);
/* Largest collapse error applied so far (same units as max_error). */
MS_API double ms_last_error(const ms_context* ctx);
MS_API void ms_destroy(ms_context* ctx);

/* One-shot convenience: simplify and write indices (capacity index_count). Vertex data is
 * written to out_positions/out_attrs when non-NULL. Returns the output index count, 0 on error. */
MS_API size_t ms_simplify(const float* positions, size_t vertex_count,
                          const float* attrs, size_t attr_count,
                          const uint32_t* indices, size_t index_count,
                          size_t target_index_count, const ms_options* opt,
                          uint32_t* out_indices, float* out_positions, float* out_attrs);

/* Multithreaded one-shot: splits the mesh into spatial patches, simplifies them in parallel
 * with patch boundaries locked, then finishes with one pass over the merged result. threads <= 0
 * uses all CPUs. Meshes under 100k triangles run single-threaded. Same outputs as ms_simplify
 * (results differ slightly from the single-threaded path). */
MS_API size_t ms_simplify_parallel(const float* positions, size_t vertex_count,
                                   const float* attrs, size_t attr_count,
                                   const uint32_t* indices, size_t index_count,
                                   size_t target_index_count, const ms_options* opt, int threads,
                                   uint32_t* out_indices, float* out_positions, float* out_attrs);

#ifdef __cplusplus
}
#endif
#endif
