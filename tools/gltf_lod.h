/* glTF / GLB LOD generation for meshsimplify (see gltf_lod.c). */
#ifndef MS_GLTF_LOD_H
#define MS_GLTF_LOD_H
#include <stddef.h>
#include "meshsimplifier.h"

typedef struct { size_t src_tris, out_tris, bytes; } ms_gltf_stats;

int ms_gltf_is_gltf_path(const char* path);
/* Writes <out_prefix>_<pct>.glb (or .gltf + .bin) for each ratio. Returns the number of failures. */
int ms_gltf_lods(const char* in, const char* out_prefix, const double* ratios, int nratios,
                 const ms_options* opt, int threads, double max_error, int write_gltf, int verbose);
double ms_gltf_now(void);
#endif
