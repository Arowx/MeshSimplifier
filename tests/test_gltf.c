/* glTF/GLB round-trip test for meshsimplify's glTF path.
 * Usage: test_gltf <tests/data/skinned_capsule.gltf> <output dir>
 * Simplifies the skinned, animated fixture to GLB and .gltf, re-reads the results with cgltf and
 * checks that skin, animation, material and attributes survive and that the geometry shrank. */
#include "gltf_lod.h"
#include "cgltf.h"

#include <stdio.h>
#include <string.h>

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static size_t triangles(const cgltf_data* d) {
    size_t t = 0;
    for (size_t m = 0; m < d->meshes_count; ++m)
        for (size_t p = 0; p < d->meshes[m].primitives_count; ++p) {
            const cgltf_primitive* pr = &d->meshes[m].primitives[p];
            if (pr->type == cgltf_primitive_type_triangles && pr->indices) t += pr->indices->count / 3;
        }
    return t;
}

static void check_file(const char* path, size_t max_tris) {
    cgltf_options o; memset(&o, 0, sizeof(o));
    cgltf_data* d = NULL;
    CHECK(cgltf_parse_file(&o, path, &d) == cgltf_result_success, "%s: parse", path);
    if (!d) return;
    CHECK(cgltf_load_buffers(&o, d, path) == cgltf_result_success, "%s: buffers", path);
    CHECK(cgltf_validate(d) == cgltf_result_success, "%s: cgltf_validate", path);
    size_t t = triangles(d);
    CHECK(t > 0 && t <= max_tris, "%s: %zu triangles (max %zu)", path, t, max_tris);
    CHECK(d->skins_count == 1 && d->skins[0].joints_count == 2 && d->skins[0].inverse_bind_matrices, "%s: skin lost", path);
    CHECK(d->animations_count == 1 && d->animations[0].channels_count == 1 && d->animations[0].samplers[0].output &&
          d->animations[0].samplers[0].output->count == 3, "%s: animation lost", path);
    CHECK(d->materials_count == 1 && d->meshes_count == 1 && d->meshes[0].primitives[0].material == &d->materials[0], "%s: material", path);
    const cgltf_primitive* p = &d->meshes[0].primitives[0];
    int have[5] = {0, 0, 0, 0, 0};
    const cgltf_accessor *J = NULL, *W = NULL;
    for (size_t i = 0; i < p->attributes_count; ++i) {
        switch (p->attributes[i].type) {
            case cgltf_attribute_type_position: have[0] = 1; break;
            case cgltf_attribute_type_normal: have[1] = 1; break;
            case cgltf_attribute_type_texcoord: have[2] = 1; break;
            case cgltf_attribute_type_joints: have[3] = 1; J = p->attributes[i].data; break;
            case cgltf_attribute_type_weights: have[4] = 1; W = p->attributes[i].data; break;
            default: break;
        }
    }
    CHECK(have[0] && have[1] && have[2] && have[3] && have[4], "%s: attributes missing", path);
    if (J && W) {
        int bad = 0;
        for (size_t v = 0; v < J->count; ++v) {
            cgltf_uint j[4] = {0, 0, 0, 0}; cgltf_float w[4] = {0, 0, 0, 0};
            cgltf_accessor_read_uint(J, v, j, 4);
            cgltf_accessor_read_float(W, v, w, 4);
            float s = w[0] + w[1] + w[2] + w[3];
            if (j[0] > 1 || j[1] > 1 || s < 0.98f || s > 1.02f) bad++;
        }
        CHECK(bad == 0, "%s: %d vertices with invalid joints/weights", path, bad);
    }
    cgltf_free(d);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s fixture.gltf outdir\n", argv[0]); return 2; }
    char prefix[1024], path[1100];
    snprintf(prefix, sizeof prefix, "%s/capsule", argv[2]);
    double ratios[2] = {0.5, 0.1};
    ms_options o; ms_default_options(&o);
    printf("glTF round trip (GLB and .gltf, soft and soft_opt)\n");
    for (int mode = 0; mode < 2; ++mode) {
        o.placement = mode ? MS_PLACE_OPTIMAL : MS_PLACE_ENDPOINT;
        CHECK(ms_gltf_lods(argv[1], prefix, ratios, 2, &o, 1, -1, 0, 0) == 0, "GLB write");
        snprintf(path, sizeof path, "%s_50.glb", prefix); check_file(path, 640);
        snprintf(path, sizeof path, "%s_10.glb", prefix); check_file(path, 128);
        CHECK(ms_gltf_lods(argv[1], prefix, ratios + 1, 1, &o, 1, -1, 1, 0) == 0, ".gltf write");
        snprintf(path, sizeof path, "%s_10.gltf", prefix); check_file(path, 128);
    }
    CHECK(ms_gltf_lods("does_not_exist.glb", prefix, ratios, 1, &o, 1, -1, 0, 0) == 1, "missing file must fail cleanly");
    printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
