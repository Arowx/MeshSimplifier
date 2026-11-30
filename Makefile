# Quick build for Linux/macOS (Windows: use CMake). Outputs go to build/.
CC ?= cc
CFLAGS ?= -std=c99 -O3 -Wall -Wextra -pedantic
LDLIBS = -lm -lpthread
B = build

all: $(B)/libmeshsimplifier.a $(B)/libmeshsimplifier.so $(B)/meshsimplify $(B)/ms_bench

$(B):
	mkdir -p $(B)

$(B)/meshsimplifier.o: src/meshsimplifier.c include/meshsimplifier.h | $(B)
	$(CC) $(CFLAGS) -Iinclude -fPIC -c src/meshsimplifier.c -o $@

$(B)/libmeshsimplifier.a: $(B)/meshsimplifier.o
	ar rcs $@ $^

$(B)/libmeshsimplifier.so: $(B)/meshsimplifier.o
	$(CC) -shared -o $@ $^ $(LDLIBS)

$(B)/meshsimplify: tools/meshsimplify.c tools/gltf_lod.c tools/gltf_lod.h $(B)/libmeshsimplifier.a
	$(CC) $(CFLAGS) -Wno-unused-parameter -Wno-format-truncation -Iinclude -Ithird_party/cgltf -o $@ tools/meshsimplify.c tools/gltf_lod.c $(B)/libmeshsimplifier.a $(LDLIBS)

$(B)/ms_bench: tools/ms_bench.c $(B)/libmeshsimplifier.a
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/ms_bench.c $(B)/libmeshsimplifier.a $(LDLIBS)

# full suite under AddressSanitizer + UndefinedBehaviorSanitizer
test: | $(B)
	$(CC) -std=c99 -D_DEFAULT_SOURCE -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude \
	    -o $(B)/test_asan tests/test_meshsimplifier.c src/meshsimplifier.c $(LDLIBS)
	$(B)/test_asan 5000
	$(CC) -std=c99 -D_DEFAULT_SOURCE -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wno-unused-parameter \
	    -Iinclude -Itools -Ithird_party/cgltf -o $(B)/test_gltf tests/test_gltf.c tools/gltf_lod.c src/meshsimplifier.c $(LDLIBS)
	$(B)/test_gltf tests/data/skinned_capsule.gltf $(B)

# parallel path under ThreadSanitizer
tsan: | $(B)
	$(CC) -std=c99 -D_DEFAULT_SOURCE -O1 -g -fsanitize=thread -Iinclude \
	    -o $(B)/test_tsan tests/test_meshsimplifier.c src/meshsimplifier.c $(LDLIBS)
	$(B)/test_tsan 200

clean:
	rm -rf $(B)

.PHONY: all test tsan clean
