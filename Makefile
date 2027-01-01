CXX ?= g++
CUDA ?= /usr/local/cuda
NVLIB ?= $(CUDA)/lib64/libnvptxcompiler_static.a
FLAGS = -O3 -std=c++17 -Wall -Wextra -Iinclude -Isrc

ifeq ($(shell uname -s),Darwin)
LIB = libspark.dylib
SHARED = -dynamiclib -Wl,-install_name,@rpath/$(LIB)
else
LIB = libspark.so
SHARED = -shared
endif

PROGRAMS = spark nvbench gpucheck gpuspeed linkcheck test_api_c
.PHONY: all $(PROGRAMS) lib packs bench test test-api test80 test89 test90
all: spark
$(PROGRAMS): %: build/%
lib: build/$(LIB)
build:
	mkdir -p $@

build/spark: src/spark.cpp | build
	$(CXX) $(FLAGS) $< -o $@
build/$(LIB): src/spark.cpp include/spark.h | build
	$(CXX) $(FLAGS) -DSPARK_LIBRARY -fPIC $(SHARED) $< -o $@
build/linkcheck: tests/linkcheck.cpp src/spark.cpp | build
	$(CXX) $(FLAGS) $< -o $@
build/test_api_c: tests/test_api.c include/spark.h build/$(LIB) | build
	$(CC) -std=c99 -Wall -Wextra -Iinclude $< -Lbuild -lspark "-Wl,-rpath,$(CURDIR)/build" -o $@

test: test80 test89 test90 test-api
test80 test89 test90: test%: spark linkcheck
	python3 -m tests.test $*
	./build/linkcheck packs/sm$*.pack tests/fixtures/$*/linked_*.ref
test-api: spark test_api_c
	./build/test_api_c
	python3 -m unittest tests.test_api tests.test_expressions

# CUDA tools are needed only for these optional targets.
packs:
	python3 -m tools.bootstrap
build/nvbench: src/spark.cpp | build
	$(CXX) $(FLAGS) -DNVPTX -I$(CUDA)/include $< $(NVLIB) -lm -ldl -pthread -o $@
build/gpucheck: tests/gpucheck.cpp src/spark.cpp | build
	$(CXX) $(FLAGS) -I$(CUDA)/include $< -lcuda -o $@
build/gpuspeed: benchmarks/gpuspeed.cpp src/spark.cpp | build
	$(CXX) $(FLAGS) -DNVPTX -I$(CUDA)/include $< $(NVLIB) -lcuda -lm -ldl -pthread -o $@
bench: spark nvbench
	python3 -m benchmarks.bench
	python3 -m tools.verify

.PHONY: demos
demos: lib
	python3 -m unittest demos.test_runtime demos.curve.test_curve demos.foldspace.test_fold
	python3 -m demos

.PHONY: curve
ifeq ($(shell uname -s),Darwin)
build/curve.dylib: demos/curve/metal.mm | build
	$(CXX) -std=c++17 -O2 -fobjc-arc -dynamiclib -framework Metal -framework Foundation $< -o $@
curve: build/curve.dylib
endif
curve: lib
	python3 -m demos.curve --open

.PHONY: foldspace
foldspace: lib
	python3 -m demos.foldspace --open
