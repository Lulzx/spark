CXX ?= g++
CUDA ?= /usr/local/cuda
NVLIB ?= $(CUDA)/lib64/libnvptxcompiler_static.a
FLAGS = -O3 -std=c++17 -Wall -Wextra
all: spark sm80.pack
spark: spark.cpp
	$(CXX) $(FLAGS) $< -o $@
sm80.pack: bootstrap.py
	python3 bootstrap.py
nvbench: spark.cpp
	$(CXX) $(FLAGS) -DNVPTX -I$(CUDA)/include $< $(NVLIB) -lm -ldl -pthread -o $@
gpucheck: gpucheck.cpp spark.cpp
	$(CXX) $(FLAGS) -I$(CUDA)/include $< -lcuda -o $@
gpuspeed: gpuspeed.cpp spark.cpp
	$(CXX) $(FLAGS) -DNVPTX -I$(CUDA)/include $< $(NVLIB) -lcuda -lm -ldl -pthread -o $@
linkcheck: linkcheck.cpp spark.cpp
	$(CXX) $(FLAGS) $< -o $@
test: test80 test89 test90 test-api
test80 test89 test90: test%: spark linkcheck
	python3 test.py $*
	./linkcheck sm$*.pack work/$*/linked_*.ref
.PHONY: all bench test test80 test89 test90
bench: all nvbench
	python3 bench.py
	python3 verify.py

ifeq ($(shell uname -s),Darwin)
LIB = libspark.dylib
SHARED = -dynamiclib -Wl,-install_name,@rpath/$(LIB)
else
LIB = libspark.so
SHARED = -shared
endif

.PHONY: lib test-api
lib: $(LIB)
$(LIB): spark.cpp spark.h
	$(CXX) $(FLAGS) -DSPARK_LIBRARY -fPIC $(SHARED) spark.cpp -o $@
test_api_c: test_api.c spark.h $(LIB)
	$(CC) -std=c99 -Wall -Wextra test_api.c -L. -lspark "-Wl,-rpath,$(CURDIR)" -o $@
test-api: spark test_api_c
	./test_api_c
	python3 test_api.py
