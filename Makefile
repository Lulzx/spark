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
test: test80 test89 test90
test80 test89 test90: test%: spark linkcheck
	python3 test.py $*
	./linkcheck sm$*.pack work/$*/linked_*.ref
.PHONY: all bench test test80 test89 test90
bench: all nvbench
	python3 bench.py
	python3 verify.py
