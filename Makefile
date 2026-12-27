CXX ?= g++
CMAKE ?= cmake
JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: all release test bench asan tsan python inferctl clean

all: release inferctl

release:
	$(CMAKE) -S . -B build-release -DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build build-release -j$(JOBS)

test: release
	./build-release/test_engine

bench: release
	./build-release/bench_engine

asan:
	$(CMAKE) -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
		-DINFER_ENABLE_NATIVE_SIMD=OFF -DINFER_BUILD_PYTHON=OFF \
		-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
	$(CMAKE) --build build-asan -j$(JOBS)
	./build-asan/test_engine

tsan:
	$(CMAKE) -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
		-DINFER_ENABLE_NATIVE_SIMD=OFF -DINFER_BUILD_PYTHON=OFF \
		-DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer"
	$(CMAKE) --build build-tsan -j$(JOBS)
	./build-tsan/test_engine

python: release
	PYTHONPATH=./build-release python3 -c "import infer_runtime; print('ISA:', infer_runtime.active_simd_isa())"

inferctl:
	cd tools/inferctl && go build -o ../../bin/inferctl ./cmd/inferctl

clean:
	rm -rf build-release build-asan build-tsan bin
