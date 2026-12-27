# infer-runtime

**A Modern C++20 AI Inference Serving Engine & Edge-Cloud Systems Toolkit**

> Built from scratch in **C++20 (>81% of codebase)** with zero external runtime dependencies: 64-byte cache-line aligned Slab Memory Pool, vLLM-style Paged KV-Cache with content-hashed Prefix Caching & Copy-on-Write, Wait-Free SPSC / Lock-Free MPMC ring buffers, Iteration-Level Continuous Batching Scheduler, INT8 (`Q8_0`) AVX2+FMA quantized kernels & Paged Scaled Dot-Product Attention, non-blocking Linux `epoll` HTTP/SSE serving engine, `pybind11` Python bindings, and a unified zero-dependency Go operations CLI (`inferctl`).

[中文文档 (README_ZH.md)](./README_ZH.md)

---

## Architecture

```mermaid
flowchart LR
    Client["HTTP / SSE Clients
& inferctl bench"] --> Epoll["Linux epoll Server
(non-blocking TCP_NODELAY
+ eventfd wakeup)"]
    Epoll -->|"/v1/completions"| MPMC["Lock-Free MPMC
Ingress Queue
(64B padded slots)"]
    MPMC --> Sched["Continuous Batching
Scheduler
(Prefill + Decode +
Preemption)"]
    Sched <--> KV["Paged KV-Cache Manager
(Prefix Hash Cache +
CoW Fork + LRU Eviction)"]
    KV --> Slab["64B-Aligned Slab Pool
(O(1) Free-List Arena)"]
    Sched --> Kernels["SIMD Quantized Kernels
(Q8_0 AVX2+FMA GEMM +
Online-Softmax Paged Attention)"]
    Sched --> Metrics["Cache-Line-Sharded
Atomics & HDR Histogram
(/v1/metrics)"]
    Py["Python / pybind11
(infer_runtime)"] -.-> KV
    Py -.-> Sched
    Py -.-> Kernels
```

---

## Core Engineering Highlights

| Subsystem | Location | Key Design Details |
|---|---|---|
| **Aligned Slab Pool** | `cpp/include/infer/memory_pool.hpp` | 64-byte cache-line aligned arena (`posix_memalign`), O(1) free-list, eager page fault, double-free protection, zero hot-path heap fragmentation. |
| **Paged KV-Cache** | `cpp/include/infer/kv_cache.hpp` | vLLM-style logical-to-physical block tables, rolling FNV-1a content-hashed **Prefix Caching** with refcounting, zero-copy `fork_sequence` + **Copy-on-Write (CoW)**, and **LRU eviction** under pressure. |
| **Lock-Free Queues** | `cpp/include/infer/lockfree_queue.hpp` | Header-only **Wait-Free SPSC** (shadow head/tail caching) and **Vyukov Bounded MPMC** ring buffers with `alignas(64)` padding and explicit `acquire`/`release` ordering. |
| **Continuous Batching** | `cpp/include/infer/scheduler.hpp` | Iteration-level prefill/decode interleaving within a token budget, KV-block reservation, victim preemption on exhaustion, and TTFT/TPOT latency tracking. |
| **Quantized Kernels** | `cpp/include/infer/quant_kernels.hpp` | `Q8_0` per-group symmetric INT8 quantization (3.56x compression, >42 dB SQNR), tiled `gemm_f32` & `gemm_q8_0` (AVX2+FMA `_mm256_maddubs_epi16`), and FlashAttention-style online-softmax `paged_attention_f32`. |
| **Sharded Telemetry** | `cpp/include/infer/metrics.hpp` | 16x 64B-padded thread-sharded atomic counters + lock-free log-linear HDR microsecond latency histogram exposed via Prometheus & JSON. |
| **Linux Serving Engine** | `cpp/include/infer/server.hpp` | Non-blocking `epoll` + `eventfd` wakeup loop behind a clean `EventLoopBackend` interface (ready for `io_uring` in Phase 2), serving `/v1/completions` (JSON + streaming SSE), `/v1/metrics`, and `/healthz` in a **191 KiB** ELF binary. |
| **Python Bindings** | `python/bindings.cpp` | `pybind11` extension module (`infer_runtime`) releasing the GIL around C++20 scheduler inference. |
| **Unified Ops CLI** | `tools/inferctl/` | Zero-dependency Go binary combining `bench` (HTTP load + A/B regression gate + SVG HTML), `logs` (JSONL tail-latency anomaly detector), `binsize` (ELF section/symbol footprint), and `preflight` (Docker/K8s/systemd/Nginx/TLS/secret audit with SARIF 2.1.0 & HTML). |

---

## Verified Benchmarks

Measured on **8-core Intel Xeon (x86_64, AVX2+FMA)**, GCC 14.2.0 (`-std=c++20 -O3 -march=native`):

### 1. C++20 Engine Micro-Benchmarks (`./build-release/bench_engine`)

| Benchmark | Result | Notes |
|---|---|---|
| `AlignedSlabPool` (64B-aligned 4 KiB alloc+free) | **29.40 Mops/s** | 34.01 ns/op |
| `PagedKVCache` (64-tok prompt prefix-hit alloc+free) | **4.43 Mseq/s** | 400,000 prefix block hits |
| `SPSCQueue` (1P1C wait-free) | **143.08 Mops/s** | `alignas(64)` + shadow indices |
| `MPMCQueue` (4P4C lock-free) | **4.33 Mops/s** | Vyukov per-slot sequence protocol |
| `gemm_f32` (64×512×512, AVX2+FMA) | **33.51 GFLOPS** | 1.00 ms/call |
| `gemm_q8_0` (64×512×512, AVX2+FMA) | **39.26 GFLOPS** | 0.85 ms/call (**1.17× speedup**, cos=**0.99997**, SQNR=**42.4 dB**) |
| `paged_attention_f32` (head_dim=64) | **1.89 µs** (128 tok) / **7.63 µs** (512 tok) / **14.77 µs** (1024 tok) | Max abs error **1.79e-7** vs contiguous reference |

### 2. End-to-End Live Serving (`inferctl bench` → C++20 `infer_server`)

| Endpoint | Concurrency | Throughput | P50 | P95 | P99 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `GET /healthz` | 32 | **103,709.8 req/s** | 0.21 ms | 0.78 ms | 1.33 ms | 0 / 208,298 |
| `POST /v1/completions` (8 tokens/req) | 16 | **17,201.4 req/s** (**137.6K tok/s**) | 0.90 ms | 1.11 ms | 1.39 ms | 0 / 34,419 |

- **Server-side HDR telemetry**: TTFT P99 = **448 µs**, TPOT P99 = **352 µs**, 0 failed requests.
- **ELF footprint (`inferctl binsize`)**: `infer_server` = **191.1 KiB** (`.text` 108.9 KiB).

---

## Sanitizer & Correctness Verification

All C++20 unit, concurrency, numerical accuracy, and live socket tests pass with **0 compiler warnings** (`-Wall -Wextra -Wpedantic`) across three build profiles:

```bash
make test    # Release (-O3 -march=native)
make asan    # AddressSanitizer + UndefinedBehaviorSanitizer (0 leaks, 0 UB)
make tsan    # ThreadSanitizer (0 data races; caught & fixed an early infer_sync request_id race)
make python  # pybind11 live Python verification
```

Go CLI verification:
```bash
cd tools/inferctl && go vet ./... && go test -race -v ./...
```

### macOS (`clang++`) Build Notes

All non-Linux-specific C++20 modules (`AlignedSlabPool`, `PagedKVCache`, `SPSCQueue`/`MPMCQueue`, `quant_kernels`, `ContinuousScheduler`, `test_engine`, `bench_engine`, and `pybind11` bindings) build cleanly on macOS with `clang++` and CMake (the Linux `epoll` server target is automatically gated on `CMAKE_SYSTEM_NAME STREQUAL "Linux"`).

---

## Quick Start

```bash
# 1. Build C++20 engine, tests, benchmarks, Python bindings & inferctl
make all

# 2. Launch the C++20 epoll inference server
./build-release/infer_server --port 8080 --kv-blocks 512 --max-batch 32 --log-json

# 3. Benchmark live completions & inspect ELF footprint
./bin/inferctl bench -url http://127.0.0.1:8080/v1/completions \
  -body '{"prompt":"paged kv cache inference","max_tokens":8,"stream":false}' -c 16 -d 3s
./bin/inferctl binsize -bin ./build-release/infer_server -top 8
./bin/inferctl preflight -dir . --sarif preflight.sarif
```

### Python (`pybind11`) Usage

```python
import infer_runtime as ir

cfg = ir.KVCacheConfig()
cfg.num_blocks = 64
cfg.block_size_tokens = 16
kv = ir.PagedKVCache(cfg)
kv.allocate_sequence(1, list(range(32)))
kv.allocate_sequence(2, list(range(32)))  # 100% prefix cache hit!
print(kv.stats().prefix_hit_blocks)      # -> 2

scfg = ir.SchedulerConfig()
scfg.kv_config = cfg
sched = ir.ContinuousScheduler(scfg)
sched.start()
res = sched.infer_sync("paged kv cache inference", max_new_tokens=8)
print(res.text, f"ttft={res.ttft_us}us")
sched.stop()
```

---

## Roadmap

- **v0.1.0 (Current)**: C++20 core engine, `epoll` HTTP/SSE server, AVX2+FMA `Q8_0` & Paged Attention kernels, `pybind11` bindings, consolidated `inferctl` CLI.
- **Phase 2**: `io_uring` backend (`--backend epoll|io_uring`) + `perf`/flamegraph-guided micro-optimizations.
- **Phase 3**: Red-Team vs Blue-Team adversarial hardening, HTTP/SSE fuzzing, and KV-Cache concurrency torture tests.
- **Phase 4**: Zero-copy `mmap` GGUF/safetensors reader + RadixTree prefix cache.

## License

[MIT](./LICENSE)
