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

- **v0.1.0**: C++20 core engine, `epoll` HTTP/SSE server, AVX2+FMA `Q8_0` & Paged Attention kernels, `pybind11` bindings, consolidated `inferctl` CLI.
- **v0.2.0**: completion-based `io_uring` backend (`--backend epoll|io_uring`, optional `--sqpoll`, registered buffers, epoll fallback), Q8_0 4×4 register-blocked VNNI kernel, cache-line padding of scheduler atomics.
- **v0.3.0**: Red-Team vs Blue-Team adversarial hardening, HTTP/SSE fuzzing, and KV-Cache concurrency torture tests.
- **v0.4.0**: Zero-copy `mmap` GGUF/safetensors reader, RadixTree prefix cache, preemption policies, Q4_0 accuracy harness.
- **v0.5.0**: End-to-end stress matrix (`epoll` vs `io_uring`, concurrency 1/8/32/128, prefix-cache hit-rate sweep) with client-side TTFT/TPOT via `inferctl bench -stream`.

## License

[MIT](./LICENSE)

---

## Phase 2 (v0.2.0): io_uring Backend, Profiling & Kernel Tuning

### io_uring serving backend

`infer_server --backend epoll|io_uring` selects the event loop (default `epoll`). The io_uring backend (`cpp/src/server_uring.cpp`) is **completion-based**: the server submits the I/O itself through the submission queue and reacts to completion-queue entries, instead of `epoll_wait` followed by `recv`/`send` syscalls.

| Mechanism | Detail |
|---|---|
| Accept | `IORING_OP_ACCEPT` multishot on the listening socket; re-armed automatically if the kernel drops multishot. |
| Receive | `IORING_OP_READ_FIXED` into a pool of **1024 × 8 KiB page-aligned registered buffers** (`io_uring_register_buffers`); falls back to plain `recv` into a per-connection scratch buffer when registration fails or the pool is exhausted. |
| Send | Payload is copied into a registered buffer and sent with `IORING_OP_WRITE_FIXED` (stable staging memory, so `write_buf` may grow while a send is in flight); plain `send(MSG_NOSIGNAL)` otherwise. Partial writes are resubmitted. |
| Cross-thread wakeup | Scheduler threads enqueue token/response writes and signal an `eventfd`; a **multishot poll** on that eventfd wakes the loop (same design as epoll). |
| SQPOLL | `--sqpoll` (or `--backend io_uring-sqpoll`) requests `IORING_SETUP_SQPOLL`; if the kernel refuses, the backend retries without SQPOLL. |
| Fallback | If `io_uring_setup` fails (old kernel, seccomp, `kernel.io_uring_disabled`), the server logs the reason and serves with epoll. `INFER_DISABLE_IO_URING=1` forces this path for testing. |
| Shared protocol | Both backends share HTTP/1.1 parsing, SSE streaming and routing (`process_read_buffer` / `dispatch_http_request`). |
| fd lifetime | A connection fd is closed only after all outstanding CQEs for it are reaped, so fd numbers are never reused while the kernel still holds operations on them. Each connection carries a generation id; completions produced by the scheduler for a client that already disconnected are dropped instead of being written to a new client that reused the fd. |

`GET /healthz` reports the active backend (`epoll`, `io_uring`, `io_uring-sqpoll`); the startup log prints details such as `io_uring+sqpoll+registered-buffers` or the fallback reason.

Build dependency: `liburing-dev` (`sudo apt-get install liburing-dev`).

### A/B benchmark: epoll vs io_uring (`inferctl bench`)

Measured on this 8-core Intel Xeon VM (Linux 6.12, io_uring **available**, SQPOLL **available**). `POST /v1/completions`, 8 generated tokens/request, keep-alive; median of 3 rounds × 5 s. TTFT/TPOT are the server-side HDR histogram percentiles (`/v1/metrics?format=json`, bucket upper bounds).

| Workload | Backend | QPS (median) | Lat P50 | Lat P95 | Lat P99 | TTFT P50/P95/P99 (µs) | TPOT P50/P95/P99 (µs) | Errors |
|---|---|---:|---:|---:|---:|---|---|---:|
| completions c=1 | epoll | 10,999 | 0.08 ms | 0.11 ms | 0.15 ms | 8 / 11 / 15 | 1 / 2 / 3 | 0 |
| completions c=1 | io_uring | **11,597** | 0.07 ms | 0.10 ms | 0.13 ms | 7 / 11 / 13 | 1 / 2 / 3 | 0 |
| completions c=1 | io_uring+sqpoll | 9,859 | 0.09 ms | 0.12 ms | 0.14 ms | 7 / 11 / 14 | 1 / 2 / 3 | 0 |
| completions c=8 | epoll | 36,942 | 0.19 ms | 0.31 ms | 0.45 ms | 19 / 38 / 52 | 14 / 30 / 42 | 0 |
| completions c=8 | io_uring | **38,455** | 0.19 ms | 0.29 ms | 0.47 ms | 19 / 32 / 44 | 14 / 27 / 38 | 0 |
| completions c=8 | io_uring+sqpoll | 36,111 | 0.20 ms | 0.32 ms | 0.52 ms | 18 / 34 / 48 | 13 / 29 / 40 | 0 |
| completions c=32 | epoll | **42,955** | 0.70 ms | 1.05 ms | 1.30 ms | 352 / 496 / 640 | 36 / 64 / 88 | 0 |
| completions c=32 | io_uring | 41,572 | 0.71 ms | 1.11 ms | 1.35 ms | 336 / 512 / 672 | 36 / 68 / 92 | 0 |
| completions c=32 | io_uring+sqpoll | 37,729 | 0.78 ms | 1.22 ms | 1.62 ms | 336 / 544 / 704 | 38 / 76 / 104 | 0 |
| completions c=64 | epoll | **43,013** | 1.47 ms | 2.01 ms | 2.41 ms | 1088 / 1472 / 1664 | 36 / 64 / 84 | 0 |
| completions c=64 | io_uring | 42,821 | 1.42 ms | 2.06 ms | 2.42 ms | 1088 / 1472 / 1664 | 36 / 68 / 84 | 0 |
| completions c=64 | io_uring+sqpoll | 41,031 | 1.44 ms | 2.22 ms | 2.78 ms | 1024 / 1600 / 1856 | 36 / 72 / 96 | 0 |
| `GET /healthz` c=8 | epoll | 98,550 | 0.06 ms | 0.13 ms | 0.30 ms | – | – | 0 |
| `GET /healthz` c=8 | io_uring | **106,482** | 0.06 ms | 0.11 ms | 0.23 ms | – | – | 0 |
| `GET /healthz` c=8 | io_uring+sqpoll | 86,455 | 0.07 ms | 0.13 ms | 0.37 ms | – | – | 0 |
| `GET /healthz` c=32 | epoll | 114,713 | 0.20 ms | 0.58 ms | 1.10 ms | – | – | 0 |
| `GET /healthz` c=32 | io_uring | 106,686 | 0.25 ms | 0.48 ms | 1.06 ms | – | – | 0 |
| `GET /healthz` c=32 | io_uring+sqpoll | **120,161** | 0.19 ms | 0.50 ms | 1.13 ms | – | – | 0 |

**Honest reading:** on this loopback, single-process setup the two backends are within run-to-run noise of each other (roughly ±5–10%). io_uring is slightly ahead at low concurrency (c=1, c=8) and on `/healthz` c=8; epoll is slightly ahead for completions at c=32/64. The workload is dominated by the scheduler/model step and HTTP parsing rather than syscall overhead, and SQPOLL costs an extra kernel polling thread (see `perf` below), which hurts on an 8-core box shared with the load generator. io_uring's advantage is expected to grow with many connections and higher syscall rates.

### Profiling

`perf` is installed (6.12), but **hardware PMU events are not available** in this VM (`perf stat -e cycles` → `<not supported>`), and software `context-switches` always reads 0 here, so cache-miss data comes from `valgrind --tool=cachegrind` and CPU usage from `perf stat -e task-clock` attached to the server process during a 5 s `inferctl bench` run (c=32, completions):

| Backend | Throughput | Server task-clock | CPUs utilized by server |
|---|---:|---:|---:|
| epoll | 43,649 req/s | 7,346 ms | 1.46 |
| io_uring | 43,193 req/s | 7,583 ms | 1.51 |
| io_uring+sqpoll | 39,251 req/s | 11,149 ms | 2.22 |

(`/healthz` c=32: epoll 94,330 req/s / 4,532 ms; io_uring 104,288 req/s / 4,534 ms; io_uring+sqpoll 92,816 req/s / 6,303 ms.)

### Q8_0 micro-kernel tuning

The v0.1.0 `gemm_q8_0` computed one dot product per output, re-reading the activation row for every weight row and reducing horizontally once per block-loop. v0.2.0 uses:

- **4×4 register blocking** (with 4×1, 1×4 and 1×1 tails): 16 float accumulators kept in YMM registers; each activation block is loaded once per 4 weight rows and each weight block once per 4 activation rows. The M=1 decode path uses a 1×4 tile.
- **VNNI**: when `__AVXVNNI__` or `__AVX512VNNI__`+`__AVX512VL__` is available (this CPU has `avx_vnni` and `avx512_vnni`), the int8 dot uses one `vpdpbusd` instead of `vpmaddubsw`+`vpmaddwd`. 256-bit lanes are used because one Q8_0 block is exactly 32 int8 values.
- **Software prefetch** of weight blocks 6 blocks ahead (helps large-K shapes).
- **Thread-local scratch** for quantized activations (no heap allocation per GEMM call).
- The scheduler's hot atomics (`running_`, `next_req_id_`, `active_sequences_`) are now each `alignas(64)`.

Before/after, best of 7 runs, same process, old kernel = v0.1.0 source compiled with identical flags:

| Shape (M×N×K) | v0.1.0 | v0.2.0 | Speedup |
|---|---:|---:|---:|
| 1×128×64 (decode) | 24.56 GFLOPS | 35.55 GFLOPS | **1.45×** |
| 1×192×64 | 27.18 GFLOPS | 41.03 GFLOPS | **1.51×** |
| 16×128×64 | 24.66 GFLOPS | 34.39 GFLOPS | **1.39×** |
| 64×512×512 | 43.61 GFLOPS | 61.90 GFLOPS | **1.42×** |
| 63×511×512 (tail tiles) | 44.37 GFLOPS | 61.30 GFLOPS | **1.38×** |
| 128×1024×1024 | 47.60 GFLOPS | 68.40 GFLOPS | **1.44×** |
| 1×4096×4096 | 33.20 GFLOPS | 48.12 GFLOPS | **1.45×** |

Outputs match the v0.1.0 kernel within 3.1e-5 (float rounding order). Isolating the ISA: the same register-blocked kernel without VNNI reaches 53.94 GFLOPS vs 61.81 GFLOPS with VNNI at 64×512×512 (**1.15×** from VNNI). Disabling prefetch changes 64×512×512 by ~0% but costs ~8% at 1×4096×4096.

Cachegrind (AVX2-only builds, because Valgrind 3.24 cannot decode the EVEX-encoded VNNI instructions):

| Shape | Metric | v0.1.0 | v0.2.0 |
|---|---|---:|---:|
| 64×512×512 ×20 | Instructions | 202,150,069 | 144,349,540 (−29%) |
| | D1 read misses | 5,982,900 | 1,558,637 (−74%) |
| | Conditional branch misses | 810,566 | 154,379 (−81%) |
| 1×128×64 ×20000 | Instructions | 180,294,614 | 126,061,895 (−30%) |
| | Conditional branch misses | 453,802 | 133,936 (−70%) |
| 128×1024×1024 ×4 | Instructions | 318,681,761 | 235,242,356 (−26%) |
| | D1 read misses | 9,558,609 | 2,480,833 (−74%) |

False-sharing micro-benchmark (`bench_engine`, 3 atomics packed in one line vs `alignas(64)`):

| Threads | Packed | Padded `alignas(64)` | Speedup |
|---:|---:|---:|---:|
| 1 | 176.25 Mops/s | 176.57 Mops/s | 1.00× |
| 2 | 55.58 Mops/s | 352.71 Mops/s | **6.35×** |
| 3 | 53.43 Mops/s | 525.58 Mops/s | **9.84×** |
| 8 | 50.16 Mops/s | 133.19 Mops/s | **2.66×** |

### Bugs found and fixed in Phase 2

- **SIGPIPE crash**: `io_uring` `WRITE_FIXED` cannot pass `MSG_NOSIGNAL`; clients disconnecting during SSE streaming killed the whole test process (exit 141). Fixed by ignoring `SIGPIPE` at server start.
- **Stale completion after fd reuse** (pre-existing, affected epoll too): scheduler callbacks captured the client fd; if that client disconnected and the fd number was reused, its remaining tokens were written to the new client (observed as an SSE fragment on a `/healthz` response). Fixed with per-connection generation ids.
- **EINTR in test client**: the test reader treated `recv` interrupted by a signal as EOF; fixed to retry.

```bash
./build-release/infer_server --port 8080 --backend io_uring          # completion-based io_uring
./build-release/infer_server --port 8080 --backend io_uring --sqpoll # + kernel SQ polling thread
./build-release/infer_server --port 8080 --backend epoll            # readiness-based epoll (default)
```

## Security hardening / Red-Blue (v0.3.0)

Phase 3 attacked the HTTP/SSE server (both `epoll` and `io_uring` backends), the KV-cache / memory pool / queues, the Q8_0 kernels and `inferctl`, then fixed every real issue and added permanent regression tests (`cpp/tests/test_adversarial.cpp`, `tools/inferctl/internal/preflight/redteam_test.go`).

### Bugs found and fixed

| # | Component | Issue (reproduced on v0.2.0) | Fix |
|---|---|---|---|
| 1 | HTTP server | No idle/header timeout: an idle or slow partial-header (slowloris) connection was held open indefinitely (v0.2.0: partial request still open after 3 s client timeout). | `idle_timeout_ms` (30 s), `header_timeout_ms` (15 s, not reset by dripped bytes) and `request_timeout_ms` (60 s) -> `408 Request Timeout` and close. |
| 2 | HTTP parser | `Content-Length: -1` was parsed with `strtoull` (wraps to 2^64-1) and the request was answered `200 OK`; duplicate/conflicting `Content-Length` silently used the last value; no validation of request line, header names, bare LF/CR, obs-fold. | Strict bounded parser (`cpp/src/http_parser.cpp`): invalid/overflowing/conflicting Content-Length -> `400`, unsupported version -> `505`. |
| 3 | HTTP parser | `Transfer-Encoding: chunked` was ignored (body treated as empty, chunk bytes left in the buffer). | Chunked decoding with overflow checks, trailers, 413 on oversized decoded bodies; TE+CL -> `400`; unsupported codings -> `501`. |
| 4 | HTTP parser | Header size only bounded by the 1 MiB buffer cap, answered `413`. | Header limit 16 KiB / 100 fields -> `431`; body limit 1 MiB -> `413`. |
| 5 | JSON handling | Request body was not validated: `not json` returned `200 OK`; fields were extracted by substring search (a nested `"max_tokens"` could match); negative `max_tokens` silently fell back to the default. | Strict RFC 8259 parser with depth limit 64 (`cpp/src/json_request.cpp`); invalid JSON, too-deep nesting, negative/non-integer `max_tokens` -> `400`; huge integers saturate and are clamped to 128. |
| 6 | Prefix cache | Prefix-cache hits were keyed only by the 64-bit block hash; content was never compared, so a hash collision would alias KV blocks of different token prefixes. | Each cached block stores its full prefix tokens; a hit requires content equality. Collisions are counted in `prefix_hash_collisions`. Test forces collisions with `prefix_hash_hook`. |
| 7 | KV cache | `write_kv` released the mutex before copying into the physical block, so a concurrent `free_sequence` could recycle the block before the write (lock-scope bug found by inspection; TSan did not report it because no test raced those calls). | Copy performed while holding the mutex. |
| 8 | Memory pool / KV cache | Block-size products (`num_blocks * stride`, layers*heads*...) were not checked for `size_t` overflow; on v0.2.0 extreme configs failed with allocation failure rather than corruption, but indices are 32-bit. | Overflow checks reject impossible configurations with `std::invalid_argument`; block counts must fit the 32-bit index range. |
| 9 | Q8_0 quantization | NaN/Inf inputs produced a non-finite scale (Inf input -> `scale = inf`) and relied on out-of-range float-to-int conversion. | Non-finite values are excluded from the scale; NaN -> 0, +/-Inf -> +/-block max; outputs stay finite. |
| 10 | inferctl preflight | Rule bypasses: Dockerfile `USER 0` / `USER 0:0` not reported as root; k8s `privileged:true`, `privileged: True`; nginx `ssl_protocols TLSv1.0`. | Numeric root detection and last-USER-wins; case/space tolerant k8s regexes; TLSv1.0/TLSv1.1/SSLv3 token matching. |
| 11 | inferctl preflight | A FIFO in the scan tree blocked `os.ReadFile` forever (scan hang); the 2 MiB limit was checked only after reading the whole file, and a symlink's own size was used, so a symlink to a huge file was read fully. | Non-blocking open, regular-file check on the opened target, bounded read. Symlink loops did not hang (WalkDir does not follow them). |
| 12 | inferctl logs | A line > 4 MiB made `bufio.Scanner` fail with `token too long`, aborting the whole analysis. | Lines are read with `bufio.Reader`; lines > 4 MiB are skipped and counted in `oversized_lines`; analysis continues. Lines > 1 MB and < 4 MB already worked. |
| 13 | inferctl binsize | A FIFO argument blocked forever in `elf.Open`. | Non-regular files are rejected with an error. Symlink loops already failed cleanly (`too many levels of symbolic links`). |

XSS: `preflight` and `bench` HTML reports already escaped all user-controlled strings with `html.EscapeString`; tests with `<script>`, `<img onerror>`, `<svg onload>` and attribute-breaking payloads were added and pass. No XSS was found.

Not reproduced / no issue found: connection storms (3000 connects with abrupt RST and partial requests, 500 concurrent idle connections) left both backends responsive; refcount underflow / double free were already guarded; MPMC/SPSC queue torture (4 producers x 4 consumers x 50k) was correct; deeply nested JSON could not overflow the stack before because the old extractor was not recursive (it is now depth-limited anyway).

### Fuzzing

| Target | Engine | Time | Executions | Crashes |
|---|---|---:|---:|---:|
| `fuzz_http_parser` (HTTP parser + chunked decoder) | clang 19 libFuzzer + ASan + UBSan | 31 s | 2,503,907 | 0 |
| `fuzz_json` (JSON validator + completions extraction) | clang 19 libFuzzer + ASan + UBSan | 31 s | 1,504,937 | 0 |
| `FuzzLogsAnalyze` | go test -fuzz | 8 s | 498,026 | 0 |
| `FuzzPreflightRenderHTML` | go test -fuzz | 8 s | 78,011 | 0 |
| `FuzzBinsize` | go test -fuzz | 8 s | 91,462 | 0 |
| `FuzzPreflightScan` | go test -fuzz | 8 s | 64,713 | 0 |

Build the C++ fuzzers with `clang++ -std=c++20 -fsanitize=fuzzer,address,undefined -Icpp/include cpp/fuzz/fuzz_http_parser.cpp cpp/src/http_parser.cpp cpp/src/json_request.cpp -o build-fuzz/fuzz_http_parser`.

### Verification and performance

Release (`-O3 -march=native -Wall -Wextra -Wpedantic`) builds with 0 warnings; all tests pass in Release, ASan+UBSan and TSan; pybind11 module imports; `go vet ./...` and `go test -race ./...` pass.

`inferctl bench` completions (8 tokens), median of 3 x 5 s, measured back-to-back against the v0.2.0 binary on the same machine:

| completions | v0.2.0 epoll | v0.3.0 epoll | v0.2.0 io_uring | v0.3.0 io_uring |
|---|---:|---:|---:|---:|
| c=8 | 36,594 | 36,856 | 35,216 | 35,717 |
| c=32 | 40,056 | 38,153 | 38,373 | 40,410 |
| c=64 | 44,190 | 41,800 | 40,286 | 40,780 |

Differences are within run-to-run noise (individual runs ranged from ~32k to ~45k req/s); 0 errors.

## Phase 4: Zero-Copy Model Loaders, RadixTree Prefix Cache, Preemption & Quantization Accuracy (v0.4.0)

### 1. Zero-Copy `mmap` GGUF v2/v3 & Safetensors Readers
- **`cpp/include/infer/model_loader.hpp`**, **`cpp/src/gguf_loader.cpp`**, **`cpp/src/safetensors_loader.cpp`**: POSIX read-only `mmap` RAII wrapper (`MmapFile`, rejects non-regular files like directories/FIFOs via `S_ISREG`) backing zero-copy `std::span<const std::uint8_t>` tensor views for both GGUF (v2/v3) and Safetensors.
- **Untrusted-input hardening**: checked little-endian reads, overflow-checked dimension/offset arithmetic, bounds caps on tensor/KV/array counts and nesting depth, duplicate key/tensor rejection, strict alignment validation (`general.alignment` power-of-two in GGUF; dtype alignment in Safetensors), exact byte-size verification, and interval-sort overlap rejection.
- **Fixture generator & fuzzing**: `scripts/gen_test_fixtures.py` generates tiny valid GGUF v2/v3 and Safetensors files; two libFuzzer targets (`cpp/fuzz/fuzz_gguf.cpp`, `cpp/fuzz/fuzz_safetensors.cpp`) compiled with clang 19 + ASan + UBSan:

| Target | Engine | Duration | Executions | New corpus | Crashes |
|---|---|---:|---:|---:|---:|
| `fuzz_gguf` | clang 19 libFuzzer + ASan + UBSan | 31 s | 3,451,701 | 1,459 | 0 |
| `fuzz_safetensors` | clang 19 libFuzzer + ASan + UBSan | 31 s | 3,936,002 | 4,810 | 0 |

### 2. SGLang-Style RadixTree Prefix Cache & vLLM-Style Preemption
- **`PrefixCacheMode::Radix`** (default in `PagedKVCache`, with `PrefixCacheMode::Hash` retained for A/B comparison and forced-collision testing): compressed token-sequence radix tree over KV blocks with exact token-block equality, automatic edge splitting on partial matches, per-node active reference tracking, and **leaf-first LRU eviction** so hot shared prefixes are preserved under KV pressure.
- **vLLM-style preemption policies** (`PreemptionPolicy::Recompute` and `PreemptionPolicy::SwapOut`):
  - **Recompute**: frees victim KV blocks under pressure and replays prompt + already-KV'd generated tokens on resume without re-emitting already-streamed tokens.
  - **SwapOut**: copies victim KV blocks to a bounded host swap buffer (`swap_out_sequence` / `swap_in_sequence`), falling back to recompute if `swap_space_blocks` is exhausted.
  - **Fixes made**: causal attention limit (`causal_limit = token_pos + 1`) in `paged_attention_f32` and preserving `generated_tokens` across preemption guarantee **bit-for-bit identical output tokens** between uninterrupted runs, `Recompute`, and `SwapOut`.
- **Concurrency torture**: 8-thread `test_radix_concurrency_torture` (overlapping prefixes, splits, forks, CoW, swaps, and evictions) passes cleanly under Release, ASan+UBSan, and TSan (0 data races).

### 3. Prefix Cache A/B (Hash vs RadixTree) & Preemption Benchmarks
Measured via `./build/bench_engine` (Release `-O3 -march=native`, median of 5 runs):

| Workload (10,000 reqs) | Hash (Kseq/s) | Hash hit rate | Radix (Kseq/s) | Radix hit rate | Speedup |
|---|---:|---:|---:|---:|---:|
| Pressure (64 blks, 128-tok sys + 64-tok suf) | 828.16 | 61.37% | **1,630.55** | **62.15%** | **1.97×** |
| Long prefix (256 blks, 384-tok sys + 128-tok suf) | 304.84 | 98.42% | **1,705.13** | 98.42% | **5.59×** |

Preemption cost (16 concurrent requests × 32 generated tokens, `hidden_dim=128`, median of 5 runs):

| Policy | KV blocks | Median wall time | Throughput | Preemptions (swaps) | Overhead vs baseline |
|---|---:|---:|---:|---:|---:|
| No preemption (baseline) | 256 | 5.62 ms | 91,154 tok/s | 0 (0) | 1.00× |
| `PreemptionPolicy::Recompute` | 64 | 7.00 ms | 73,181 tok/s | 8 (0) | 1.25× |
| `PreemptionPolicy::SwapOut` | 64 | 5.53 ms | 92,542 tok/s | 8 (8) | 0.99× |

### 4. Quantization Accuracy Harness (Q8_0 vs Q4_0)
Implemented `BlockQ4_0` (32-element symmetric 4-bit block, 20 B = 6.4× compression vs FP32, with NaN/Inf sanitization) alongside `BlockQ8_0` (36 B = 3.56× compression). Measured over `[512×512]` synthetic weight tensors (`gaussian` $\mathcal{N}(0, 0.02)$, `heavy_tailed` Student-t df=3, `outliers` Gaussian + 0.5% 15× outliers):

| Distribution | Q8_0 cos | Q8_0 SQNR | Q8_0 max / mean err | Q4_0 cos | Q4_0 SQNR | Q4_0 max / mean err |
|---|---:|---:|---:|---:|---:|---:|
| `gaussian` | 0.999986 | 45.42 dB | 3.85e-04 / 8.98e-05 | 0.995306 | 20.24 dB | 6.95e-03 / 1.63e-03 |
| `heavy_tailed` | 0.999965 | 41.58 dB | 5.82e-03 / 2.03e-04 | 0.989574 | 16.75 dB | 7.92e-02 / 3.63e-03 |
| `outliers` | 0.999953 | 40.24 dB | 4.14e-03 / 1.47e-04 | 0.988116 | 16.21 dB | 5.80e-02 / 2.52e-03 |

Cumulative 4-layer Transformer block drift (`attn_qkv 256→768` → `attn_out 768→256` → `ffn_up 256→512` → `ffn_down 512→256`, batch=16) at final `ffn_down` output:
- `gaussian`: Q8_0 cos = 0.999884 (36.33 dB) | Q4_0 cos = 0.981125 (14.07 dB)
- `heavy_tailed`: Q8_0 cos = 0.999805 (34.08 dB) | Q4_0 cos = 0.962662 (11.12 dB)
- `outliers`: Q8_0 cos = 0.999725 (32.59 dB) | Q4_0 cos = 0.953348 (10.30 dB)

*Note on perplexity*: Perplexity is intentionally omitted because this repository ships no pretrained LLM weights or evaluation corpus; computing perplexity on random synthetic weights would not be meaningful.


---

## Phase 5 (v0.5.0): End-to-End Stress Matrix, Streaming TTFT/TPOT Benchmarking

### Streaming benchmark mode in `inferctl bench`

`inferctl bench -stream` drives `POST /v1/completions` with `"stream":true` and parses the SSE token events on the client:

- **TTFT**: time from just before the request is sent until the first `data:` token event arrives.
- **TPOT**: per request, (last token event time - first token event time) / (tokens - 1).
- `-bodies-file prompts.jsonl` sends newline-delimited request bodies round-robin, which is how the prefix-cache workloads below vary the prompt per request.
- A stream that ends without `data: [DONE]`, carries an error event, or returns a non-200 status is counted as an error.

```bash
./bin/inferctl bench -stream -url http://127.0.0.1:8080/v1/completions \
  -body '{"prompt":"paged kv cache inference","max_tokens":32,"stream":true}' -c 8 -d 5s
```

### Reproducing the stress matrix

```bash
scripts/stress_matrix.sh
# overrides: BACKENDS="epoll io_uring" CONCURRENCIES="1 8 32 128" HITS="0 50 90" RUNS=5 DURATION=5s WARMUP=2s
```

The script builds the Release server and `inferctl`, generates deterministic workloads with `scripts/gen_prefix_prompts.py` (prompts are chosen so that each word maps to an exact token id), restarts `infer_server` for every matrix cell, and writes `bench/results/stress_raw.{csv,json}`, `bench/results/stress_summary.csv`, `bench/results/environment.txt` and [`docs/STRESS_REPORT.md`](./docs/STRESS_REPORT.md).

### Results (median of 5 rounds x 5 s per cell)

8-core Intel Xeon VM, loopback, 128-token prompts, 32 generated tokens, streaming SSE, `--kv-blocks 512 --max-batch 16`. Full tables, including P50/P95 and run-to-run spread, are in the stress report.

| Prefix workload (measured hit rate) | Conc. | epoll QPS | io_uring QPS | epoll TTFT P99 (ms) | io_uring TTFT P99 (ms) | epoll TPOT P99 (ms) | io_uring TPOT P99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0% (0.0%) | 1 | 1,363.5 | 1,426.3 | 0.77 | 0.71 | 0.009 | 0.009 |
| 0% (0.0%) | 8 | 1,780.5 | 1,714.9 | 3.98 | 4.05 | 0.168 | 0.174 |
| 0% (0.0%) | 32 | 1,894.3 | 1,947.5 | 14.93 | 13.70 | 0.356 | 0.330 |
| 0% (0.0%) | 128 | 1,907.2 | 1,919.7 | 71.85 | 70.36 | 0.335 | 0.315 |
| 50% (49.6-50.2%) | 1 | 1,403.5 | 1,337.1 | 0.76 | 0.80 | 0.009 | 0.009 |
| 50% (49.6-50.2%) | 8 | 1,676.7 | 1,711.2 | 4.22 | 4.16 | 0.170 | 0.180 |
| 50% (49.6-50.2%) | 32 | 1,945.7 | 1,927.5 | 12.76 | 13.61 | 0.311 | 0.331 |
| 50% (49.6-50.2%) | 128 | 1,879.0 | 1,951.7 | 73.42 | 68.91 | 0.316 | 0.287 |
| 90% (89.9-90.1%) | 1 | 1,348.6 | 1,391.2 | 0.75 | 0.80 | 0.010 | 0.010 |
| 90% (89.9-90.1%) | 8 | 1,778.5 | 1,746.9 | 3.91 | 4.05 | 0.166 | 0.173 |
| 90% (89.9-90.1%) | 32 | 1,986.7 | 1,935.8 | 11.92 | 13.29 | 0.282 | 0.326 |
| 90% (89.9-90.1%) | 128 | 1,975.8 | 1,894.0 | 65.54 | 79.14 | 0.298 | 0.319 |

Across all 120 measured rounds: 1,043,551 successful requests, 0 client errors, 0 server-side failures, 0 KV preemptions.

**Reading the numbers honestly**

- io_uring / epoll median QPS is between 0.95x and 1.05x across the 12 matched cells, within the measured run-to-run spread (2.5%-16.4%). Neither backend is consistently faster on this loopback workload, which is dominated by prefill/decode compute on the single scheduler thread.
- Throughput saturates at roughly 1.9k-2.0k requests/s (about 60k output tokens/s) from concurrency 8 upward; higher concurrency mainly increases TTFT through queueing (P99 about 0.7-0.8 ms at c=1 vs 66-79 ms at c=128).
- Raising the measured prefix-cache hit rate from 0% to about 90% changes QPS by -2.5% to +4.9%. The prefix cache reuses KV blocks, but prefill is still computed for every prompt token, so cached prefixes do not reduce prefill compute in this version.

### Limitations

- One 8-vCPU VM runs both the server and the load generator; loopback TCP only.
- Synthetic deterministic Q8_0 weights and a simple word tokenizer: results describe the serving/scheduling/KV path, not real-model or GPU performance.
- SSE streaming responses close the connection after `[DONE]`, so these numbers are not directly comparable with the keep-alive, non-streaming tables above.
- io_uring and SQPOLL were both available on this kernel; SQPOLL is not part of the Phase 5 matrix.

---

## Phase 6: Real Pretrained LLM Integration (SmolLM2-135M) & True Prefix-Cache Skipping (v0.6.0)

Phase 6 closes the two biggest gaps left after Phase 5: running a **real pretrained open-weight decoder-only LLM** loaded via the repo's zero-copy `SafetensorsFile` reader, and making RadixTree prefix-cache hits **actually skip prefill recomputation** instead of only reusing KV block memory.

### 1. Real Model & Tokenizer Architecture
- **Model**: [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (Apache-2.0, `LlamaForCausalLM`: 30 layers, `hidden_size=576`, `intermediate_size=1536`, 9 Q heads / 3 KV heads 3:1 GQA, `head_dim=64`, `vocab_size=49152`, `rms_norm_eps=1e-5`, `rope_theta=100000`, tied LM head, 257 MB BF16 safetensors).
- **Zero-dependency ByteLevel BPE Tokenizer** (`cpp/include/infer/tokenizer.hpp`, `cpp/src/tokenizer.cpp`): loads Hugging Face `tokenizer.json` directly, implementing `Digits(individual_digits=true)`, GPT-2 regex pre-tokenization, byte-to-unicode mapping, BPE rank merges, and special/added tokens.
- **Llama Transformer Engine** (`cpp/include/infer/llama_model.hpp`, `cpp/src/llama_model.cpp`): loads BF16/F16/F32 tensors through `SafetensorsFile::open()` (POSIX `mmap`), implements RMSNorm, half-split RoPE, GQA Paged Attention over `PagedKVCache`, SwiGLU MLP, tied LM head, batched prefill GEMM, row-parallel multi-threading (`--threads`), and selectable `--quant f32|q8_0`.
- **CLI & Server**:
  ```bash
  ./scripts/download_model.sh                          # downloads SmolLM2-135M into models/ (gitignored)
  ./build-release/infer_server --model-dir models/SmolLM2-135M --quant q8_0 --threads 8 --port 8080
  ```
  Synthetic Q8_0 benchmark mode remains the default when `--model-dir` is omitted.

### 2. Reference Accuracy vs. Hugging Face Transformers (FP32)
Verified with `scripts/verify_reference.py` against `transformers 5.27.1` / `torch 2.16.0+cpu` on 4 prompts (including digits, contractions, and multiline/tab text) plus perplexity on a 168-token public-domain passage (Gettysburg Address):

| Mode | Tokenizer Exact Match | Logits Max Abs Err | Logits Min Cosine | Greedy Match (4×24 tok) | Gettysburg PPL (168 tok) |
|---|---:|---:|---:|---:|---:|
| Hugging Face FP32 (ref) | — | 0 | 1.00000000 | 96 / 96 | 9.7501 |
| `infer-runtime` **F32** | **100% (4/4)** | **3.7e-5** | **0.99999988** | **96 / 96 (100%)** | **9.7502** (`Δ = 0.0001`) |
| `infer-runtime` **Q8_0** | **100% (4/4)** | 0.7349 | 0.99902743 | 75 / 96 | **9.8538** (`Δ = +0.1037`) |

Sample greedy completion (`SmolLM2-135M`, F32):
- Prompt: `"In computer science, a hash table is a data structure that"`
- Output: `" stores a set of keys and their associated values. The key is the unique identifier for each element in the set, while"`

### 3. True Prefix-Cache Skipping & Measured Speedup
- `PagedKVCache` now tracks per-physical-block `kv_ready` state (reset on fresh allocation/eviction, set via `mark_kv_ready()` after KV writes and on `swap_in_sequence()`) and exposes `ready_prefix_tokens(seq_id)`.
- `ContinuousScheduler` queries `ready_prefix_tokens(seq_id)` before prefill and only runs the model on the uncached suffix `[start_pos, n)`. When 100% of the prompt is already cached (`cached == n`), it sets `start_pos = n - 1` and `write_kv = false` so logits for the last token are computed without mutating shared cached KV blocks.
- Skipped tokens are tracked in `infer_prefix_skipped_tokens_total` (`/v1/metrics`) and `usage.cached_prompt_tokens` (`/v1/completions`).

Measured via `./build-release/bench_real_model --mode bench_prefix --threads 8` (6 requests sharing a 128-token system prefix out of 885 total prompt tokens, 16 generated tokens each; 768/885 = **86.8%** prompt tokens skipped):

| Mode | Prefix Cache | Skipped Tokens | Mean TTFT | TTFT Speedup | Mean Latency | Gen Throughput | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|
| **F32** | OFF | 0 / 885 | 322.52 ms | 1.00× | 607.05 ms | 26.32 tok/s | — |
| **F32** | **ON (Radix)** | **768 / 885** | **86.77 ms** | **3.72× (-73.1%)** | **361.69 ms** | **44.14 tok/s (+67.7%)** | **YES (100%)** |
| **Q8_0** | OFF | 0 / 885 | 184.12 ms | 1.00× | 338.50 ms | 47.16 tok/s | — |
| **Q8_0** | **ON (Radix)** | **768 / 885** | **44.81 ms** | **4.11× (-75.7%)** | **187.58 ms** | **84.96 tok/s (+80.2%)** | **YES (100%)** |

### 4. Verification & Honest Limitations
- **Verification**: Release (0 warnings under `-Wall -Wextra -Wpedantic`), **ASan+UBSan**, and **TSan** all pass 29/29 tests including `test_prefix_skipping_synthetic_equivalence` (partial hit, 100% full-prompt hit, 4-thread concurrency, eviction, Recompute & SwapOut preemption) and `test_real_model_smollm2_end_to_end` (auto-skips cleanly when weights are absent); `pybind11` module and `inferctl` (`go vet`, `go test -race`) pass.
- **Current limitations**: CPU-only execution (no CUDA/GPU backend yet); greedy argmax decoding only (no temperature/top-p/top-k sampling yet); batched prefill GEMM operates within a single sequence rather than fusing decode steps across multiple concurrent sequences into a single batched GEMM.

---

## Phase 7: Cross-Sequence Batched Decode, Chunked Prefill & Reproducible Sampling (v0.7.0)

Phase 7 fuses decode steps across concurrent real-model sequences into a single batched forward pass so projections, MLP, and LM head share weight reads across sequences, adds optional chunked prefill, and introduces full sampling controls with strict parameter validation.

### 1. Cross-Sequence Batched Decode & Chunked Prefill
- **Fused Batched Decode** (`LlamaModel::forward_decode_batch` in `cpp/src/llama_model.cpp`, wired into `ContinuousScheduler::execute_step`):
  - All decode-ready sequences in a scheduler step execute Q/K/V/O projections, SwiGLU MLP, and LM head in a single batched `M = B` GEMM call, sharing weight reads across sequences while running per-sequence RoPE, KV writes, and parallel per-sequence GQA Paged Attention (`B × num_heads` work items).
  - Upgraded `LlamaModel::linear_forward` to split output rows `N` across `--threads` for both `M == 1` and `M > 1`, keeping all cores utilized while reusing each loaded weight slice across all `B` tokens.
  - Enabled by default (`--no-batched-decode` disables it for A/B comparison).
- **Optional Chunked Prefill** (`--prefill-chunk-size <N>`): bounds the number of prompt tokens processed per scheduler step so long prompts interleave cleanly with active decodes.

### 2. Sampling, Stop Sequences & Strict Validation
- **Sampling Engine** (`cpp/include/infer/sampling.hpp`, `cpp/src/sampling.cpp`):
  - Supports `temperature` (default `0.0` = greedy argmax), `top_k`, `top_p` (nucleus), `repetition_penalty` (CTRL/HF formulation), `stop` (string or array of up to 16 non-empty strings, max 256 bytes each), and per-request `seed`.
  - **Preemption-reproducible seeded sampling**: derives each step's uniform draw deterministically from `SplitMix64(seed ^ SplitMix64(step_index))`, guaranteeing bit-for-bit identical sampled tokens across `Recompute` and `SwapOut` preemptions and independent of batching order.
  - **Strict validation**: invalid types or out-of-range values (`temperature < 0`, `top_k < 0`, `top_p <= 0 || top_p > 1`, `repetition_penalty <= 0`, invalid `stop` or negative `seed`) are rejected by `parse_completion_json` / `validate_sampling_params` with HTTP `400 Bad Request`.

### 3. Correctness & Interleaved Batched Decode Benchmarks (`SmolLM2-135M`, 8 threads)
- **HF F32 Reference Agreement** (`scripts/verify_reference.py`): unchanged — 100% exact tokenizer match, `max_abs_err = 3.7e-5`, `min_cos = 0.99999988`, 96/96 exact greedy tokens, Gettysburg Address perplexity `9.7502` vs HF `9.7501`.
- **Batched vs. Single-Sequence Equivalence**: 100% bit-for-bit identical greedy token IDs across all concurrency levels (`c = 1, 2, 4, 8`) in both F32 and Q8_0.

Measured via `./build-release/bench_real_model --mode bench_batched_decode --threads 8 --max-new-tokens 16` (median of 3 interleaved A/B rounds per concurrency level):

#### Q8_0 Mode (SmolLM2-135M, 8 threads)
| Concurrency | Unbatched tok/s | Batched tok/s | Speedup | Unbatched Mean TPOT | Batched Mean TPOT | Exact Match |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 81.06 | 89.09 | 1.10× | 11.01 ms | 10.08 ms | YES |
| 2 | 80.86 | **122.16** | **1.51×** | 23.29 ms | **13.86 ms** (-40.5%) | YES |
| 4 | 84.66 | **156.55** | **1.85×** | 44.24 ms | **21.93 ms** (-50.4%) | YES |
| 8 | 96.97 | **178.56** | **1.84×** | 75.36 ms | **36.19 ms** (-52.0%) | YES |

#### F32 Mode (SmolLM2-135M, 8 threads)
| Concurrency | Unbatched tok/s | Batched tok/s | Speedup | Unbatched Mean TPOT | Batched Mean TPOT | Exact Match |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 46.46 | 44.98 | 0.97× (-3.2%, noise) | 20.07 ms | 21.29 ms | YES |
| 2 | 47.22 | **71.34** | **1.51×** | 40.45 ms | **25.50 ms** (-37.0%) | YES |
| 4 | 52.52 | **123.17** | **2.35×** | 72.91 ms | **28.33 ms** (-61.1%) | YES |
| 8 | 51.16 | **139.11** | **2.72×** | 150.74 ms | **47.54 ms** (-68.5%) | YES |

### 4. Verification & Honest Limitations
- **Verification**: Release (0 warnings), **ASan+UBSan**, and **TSan** all pass 33/33 C++20 tests (including `test_sampling_unit_and_validation`, `test_seeded_sampling_reproducible_across_preemption`, `test_chunked_prefill_and_http_validation`, and `test_real_model_batched_decode_and_sampling`); `pybind11` and `inferctl` (`go vet`, `go test -race`) pass.
- **Limitations**: CPU-only execution; `forward_decode_batch` allocates per-call scratch vectors (allocation-free decode & kernel profiling are planned for Phase 8); prefill and decode batches are executed in separate passes within a step rather than fused into a single ragged prefill+decode GEMM; streaming SSE clients can still observe a partial prefix of a multi-token stop sequence emitted on an earlier token before the stop string completes.

## Phase 8: Real-Model Kernel Profiling and Optimization (v0.8.0)

Phase 8 profiles the SmolLM2-135M forward pass with explicit per-op wall-clock timers (no hardware performance counters are available on this machine) and optimizes the dominant hotspots found: the FP32 GEMM/GEMV micro-kernel, cache blocking of weight panels, removal of per-thread temporary buffers in multi-token projections, SIMD Q8_0 quantization, and serial prefill attention / SwiGLU.

### 1. Per-Op Profiler
- `cpp/include/infer/op_profile.hpp` / `cpp/src/op_profile.cpp`: a sequential lap timer attributes the time between consecutive phase boundaries to one of 13 ops (`scratch_alloc`, `attn_rmsnorm`, `qkv_proj`, `rope_kv_write`, `paged_attention`, `o_proj_residual`, `ffn_rmsnorm`, `gate_up_proj`, `swiglu`, `down_proj_residual`, `final_rmsnorm`, `lm_head`) separately for `prefill`, `decode_single` and `decode_batch`. It is disabled by default (one relaxed atomic load per forward pass) and only enabled by the benchmark.
- `./build-release/bench_real_model --mode profile --quant f32|q8_0 --threads 8 --max-new-tokens 64` prints a JSON breakdown: 14 prefills of a 128-token prompt (5 standalone + 1 before single decode + 8 before batched decode), 64 single-sequence decode steps and 64 fused batched decode steps at batch 8.
- Raw profiles: `bench/results/phase8/op_profile_{before_v070,after}_{f32,q8_0}.json`. The v0.7.0 baseline was profiled with the same timers patched into a copy of commit `c2807a5` (instrumentation only).

Profile totals (single run each, profiling enabled, 8 threads; indicative breakdown, not the A/B measurement):

| Phase | F32 v0.7.0 | F32 v0.8.0 | Q8_0 v0.7.0 | Q8_0 v0.8.0 |
|---|---:|---:|---:|---:|
| prefill (14 x 128 tokens) | 3921.6 ms | 1472.7 ms | 3343.5 ms | 1754.2 ms |
| decode_single (64 steps) | 1259.0 ms | 1176.9 ms | 653.9 ms | 702.5 ms |
| decode_batch (64 steps, B=8) | 2475.3 ms | 1769.5 ms | 1720.0 ms | 1280.2 ms |

Hotspots in v0.7.0: linear projections (gate/up, down, QKV, O, LM head) dominate every phase (about 70-85% of time). In prefill, `paged_attention` was serial (16-18%) and SwiGLU was serial and fused into the `gate_up_proj` interval (the v0.7.0 `gate_up_proj` share of 33-41% includes SwiGLU). `scratch_alloc` (per-call activation buffers) is <= 0.5% in every phase, so allocation-free decode was not pursued.

### 2. Optimizations
- **FP32 GEMM/GEMV micro-kernel** (`cpp/src/quant_kernels.cpp`): register-blocked MR x NR tiles with AVX-512F (16-wide accumulators, masked K tail) or AVX2+FMA (two 8-wide accumulators per output) selected at compile time; GEMV (`M == 1`) uses a 1 x 8 tile with eight independent accumulators. Portable scalar fallback otherwise. The reduction order differs from v0.7.0, so F32 logits differ in the last bits (max abs diff 1.8e-5 on the verification logits) while HF agreement is unchanged.
- **Cache blocking**: for `M > 1`, M-panels are swept inside N-panels of weight rows (192 columns for F32, 384 for Q8_0) so a weight panel is reused from cache across activation rows instead of re-streaming the whole weight matrix per row panel.
- **No temporary buffers in threaded projections**: `gemm_f32` / `gemm_q8_0` take an optional output row stride `ldc`, so each thread writes its column slice of a multi-token (`M > 1`) projection straight into the output matrix instead of allocating a temporary and copying it back strided.
- **SIMD Q8_0 quantization**: AVX2 activation/weight quantization, bit-identical to the scalar path for finite inputs (non-finite blocks fall back to the scalar reference). Q8_0 verification logits are bit-identical to v0.7.0.
- **Parallel prefill attention**: `forward_batch` now parallelizes GQA paged attention across `S * H` (token, head) pairs, the same decomposition already used by batched decode; each pair writes a disjoint output slice.
- **Parallel SwiGLU**: the elementwise SwiGLU is split across the worker pool when `S * I >= 4096`.

### 3. Interleaved A/B vs v0.7.0 (SmolLM2-135M, 8 threads, median of 5 interleaved rounds, order alternated per round)

Baseline: commit `c2807a5` (v0.7.0) built in a separate directory with the same Release flags. Raw output: `bench/results/phase8/ab/`. Spread = (max - min) / median. The machine is a shared 8-vCPU VM, hence the large spread in some cells.

Prefill / TTFT (`--mode bench_prefix`, 6 requests sharing a long system prefix):

| Mode | Metric | v0.7.0 median [min, max] | v0.8.0 median [min, max] | Speedup |
|---|---|---:|---:|---:|
| F32, prefix cache off | mean TTFT | 274.08 ms [256.47, 281.61] | 112.41 ms [104.78, 120.79] | **2.44x** |
| F32, prefix cache off | gen tok/s | 27.81 [26.89, 29.17] | 44.05 [40.07, 49.02] | 1.58x |
| F32, prefix cache on | mean TTFT | 58.78 ms [56.71, 61.71] | 31.69 ms [28.98, 37.23] | **1.86x** |
| F32, prefix cache on | gen tok/s | 45.26 [42.79, 48.85] | 56.34 [48.00, 57.62] | 1.25x |
| Q8_0, prefix cache off | mean TTFT | 288.13 ms [274.29, 311.53] | 143.00 ms [130.97, 157.70] | **2.02x** |
| Q8_0, prefix cache off | gen tok/s | 34.55 [32.03, 35.20] | 49.65 [47.94, 54.01] | 1.44x |
| Q8_0, prefix cache on | mean TTFT | 50.79 ms [48.96, 55.66] | 29.90 ms [25.33, 30.51] | **1.70x** |
| Q8_0, prefix cache on | gen tok/s | 71.32 [65.70, 76.22] | 82.82 [74.34, 85.83] | 1.16x |

Decode throughput (`--mode bench_batched_decode`, 16 generated tokens; "batched" = fused cross-sequence decode, "unbatched" = one sequence at a time):

| Quant | Concurrency | v0.7.0 batched tok/s [min, max] | v0.8.0 batched tok/s [min, max] | Ratio | v0.7.0 unbatched tok/s | v0.8.0 unbatched tok/s | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| F32 | 1 | 47.78 [45.59, 51.79] | 54.00 [49.53, 56.72] | 1.13x | 48.07 | 51.74 | 1.08x |
| F32 | 2 | 71.65 [69.03, 84.58] | 85.99 [79.84, 91.96] | 1.20x | 47.53 | 51.67 | 1.09x |
| F32 | 4 | 111.42 [103.76, 124.60] | 134.62 [127.90, 142.91] | 1.21x | 49.94 | 55.80 | 1.12x |
| F32 | 8 | 148.02 [127.40, 152.17] | 191.79 [138.50, 214.88] | 1.30x | 50.51 | 56.92 | 1.13x |
| Q8_0 | 1 | 97.07 [81.90, 106.19] | 102.49 [73.00, 119.73] | 1.06x | 91.60 | 89.66 | 0.98x |
| Q8_0 | 2 | 132.92 [125.17, 138.19] | 149.07 [121.16, 154.47] | 1.12x | 95.55 | 92.29 | 0.97x |
| Q8_0 | 4 | 180.94 [154.29, 203.24] | 225.38 [203.53, 231.88] | 1.25x | 97.19 | 96.14 | 0.99x |
| Q8_0 | 8 | 198.08 [191.46, 221.44] | 287.48 [263.98, 306.44] | **1.45x** | 98.25 | 101.10 | 1.03x |

Single-sequence decode (`M == 1`, memory-bandwidth-bound GEMV, and for the unbatched scheduler path also one sequence per step) is essentially unchanged: F32 gains about 8-13%, Q8_0 is within noise (0.97-1.06x). All 40 equivalence checks in the A/B runs (batched vs unbatched, cached vs uncached prefix) reported exact token matches.

### 4. Correctness
- **HF F32 reference** (`scripts/verify_reference.py`): tokenizer exact, 96/96 greedy tokens match, `max_abs_err = 3.4e-5`, Gettysburg perplexity `9.7502` vs HF `9.7501` (unchanged from v0.6.0/v0.7.0).
- **Q8_0 vs v0.7.0**: verification logits bit-identical; vs HF, PPL `9.8538` (same as v0.7.0).
- **F32 vs v0.7.0**: same greedy tokens on all 4 verification prompts; logits differ by at most 1.8e-5 due to the new reduction order.

### 5. Verification & Honest Limitations
- **Verification**: clean Release build with `-Wall -Wextra -Wpedantic` (0 warnings); all 35 C++ tests pass in Release, ASan+UBSan and TSan; `pybind11` import, `go vet` and `go test -race ./...` in `tools/inferctl` pass.
- **TSan runtime**: the full TSan suite takes about 450 s wall time both for v0.7.0 (453 s) and for this version (450-451 s), because sanitizer builds disable `-march=native` (scalar kernels) and TSan instruments the real-model tests. It completes and passes; when stdout is redirected to a file it is block-buffered, so a running suite can look stalled until it exits. No deadlock or race was found, and no workload was reduced.
- **Limitations**: CPU-only; single-sequence decode is not meaningfully faster; weight packing / VNNI-style layouts and thread-pool wake-up overhead were not changed; per-call scratch allocations remain (measured <= 0.5% of forward time); Q4_0 / mixed precision for the real model was not added in this release; the known SSE partial stop-sequence leak remains (planned for Phase 9).


## Phase 9: Real-Model Robustness and Serving Report (v0.9.0)

Phase 9 hardens the SmolLM2 real-model path against malformed inputs, fixes a scheduler busy loop and a disconnect leak, stops partial stop sequences from leaking into SSE streams, exposes the real model through pybind11, and reports measured serving latency.

### 1. Hardening
- **Malformed `tokenizer.json`**: token ids are parsed with overflow-checked unsigned accumulation (previously signed overflow, undefined behaviour, on huge digit strings) and ids above 2^21 are rejected before they can force a huge `id_to_token_` resize.
- **Malformed `config.json`**: the document must be a JSON object and pass a strict RFC 8259 syntax check (trailing garbage, `NaN`, truncation rejected). Integer fields must be integral and within bounds (vocab <= 4M, hidden <= 65536, layers <= 1024, positions <= 2^20); `bos_token_id`/`eos_token_id` must be in `[0, vocab_size)`; `head_dim` must be even.
- **Tensor shapes**: every weight is checked against its exact expected shape, so a transposed tensor with the same element count is rejected.
- **RoPE context**: the RoPE table previously stopped at 4096 positions and clamped later positions; it now covers the configured `max_position_embeddings` (8192 for SmolLM2).
- **Requests**: non-string prompts and invalid UTF-8 (overlong encodings, surrogates, truncated sequences) get HTTP 400. Invalid sampling parameters were already rejected and are covered by regression tests.
- **Oversized prompts**: a prompt that needs more KV blocks than the pool has (or exceeds the model context) is rejected with HTTP 400 `prompt too long` instead of being retried forever.
- **Disconnects**: when a client disconnects mid-generation the request is cancelled at the next scheduler step and its KV blocks are freed (epoll and io_uring).
- **Fuzzers**: `cpp/fuzz/fuzz_tokenizer.cpp` and `cpp/fuzz/fuzz_model_config.cpp` (libFuzzer + ASan + UBSan).

### 2. Bugs found and fixed
- **Scheduler busy loop on an unservable prompt**: admission retried `allocate_sequence` for a prompt larger than the KV pool on every loop iteration. The scheduler thread spun at 100% of one core and every later request hung. Found in an orphaned server left by an earlier run (pid 896407, port 18090): 501 CPU ticks in 5 s, with the scheduler thread sampled inside `PagedKVCache::allocate_sequence` allocating and rolling back blocks; a later request on that server never got a response. Reproduced on a copy of that binary with a ~6000-token prompt: 501 ticks / 5 s and a following request timed out. After the fix the same prompt returns 400 in about 11 ms, the next request succeeds, and the idle server uses 6 CPU ticks per 10 s (about 0.6% of one core). A second guard fails a waiting request if allocation fails while nothing is running, so no blocks can be freed later.
- **io_uring non-streaming disconnect**: io_uring treated a peer close during generation as a half-close and kept decoding. After a non-streaming client disconnected, the process used 594 CPU ticks over a 2 s window; streaming disconnects were already caught when a send failed. io_uring now closes and cancels like epoll. Side effect, matching epoll: a client that half-closes its write side while waiting for the response is treated as disconnected.
- **SSE stop-sequence leak**: a partial prefix of a multi-token stop string could be streamed before the stop completed, and the scheduler cut the final token piece so the accumulated text lost the stop string. Streaming now holds back any suffix that is a proper prefix of a stop sequence (and incomplete trailing UTF-8) and flushes it only if the stop never completes or generation ends.

### 3. Python
```python
import infer_runtime as ir
m = ir.RealModel("models/SmolLM2-135M", quant="f32", threads=8)  # quant: "f32" or "q8_0"
print(m.config())
print(m.tokenize("The capital of France is"))
print(m.generate("The capital of France is", max_new_tokens=8)["text"])
print(m.generate("The capital of France is", max_new_tokens=12, stop=["country."])["text"])
```

### 4. Real-model serving report
SmolLM2-135M, 8 server threads, `--kv-blocks 512`, epoll, loopback, streaming via `inferctl bench -stream`, 32 generated tokens per request, 10 s per cell, 3 rounds, fresh server for every cell. `inferctl` restarts the bodies file from the first line on every invocation, so a reused server would turn repeated prompts into full prefix-cache hits; the fresh server avoids that. Every request body is distinct. "unique" prompts are 64-92 tokens and share at most 5 leading tokens between consecutive prompts. "shared_prefix" prompts are 73-77 tokens and share a 59-token leading prefix (3 full 16-token blocks plus a partial block). Each table cell is the median of the 3 rounds' values. Raw JSON: `bench/results/phase9/`. Driver: `scripts/phase9_serving_bench.sh`.

| Quant | Prompts | c | Reqs (3 rounds) | Errors | Output tok/s | TTFT P50 ms | TTFT P95 ms | TTFT P99 ms | TPOT P50 ms | TPOT P95 ms | TPOT P99 ms | RSS after load MiB | RSS after bench MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f32 | unique | 1 | 50 | 0 | 51.2 | 66.0 | 83.4 | 83.4 | 17.82 | 20.38 | 20.38 | 996.7 | 998.9 |
| f32 | unique | 4 | 116 | 0 | 128.0 | 133.7 | 258.5 | 272.8 | 24.69 | 27.69 | 28.94 | 996.7 | 999.1 |
| f32 | unique | 8 | 160 | 0 | 179.2 | 314.1 | 562.2 | 611.3 | 35.38 | 45.16 | 46.15 | 996.7 | 999.1 |
| f32 | shared_prefix | 1 | 49 | 0 | 54.4 | 39.5 | 68.6 | 68.6 | 18.15 | 20.33 | 20.33 | 996.7 | 998.9 |
| f32 | shared_prefix | 4 | 128 | 0 | 140.8 | 94.2 | 176.0 | 204.2 | 25.14 | 29.71 | 30.43 | 996.7 | 998.9 |
| f32 | shared_prefix | 8 | 176 | 0 | 179.2 | 184.4 | 333.1 | 366.0 | 34.98 | 39.97 | 40.53 | 996.7 | 998.9 |
| q8_0 | unique | 1 | 73 | 0 | 80.0 | 72.9 | 84.3 | 95.2 | 10.33 | 12.00 | 12.09 | 633.0 | 638.4 |
| q8_0 | unique | 4 | 148 | 0 | 153.6 | 171.6 | 327.0 | 342.1 | 19.46 | 23.46 | 24.18 | 633.0 | 638.4 |
| q8_0 | unique | 8 | 184 | 0 | 204.8 | 349.0 | 654.7 | 692.1 | 27.92 | 39.14 | 41.54 | 633.0 | 638.4 |
| q8_0 | shared_prefix | 1 | 81 | 0 | 86.4 | 34.9 | 43.0 | 72.1 | 10.65 | 11.72 | 12.44 | 633.0 | 636.5 |
| q8_0 | shared_prefix | 4 | 192 | 0 | 217.6 | 89.7 | 163.5 | 193.8 | 15.50 | 20.33 | 22.69 | 633.0 | 636.5 |
| q8_0 | shared_prefix | 8 | 256 | 0 | 281.6 | 161.0 | 298.5 | 334.3 | 23.23 | 27.70 | 29.62 | 633.0 | 636.5 |

- Prefix reuse lowers TTFT P50: F32 unique -> shared 66.0 -> 39.5 ms (c=1), 133.7 -> 94.2 ms (c=4), 314.1 -> 184.4 ms (c=8); Q8_0 72.9 -> 34.9 ms (c=1), 171.6 -> 89.7 ms (c=4), 349.0 -> 161.0 ms (c=8).
- Q8_0 output throughput over F32: unique 1.56x / 1.20x / 1.14x at c=1/4/8; shared prefix 1.59x / 1.55x / 1.57x.
- RSS after model load: F32 about 996.7 MiB, Q8_0 about 633.0 MiB; after the benchmark about 999 MiB and 636-638 MiB.
- Q8_0 TTFT P50 at c=1 with unique prompts (72.9 ms) is higher than F32 (66.0 ms) in this run; Q8_0 helps decode (TPOT) more than prefill here.

### 5. Verification and limitations
- Clean Release build (`-Wall -Wextra -Wpedantic`): 0 warnings. 39/39 C++ tests pass in Release, ASan+UBSan and TSan, including the new Phase 9 tests. pybind11 `RealModel` loads F32 and Q8_0 and generates from python3. `go vet ./...` and `go test -race ./...` pass in `tools/inferctl`.
- Fuzzing after the fixes: tokenizer harness 1297 runs in 61 s, config/loader harness 512 runs in 93 s, no crashes.
- Limitations: c=1 cells have only about 15-27 requests per round, so their P99 is coarse. Single shared 8-vCPU VM, loopback only. The io_uring disconnect handling now also cancels a half-closed client, same as epoll. Generation that would pass the context or the KV pool is trimmed rather than rejected.
