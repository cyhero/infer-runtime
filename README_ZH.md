# infer-runtime

**现代 C++20 AI 推理服务引擎与端云高性能基础设施工具套件**

> 以 **C++20 为核心（代码占比 >81%）**、零外部运行时依赖从零打造：64 字节缓存行对齐 Slab 内存池、vLLM 风格 Paged KV-Cache（内容哈希前缀缓存 + Copy-on-Write 分叉 + LRU 淘汰）、无锁 SPSC/MPMC 环形队列、Iteration-Level 连续批处理调度器、INT8 (`Q8_0`) AVX2+FMA 量化算子与 Paged Scaled Dot-Product Attention、Linux 非阻塞 `epoll` HTTP/SSE 推理服务、`pybind11` Python 绑定，以及零依赖 Go 运维与压测 CLI（`inferctl`）。

[English README](./README.md)

---

## 系统架构

```mermaid
flowchart LR
    Client["HTTP / SSE 客户端
与 inferctl bench"] --> Epoll["Linux epoll 推理服务
(非阻塞 TCP_NODELAY
+ eventfd 唤醒)"]
    Epoll -->|"/v1/completions"| MPMC["无锁 MPMC 入队队列
(64B 缓存行填充)"]
    MPMC --> Sched["Continuous Batching 调度器
(Prefill + Decode 混排
+ KV 抢占机制)"]
    Sched <--> KV["Paged KV-Cache 管理器
(前缀哈希缓存 +
CoW 分叉 + LRU 淘汰)"]
    KV --> Slab["64B 对齐 Slab 内存池
(O(1) 空闲链表)"]
    Sched --> Kernels["SIMD 量化与注意力算子
(Q8_0 AVX2+FMA GEMM +
在线 Softmax Paged Attention)"]
    Sched --> Metrics["缓存行分片原子指标
与 HDR 延迟直方图
(/v1/metrics)"]
    Py["Python / pybind11
(infer_runtime)"] -.-> KV
    Py -.-> Sched
    Py -.-> Kernels
```

---

## 核心模块与工程亮点

- **64B 缓存行对齐 Slab 内存池（`memory_pool.hpp/.cpp`）**：通过 `posix_memalign` 预分配连续物理页并预触页（避免热路径缺页抖动），O(1) 分配/释放、防双重释放、零热路径堆碎片。
- **Paged KV-Cache 块管理器（`kv_cache.hpp/.cpp`）**：逻辑块到物理块映射表；基于滚动 FNV-1a 内容哈希实现**前缀缓存复用（Prefix Caching）**与引用计数；支持 O(blocks) 零拷贝 `fork_sequence` 与写入触发 **Copy-on-Write (CoW)**；显存/内存受压时自动执行 **LRU 淘汰**。
- **无锁并发队列（`lockfree_queue.hpp`）**：头文件实现 Wait-Free SPSC（带影子头尾指针缓存）与 Vyukov 有界无锁 MPMC 队列，采用 `alignas(64)` 消除伪共享（False Sharing）与精确 `acquire`/`release` 内存序。
- **连续批处理调度器（`scheduler.hpp/.cpp`）**：Iteration-Level Prefill/Decode Token 预算混排、无锁 MPMC 入队、KV 块不足时抢占低优先级序列重新排队，并实时记录 TTFT 与 TPOT。
- **INT8 `Q8_0` 量化与 Paged Attention（`quant_kernels.hpp/.cpp`）**：32 权重分组对称量化（体积压缩 3.56×，SQNR >42 dB）；AVX2+FMA 整数点积 `gemm_q8_0` 与分块 `gemm_f32`；在线 Softmax（FlashAttention 风格）非连续物理块 `paged_attention_f32`，最大绝对误差 `1.79e-7`。
- **非阻塞 Linux `epoll` HTTP/SSE 服务（`server.hpp/.cpp`）**：抽象 `EventLoopBackend` 接口（为第二阶段接入 `io_uring` 预留），支持 `/v1/completions`（非流式 JSON 与 `text/event-stream` SSE 流式吐字）、`/v1/metrics`（Prometheus/JSON）与 `/healthz`，最终 Release 可执行文件仅 **191.1 KiB**。
- **`pybind11` Python 扩展（`python/bindings.cpp`）**：在 Python 中直接调用 C++20 `PagedKVCache`、`ContinuousScheduler`（自动释放 GIL）与 `Q8_0` 算子。
- **一体化运维 CLI（`tools/inferctl/`）**：零依赖 Go 工具，整合压测与回归门禁（`bench`）、JSONL 尾部延迟异常分析（`logs`）、ELF 二进制段与符号体积剖析（`binsize`）及部署安全预检（`preflight`，覆盖 Docker/K8s/systemd/Nginx/TLS/密钥，输出 SARIF 2.1.0 与离线 HTML）。

---

## 实测性能数据

测试环境：**8 核 Intel Xeon (x86_64, AVX2+FMA)**，GCC 14.2.0（`-std=c++20 -O3 -march=native`）：

### 1. C++20 微基准测试（`./build-release/bench_engine`）

| 基准项 | 实测性能 | 关键指标 / 精度 |
|---|---|---|
| `AlignedSlabPool`（64B 对齐 4 KiB 分配+释放） | **29.40 Mops/s** | 34.01 ns/op |
| `PagedKVCache`（64-tok 前缀命中分配+释放） | **4.43 Mseq/s** | 400,000 次前缀块命中 |
| `SPSCQueue`（1P1C 无等待） | **143.08 Mops/s** | 64B 填充 + 影子索引 |
| `MPMCQueue`（4P4C 无锁） | **4.33 Mops/s** | Vyukov 槽位序列协议 |
| `gemm_f32`（64×512×512, AVX2+FMA） | **33.51 GFLOPS** | 1.00 ms/call |
| `gemm_q8_0`（64×512×512, AVX2+FMA） | **39.26 GFLOPS** | 0.85 ms/call（**加速 1.17×**，余弦相似度 **0.99997**，SQNR **42.4 dB**） |
| `paged_attention_f32`（head_dim=64） | **1.89 µs** (128 tok) / **7.63 µs** (512 tok) / **14.77 µs** (1024 tok) | 与连续参考实现最大绝对误差 **1.79e-7** |

### 2. 端到端在线压测（`inferctl bench` → C++20 `infer_server`）

| 接口 | 并发数 | 实测吞吐 | P50 | P95 | P99 | 错误数 |
|---|---:|---:|---:|---:|---:|---:|
| `GET /healthz` | 32 | **103,709.8 req/s** | 0.21 ms | 0.78 ms | 1.33 ms | 0 / 208,298 |
| `POST /v1/completions`（每次生成 8 tokens） | 16 | **17,201.4 req/s**（**13.76 万 tok/s**） | 0.90 ms | 1.11 ms | 1.39 ms | 0 / 34,419 |

- **服务端 HDR 统计**：TTFT P99 = **448 µs**，TPOT P99 = **352 µs**，零失败请求。
- **二进制体积（`inferctl binsize`）**：`infer_server` 仅 **191.1 KiB**（`.text` 108.9 KiB）。

---

## Sanitizer 与正确性验证

在 `-Wall -Wextra -Wpedantic` **零编译警告**下，全部单测、并发测试、数值精度与实时 Socket 集成测试通过三种构建验证：

```bash
make test    # Release (-O3 -march=native)
make asan    # AddressSanitizer + UndefinedBehaviorSanitizer（0 泄漏，0 未定义行为）
make tsan    # ThreadSanitizer（0 数据竞争；实测捕获并修复了早期 infer_sync 的 request_id 竞态）
make python  # pybind11 Python 绑定实时验证
```

Go 运维 CLI 验证：
```bash
cd tools/inferctl && go vet ./... && go test -race -v ./...
```

> **macOS (`clang++`) 兼容说明**：除 Linux 专属的 `epoll` 服务端外，所有 C++20 核心引擎模块、单测、基准测试与 `pybind11` 扩展均可在 macOS 上直接通过 CMake + `clang++` 编译运行。

---

## 快速开始

```bash
make all
./build-release/infer_server --port 8080 --kv-blocks 512 --max-batch 32 --log-json
./bin/inferctl bench -url http://127.0.0.1:8080/v1/completions \
  -body '{"prompt":"paged kv cache inference","max_tokens":8,"stream":false}' -c 16 -d 3s
./bin/inferctl binsize -bin ./build-release/infer_server -top 8
```

## 许可证

[MIT](./LICENSE)
