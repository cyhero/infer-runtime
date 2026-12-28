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

---

## Phase 2（v0.2.0）：io_uring 后端、性能剖析与内核调优

### io_uring 推理服务后端

通过 `infer_server --backend epoll|io_uring` 选择事件循环（默认 `epoll`）。io_uring 后端（`cpp/src/server_uring.cpp`）采用**完成（completion）模型**：服务端将 I/O 本身提交到提交队列（SQ），再处理完成队列（CQ）中的结果，而不是 `epoll_wait` 之后再调用 `recv`/`send` 系统调用。

| 机制 | 说明 |
|---|---|
| 接受连接 | 监听 socket 上的 multishot `IORING_OP_ACCEPT`；若内核终止 multishot 会自动重新提交。 |
| 接收 | 使用 `IORING_OP_READ_FIXED` 读入 **1024 × 8 KiB 页对齐注册缓冲区**（`io_uring_register_buffers`）；注册失败或缓冲池耗尽时退回普通 `recv`。 |
| 发送 | 将待发送数据拷贝到注册缓冲区，用 `IORING_OP_WRITE_FIXED` 发送（暂存内存稳定，发送期间 `write_buf` 可继续追加）；否则使用 `send(MSG_NOSIGNAL)`。部分写会重新提交。 |
| 跨线程唤醒 | 调度线程写入响应后通知 `eventfd`，事件循环通过该 eventfd 上的 **multishot poll** 被唤醒（与 epoll 设计一致）。 |
| SQPOLL | `--sqpoll`（或 `--backend io_uring-sqpoll`）请求 `IORING_SETUP_SQPOLL`；内核拒绝时自动改为普通 io_uring。 |
| 回退 | `io_uring_setup` 失败（旧内核、seccomp、`kernel.io_uring_disabled`）时记录原因并使用 epoll；`INFER_DISABLE_IO_URING=1` 可强制走回退路径用于测试。 |
| 协议共享 | 两种后端共用 HTTP/1.1 解析、SSE 流式输出与路由（`process_read_buffer` / `dispatch_http_request`）。 |
| fd 生命周期 | 连接 fd 在其所有未完成 CQE 回收后才关闭；每个连接带有 generation 编号，已断开客户端的调度完成回调会被丢弃，不会写入复用了同一 fd 的新客户端。 |

`GET /healthz` 返回当前后端（`epoll`、`io_uring`、`io_uring-sqpoll`）。构建依赖：`liburing-dev`。

### A/B 压测：epoll vs io_uring（`inferctl bench`）

测试环境：本机 8 核 Intel Xeon 虚拟机（Linux 6.12，io_uring 与 SQPOLL **均可用**）。`POST /v1/completions`，每请求生成 8 tokens，keep-alive；3 轮 × 5 s 取中位数。TTFT/TPOT 为服务端 HDR 直方图分位数（`/v1/metrics?format=json`，取桶上界）。

| 负载 | 后端 | QPS（中位数） | P50 | P95 | P99 | TTFT P50/P95/P99 (µs) | TPOT P50/P95/P99 (µs) | 错误 |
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

**如实结论**：在本机回环、单进程场景下，两种后端的差距处于 ±5–10% 的运行波动范围内。低并发（c=1、c=8）及 `/healthz` c=8 时 io_uring 略优；completions c=32/64 时 epoll 略优。该负载主要受调度/模型计算与 HTTP 解析限制，而非系统调用开销；SQPOLL 会额外占用一个内核轮询线程，在与压测客户端共享的 8 核机器上反而带来损耗。

### 性能剖析

`perf` 已安装（6.12），但本虚拟机**不提供硬件 PMU 事件**（`perf stat -e cycles` 显示 `<not supported>`），软件事件 `context-switches` 在此始终为 0。因此缓存数据使用 `valgrind --tool=cachegrind`，CPU 占用使用 `perf stat -e task-clock -p <server>`（5 s，c=32，completions）：

| 后端 | 吞吐 | 服务端 task-clock | 服务端占用 CPU 数 |
|---|---:|---:|---:|
| epoll | 43,649 req/s | 7,346 ms | 1.46 |
| io_uring | 43,193 req/s | 7,583 ms | 1.51 |
| io_uring+sqpoll | 39,251 req/s | 11,149 ms | 2.22 |

### Q8_0 微内核调优

- **4×4 寄存器分块**（含 4×1、1×4、1×1 尾块）：16 个累加器保存在 YMM 寄存器中，激活块与权重块在 tile 内复用；M=1 解码路径使用 1×4 tile。
- **VNNI**：CPU 支持 `avx_vnni` 与 `avx512_vnni`，int8 点积由 `vpmaddubsw`+`vpmaddwd` 合并为一条 `vpdpbusd`（一个 Q8_0 块正好 32 个 int8，故使用 256 位通道）。
- **软件预取**：提前 6 个块预取权重（大 K 形状受益）。
- **线程局部暂存**：量化激活不再每次 GEMM 调用都堆分配。
- 调度器热点原子变量 `running_`、`next_req_id_`、`active_sequences_` 均改为 `alignas(64)`。

优化前后对比（7 次取最优，同一进程内对比以相同编译选项编译的 v0.1.0 内核）：

| 形状 (M×N×K) | v0.1.0 | v0.2.0 | 加速比 |
|---|---:|---:|---:|
| 1×128×64（解码） | 24.56 GFLOPS | 35.55 GFLOPS | **1.45×** |
| 1×192×64 | 27.18 GFLOPS | 41.03 GFLOPS | **1.51×** |
| 16×128×64 | 24.66 GFLOPS | 34.39 GFLOPS | **1.39×** |
| 64×512×512 | 43.61 GFLOPS | 61.90 GFLOPS | **1.42×** |
| 63×511×512（尾块） | 44.37 GFLOPS | 61.30 GFLOPS | **1.38×** |
| 128×1024×1024 | 47.60 GFLOPS | 68.40 GFLOPS | **1.44×** |
| 1×4096×4096 | 33.20 GFLOPS | 48.12 GFLOPS | **1.45×** |

输出与 v0.1.0 内核最大差异 3.1e-5（浮点累加顺序不同）。单独考察 VNNI：相同寄存器分块内核在 64×512×512 下不带 VNNI 为 53.94 GFLOPS，带 VNNI 为 61.81 GFLOPS（**1.15×**）。关闭预取对 64×512×512 基本无影响，但在 1×4096×4096 下损失约 8%。

Cachegrind（AVX2 构建；Valgrind 3.24 无法解码 EVEX 编码的 VNNI 指令）：

| 形状 | 指标 | v0.1.0 | v0.2.0 |
|---|---|---:|---:|
| 64×512×512 ×20 | 指令数 | 202,150,069 | 144,349,540（−29%） |
| | D1 读缺失 | 5,982,900 | 1,558,637（−74%） |
| | 条件分支预测失败 | 810,566 | 154,379（−81%） |
| 1×128×64 ×20000 | 指令数 | 180,294,614 | 126,061,895（−30%） |
| | 条件分支预测失败 | 453,802 | 133,936（−70%） |
| 128×1024×1024 ×4 | 指令数 | 318,681,761 | 235,242,356（−26%） |
| | D1 读缺失 | 9,558,609 | 2,480,833（−74%） |

伪共享微基准（`bench_engine`，3 个原子变量紧凑排列 vs `alignas(64)`）：

| 线程数 | 紧凑排列 | `alignas(64)` 填充 | 加速比 |
|---:|---:|---:|---:|
| 1 | 176.25 Mops/s | 176.57 Mops/s | 1.00× |
| 2 | 55.58 Mops/s | 352.71 Mops/s | **6.35×** |
| 3 | 53.43 Mops/s | 525.58 Mops/s | **9.84×** |
| 8 | 50.16 Mops/s | 133.19 Mops/s | **2.66×** |

### Phase 2 发现并修复的问题

- **SIGPIPE 崩溃**：io_uring `WRITE_FIXED` 无法传 `MSG_NOSIGNAL`，SSE 流式过程中客户端断开会导致进程被 SIGPIPE 杀死（退出码 141）；已在服务启动时忽略 `SIGPIPE`。
- **fd 复用后的过期回调**（原有问题，epoll 同样存在）：调度回调捕获客户端 fd，客户端断开且 fd 被复用后，剩余 token 会写入新客户端；已通过每连接 generation 编号修复。
- **测试客户端 EINTR**：测试读取函数把被信号中断的 `recv` 当作 EOF；已改为重试。

## 安全加固 / 红蓝对抗（v0.3.0）

Phase 3 对 HTTP/SSE 服务（`epoll` 与 `io_uring` 两种后端）、KV-Cache / 内存池 / 队列、Q8_0 内核以及 `inferctl` 进行了红队攻击，修复了所有真实问题，并加入了永久回归测试（`cpp/tests/test_adversarial.cpp`、`tools/inferctl/internal/preflight/redteam_test.go`）。

### 发现并修复的问题

| # | 组件 | 问题（在 v0.2.0 上复现） | 修复 |
|---|---|---|---|
| 1 | HTTP 服务 | 没有空闲/请求头超时：空闲或缓慢发送部分请求头（slowloris）的连接会被无限期保持（v0.2.0 中部分请求在客户端 3 秒超时后仍未关闭）。 | 新增 `idle_timeout_ms`（30 秒）、`header_timeout_ms`（15 秒，缓慢滴送字节不会重置）和 `request_timeout_ms`（60 秒），超时返回 `408 Request Timeout` 并关闭。 |
| 2 | HTTP 解析器 | `Content-Length: -1` 经 `strtoull` 解析后回绕为 2^64-1，请求却返回 `200 OK`；重复且冲突的 `Content-Length` 静默采用最后一个；不校验请求行、头部名称、裸 LF/CR、obs-fold。 | 严格且有界的解析器（`cpp/src/http_parser.cpp`）：非法/溢出/冲突的 Content-Length 返回 `400`，不支持的版本返回 `505`。 |
| 3 | HTTP 解析器 | 忽略 `Transfer-Encoding: chunked`（body 被视为空，分块字节残留在缓冲区）。 | 支持分块解码，带溢出检查与 trailer，解码后超限返回 413；同时出现 TE 与 CL 返回 `400`；不支持的编码返回 `501`。 |
| 4 | HTTP 解析器 | 请求头大小仅受 1 MiB 缓冲区上限约束，且返回 `413`。 | 请求头上限 16 KiB / 100 个字段，超限返回 `431`；body 上限 1 MiB，超限返回 `413`。 |
| 5 | JSON 处理 | 不校验请求体：`not json` 返回 `200 OK`；字段通过子串查找提取（嵌套的 `"max_tokens"` 可能被误匹配）；负数 `max_tokens` 静默回退为默认值。 | 严格的 RFC 8259 解析器，嵌套深度上限 64（`cpp/src/json_request.cpp`）；非法 JSON、嵌套过深、负数/非整数 `max_tokens` 返回 `400`；超大整数饱和并截断到 128。 |
| 6 | 前缀缓存 | 前缀缓存命中只依据 64 位块哈希，从不比较内容，一旦哈希碰撞就会把不同 token 前缀的 KV 块混用。 | 每个缓存块保存完整前缀 token，命中必须内容相等；碰撞计入 `prefix_hash_collisions`。测试通过 `prefix_hash_hook` 强制制造碰撞。 |
| 7 | KV 缓存 | `write_kv` 在写入物理块之前释放了互斥锁，并发的 `free_sequence` 可能在写入前回收该块（代码审查发现的锁范围错误；由于没有测试让这些调用竞争，TSan 未报告）。 | 在持有互斥锁期间完成拷贝。 |
| 8 | 内存池 / KV 缓存 | 块大小乘积（`num_blocks * stride`、layers*heads*...）未检查 `size_t` 溢出；v0.2.0 上极端配置表现为分配失败而非内存破坏，但索引为 32 位。 | 溢出检查以 `std::invalid_argument` 拒绝不可能的配置；块数必须在 32 位索引范围内。 |
| 9 | Q8_0 量化 | NaN/Inf 输入会产生非有限的 scale（Inf 输入得到 `scale = inf`），并依赖超出范围的浮点转整数。 | 非有限值不参与 scale 计算；NaN 视为 0，+/-Inf 视为 +/-块内最大值；输出保持有限。 |
| 10 | inferctl preflight | 规则绕过：Dockerfile `USER 0` / `USER 0:0` 未被报告为 root；k8s `privileged:true`、`privileged: True`；nginx `ssl_protocols TLSv1.0`。 | 识别数字形式的 root，并以最后一个 USER 为准；k8s 正则容忍大小写与空格；按 token 匹配 TLSv1.0/TLSv1.1/SSLv3。 |
| 11 | inferctl preflight | 扫描目录中的 FIFO 会让 `os.ReadFile` 永久阻塞（扫描挂起）；2 MiB 限制在读取整个文件之后才检查，且符号链接使用的是链接自身大小，因此指向超大文件的符号链接会被完整读入。 | 非阻塞打开，对打开后的目标检查是否为普通文件，并限制读取大小。符号链接环不会导致挂起（WalkDir 不跟随符号链接）。 |
| 12 | inferctl logs | 超过 4 MiB 的行会让 `bufio.Scanner` 报 `token too long`，导致整个分析中止。 | 改用 `bufio.Reader` 读行；超过 4 MiB 的行被跳过并计入 `oversized_lines`，分析继续。大于 1 MB 且小于 4 MB 的行原本就能正常处理。 |
| 13 | inferctl binsize | 参数为 FIFO 时会在 `elf.Open` 中永久阻塞。 | 非普通文件直接返回错误。符号链接环原本就能正常报错（`too many levels of symbolic links`）。 |

XSS：`preflight` 与 `bench` 的 HTML 报告原本已用 `html.EscapeString` 转义所有用户可控字符串；新增了包含 `<script>`、`<img onerror>`、`<svg onload>` 以及属性逃逸载荷的测试，全部通过。未发现 XSS。

未复现 / 未发现问题：连接风暴（3000 次连接，包含突然 RST 与部分请求，以及 500 个并发空闲连接）后两种后端仍可正常响应；引用计数下溢 / 重复释放原本已有防护；MPMC/SPSC 队列折磨测试（4 生产者 × 4 消费者 × 5 万）结果正确；深度嵌套 JSON 在旧实现中也不会导致栈溢出，因为旧的提取逻辑不是递归的（现在同样有深度限制）。

### 模糊测试

| 目标 | 引擎 | 时长 | 执行次数 | 崩溃 |
|---|---|---:|---:|---:|
| `fuzz_http_parser`（HTTP 解析器 + 分块解码） | clang 19 libFuzzer + ASan + UBSan | 31 秒 | 2,503,907 | 0 |
| `fuzz_json`（JSON 校验 + completions 字段提取） | clang 19 libFuzzer + ASan + UBSan | 31 秒 | 1,504,937 | 0 |
| `FuzzLogsAnalyze` | go test -fuzz | 8 秒 | 498,026 | 0 |
| `FuzzPreflightRenderHTML` | go test -fuzz | 8 秒 | 78,011 | 0 |
| `FuzzBinsize` | go test -fuzz | 8 秒 | 91,462 | 0 |
| `FuzzPreflightScan` | go test -fuzz | 8 秒 | 64,713 | 0 |

### 验证与性能

Release（`-O3 -march=native -Wall -Wextra -Wpedantic`）0 警告；Release、ASan+UBSan、TSan 下全部测试通过；pybind11 模块可导入；`go vet ./...` 与 `go test -race ./...` 通过。

`inferctl bench` completions（8 tokens），3 次 × 5 秒取中位数，与同一台机器上紧接着运行的 v0.2.0 二进制对比：

| completions | v0.2.0 epoll | v0.3.0 epoll | v0.2.0 io_uring | v0.3.0 io_uring |
|---|---:|---:|---:|---:|
| c=8 | 36,594 | 36,856 | 35,216 | 35,717 |
| c=32 | 40,056 | 38,153 | 38,373 | 40,410 |
| c=64 | 44,190 | 41,800 | 40,286 | 40,780 |

差异在运行间噪声范围内（单次运行约 32k 到 45k req/s）；0 错误。

## Phase 4：零拷贝模型加载器、RadixTree 前缀缓存、抢占策略与量化精度评测（v0.4.0）

### 1. 零拷贝 `mmap` GGUF v2/v3 与 Safetensors 读取器
- **`cpp/include/infer/model_loader.hpp`**、**`cpp/src/gguf_loader.cpp`**、**`cpp/src/safetensors_loader.cpp`**：基于 POSIX 只读 `mmap` 的 RAII 封装（`MmapFile`，通过 `S_ISREG` 拒绝目录/FIFO 等非普通文件），为 GGUF v2/v3 与 Safetensors 张量提供零拷贝 `std::span<const std::uint8_t>` 视图。
- **不可信输入安全校验**：所有小端读取与维度/偏移乘加均做溢出与越界检查；对张量数、KV 数、数组长度与嵌套深度设上限；拒绝重复键/重复张量名、非法对齐（GGUF `general.alignment` 须为 2 的幂；Safetensors 须满足 dtype 对齐）、字节数不匹配，以及通过区间排序检测并拒绝张量区间重叠。
- **测试夹具与模糊测试**：`scripts/gen_test_fixtures.py` 生成小型合法 GGUF v2/v3 与 Safetensors 文件；使用 clang 19 + ASan + UBSan 运行两个 libFuzzer 目标（`cpp/fuzz/fuzz_gguf.cpp`、`cpp/fuzz/fuzz_safetensors.cpp`）：

| 目标 | 引擎 | 时长 | 执行次数 | 新增语料 | 崩溃 |
|---|---|---:|---:|---:|---:|
| `fuzz_gguf` | clang 19 libFuzzer + ASan + UBSan | 31 秒 | 3,451,701 | 1,459 | 0 |
| `fuzz_safetensors` | clang 19 libFuzzer + ASan + UBSan | 31 秒 | 3,936,002 | 4,810 | 0 |

### 2. SGLang 风格 RadixTree 前缀缓存与 vLLM 风格抢占策略
- **`PrefixCacheMode::Radix`**（`PagedKVCache` 默认模式，保留 `PrefixCacheMode::Hash` 用于 A/B 基准与哈希碰撞测试）：压缩 token 序列基数树，基于精确 token 块匹配、部分匹配自动分裂节点、节点级活跃引用计数，以及**叶节点优先的 LRU 淘汰**，在 KV 内存压力下优先保留高频共享前缀。
- **vLLM 风格抢占策略**（`PreemptionPolicy::Recompute` 与 `PreemptionPolicy::SwapOut`）：
  - **Recompute**：在 KV 块不足时释放受害者序列的 KV 块，恢复后重算 prompt 与已写入 KV 的历史 token，不重复输出已发送的 token。
  - **SwapOut**：通过 `swap_out_sequence` / `swap_in_sequence` 将受害者序列的 KV 块换出到受限主机缓冲区（超出 `swap_space_blocks` 时自动回退到重算）。
  - **修复的问题**：在 `paged_attention_f32` 中加入因果掩码长度 `causal_limit = token_pos + 1`，并在抢占时保留 `generated_tokens`，确保无抢占、Recompute 与 SwapOut 三种模式生成的输出 token **逐 token 完全一致**。
- **并发折磨测试**：8 线程 `test_radix_concurrency_torture`（共享前缀、节点分裂、fork、CoW、换入换出与淘汰压力）在 Release、ASan+UBSan 与 TSan 下全部通过（0 数据竞争）。

### 3. 前缀缓存 A/B（Hash vs RadixTree）与抢占开销基准
通过 `./build/bench_engine` 实测（Release `-O3 -march=native`，5 次取中位数）：

| 工作负载（10,000 次请求） | Hash (Kseq/s) | Hash 命中率 | Radix (Kseq/s) | Radix 命中率 | 加速比 |
|---|---:|---:|---:|---:|---:|
| 内存压力（64 块，128-tok 系统 + 64-tok 后缀） | 828.16 | 61.37% | **1,630.55** | **62.15%** | **1.97×** |
| 长前缀（256 块，384-tok 系统 + 128-tok 后缀） | 304.84 | 98.42% | **1,705.13** | 98.42% | **5.59×** |

抢占开销（16 并发请求 × 32 生成 token，`hidden_dim=128`，5 次取中位数）：

| 策略 | KV 块数 | 中位耗时 | 吞吐 | 抢占次数（换出次数） | 相对基线开销 |
|---|---:|---:|---:|---:|---:|
| 无抢占（基线） | 256 | 5.62 ms | 91,154 tok/s | 0 (0) | 1.00× |
| `PreemptionPolicy::Recompute` | 64 | 7.00 ms | 73,181 tok/s | 8 (0) | 1.25× |
| `PreemptionPolicy::SwapOut` | 64 | 5.53 ms | 92,542 tok/s | 8 (8) | 0.99× |

### 4. 量化精度评测套件（Q8_0 vs Q4_0）
新增 `BlockQ4_0`（32 元素对称 4-bit 量化块，20 字节 = 相对 FP32 压缩 6.4×，含 NaN/Inf 净化）并与 `BlockQ8_0`（36 字节 = 3.56× 压缩）对比。在 `[512×512]` 合成权重张量（高斯分布、Student-t 重尾分布、含 0.5% 15× 异常值分布）上实测：

| 分布 | Q8_0 余弦相似度 | Q8_0 SQNR | Q8_0 最大 / 平均绝对误差 | Q4_0 余弦相似度 | Q4_0 SQNR | Q4_0 最大 / 平均绝对误差 |
|---|---:|---:|---:|---:|---:|---:|
| `gaussian` | 0.999986 | 45.42 dB | 3.85e-04 / 8.98e-05 | 0.995306 | 20.24 dB | 6.95e-03 / 1.63e-03 |
| `heavy_tailed` | 0.999965 | 41.58 dB | 5.82e-03 / 2.03e-04 | 0.989574 | 16.75 dB | 7.92e-02 / 3.63e-03 |
| `outliers` | 0.999953 | 40.24 dB | 4.14e-03 / 1.47e-04 | 0.988116 | 16.21 dB | 5.80e-02 / 2.52e-03 |

4 层合成 Transformer 模块逐层误差累积（`attn_qkv 256→768` → `attn_out 768→256` → `ffn_up 256→512` → `ffn_down 512→256`，batch=16）最终输出：
- `gaussian`：Q8_0 cos = 0.999884（36.33 dB）| Q4_0 cos = 0.981125（14.07 dB）
- `heavy_tailed`：Q8_0 cos = 0.999805（34.08 dB）| Q4_0 cos = 0.962662（11.12 dB）
- `outliers`：Q8_0 cos = 0.999725（32.59 dB）| Q4_0 cos = 0.953348（10.30 dB）

*关于困惑度（Perplexity）的说明*：由于本仓库不包含真实预训练大模型权重与评测语料，在随机合成权重上计算困惑度没有实际意义，因此未包含困惑度指标。


---

## Phase 5（v0.5.0）：端到端压测矩阵与流式 TTFT/TPOT 基准

### `inferctl bench` 流式压测模式

`inferctl bench -stream` 以 `"stream":true` 请求 `POST /v1/completions`，并在客户端解析 SSE token 事件：

- **TTFT**：从发送请求前一刻到收到第一个 `data:` token 事件的时间。
- **TPOT**：单个请求内（最后一个 token 事件时间 - 第一个 token 事件时间）/（token 数 - 1）。
- `-bodies-file prompts.jsonl` 按轮询顺序发送逐行 JSON 请求体，下面的前缀缓存负载即通过它逐请求更换 prompt。
- 未收到 `data: [DONE]` 就结束的流、包含错误事件的流、或非 200 状态码均计为错误。

```bash
./bin/inferctl bench -stream -url http://127.0.0.1:8080/v1/completions \
  -body '{"prompt":"paged kv cache inference","max_tokens":32,"stream":true}' -c 8 -d 5s
```

### 复现压测矩阵

```bash
scripts/stress_matrix.sh
# 可覆盖参数：BACKENDS="epoll io_uring" CONCURRENCIES="1 8 32 128" HITS="0 50 90" RUNS=5 DURATION=5s WARMUP=2s
```

脚本会构建 Release 服务端与 `inferctl`，用 `scripts/gen_prefix_prompts.py` 生成确定性负载（所选单词可精确映射到指定 token id），每个矩阵单元重启一次 `infer_server`，并输出 `bench/results/stress_raw.{csv,json}`、`bench/results/stress_summary.csv`、`bench/results/environment.txt` 与 [`docs/STRESS_REPORT.md`](./docs/STRESS_REPORT.md)。

### 实测结果（每个单元 5 轮 × 5 s 取中位数）

8 核 Intel Xeon 虚拟机，本机回环，128 token 提示词，每请求生成 32 token，SSE 流式，`--kv-blocks 512 --max-batch 16`。完整表格（含 P50/P95 与多轮波动）见压测报告。

| 前缀负载（实测命中率） | 并发 | epoll QPS | io_uring QPS | epoll TTFT P99 (ms) | io_uring TTFT P99 (ms) | epoll TPOT P99 (ms) | io_uring TPOT P99 (ms) |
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

全部 120 轮测量合计：1,043,551 个成功请求，客户端错误 0，服务端失败 0，KV 抢占 0。

**客观解读**

- 12 组对应单元中 io_uring / epoll 的 QPS 中位数比值为 0.95x–1.05x，处于实测多轮波动范围（2.5%–16.4%）之内。在该回环负载下两种后端没有稳定的快慢之分；负载主要由单调度线程上的 prefill/decode 计算决定。
- 并发从 8 起吞吐饱和在约 1.9k–2.0k 请求/秒（约 6 万输出 token/秒）；继续提高并发主要因排队推高 TTFT（P99 在 c=1 约 0.7–0.8 ms，c=128 约 66–79 ms）。
- 实测前缀缓存命中率从 0% 提升到约 90% 时，QPS 变化在 -2.5% 到 +4.9% 之间。前缀缓存复用的是 KV 块（内存），但每个提示词 token 仍会执行 prefill 计算，因此当前版本中命中前缀并不会减少 prefill 计算量。

### 局限性

- 单台 8 vCPU 虚拟机同时运行服务端与压测客户端，且仅测试本机回环 TCP。
- 使用确定性的合成 Q8_0 权重与简单分词器：结果反映的是服务、调度与 KV 路径性能，而非真实模型或 GPU 性能。
- SSE 流式响应在 `[DONE]` 后关闭连接，因此这些数据与上文基于 keep-alive 的非流式表格不能直接比较。
- 本内核上 io_uring 与 SQPOLL 均可用；SQPOLL 未纳入 Phase 5 矩阵。

---

## Phase 6：真实预训练小模型接入（SmolLM2-135M）与真正的前缀缓存跳过重算（v0.6.0）

Phase 6 补齐了 Phase 5 留下的两个核心短板：通过仓库自研零拷贝 `SafetensorsFile` 读取器运行**真实预训练开源 Decoder-Only LLM**，并让 RadixTree 前缀缓存命中时**真正跳过已缓存前缀的 prefill 计算**（而不仅仅是复用 KV 块内存）。

### 1. 真实模型与分词器实现
- **模型**：[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)（Apache-2.0，`LlamaForCausalLM`：30 层、`hidden_size=576`、`intermediate_size=1536`、9 Q 头 / 3 KV 头 3:1 GQA、`head_dim=64`、`vocab_size=49152`、`rms_norm_eps=1e-5`、`rope_theta=100000`、共享词嵌入 LM Head，257 MB BF16 safetensors）。
- **零依赖 ByteLevel BPE 分词器**（`cpp/include/infer/tokenizer.hpp`、`cpp/src/tokenizer.cpp`）：直接解析 Hugging Face `tokenizer.json`，完整支持 `Digits(individual_digits=true)`、GPT-2 正则预分词、字节到 Unicode 映射、BPE 合并及特殊 token。
- **Llama 架构前向引擎**（`cpp/include/infer/llama_model.hpp`、`cpp/src/llama_model.cpp`）：通过 `SafetensorsFile::open()`（POSIX `mmap`）加载 BF16/F16/F32 权重，实现 RMSNorm、半拆分 RoPE、基于 `PagedKVCache` 的 GQA Paged Attention、SwiGLU MLP、共享 LM Head、prefill 批量 GEMM、多线程并行投影（`--threads`）以及 `--quant f32|q8_0` 两种精度模式。
- **运行方式**：
  ```bash
  ./scripts/download_model.sh                          # 下载 SmolLM2-135M 至 models/（已加入 .gitignore）
  ./build-release/infer_server --model-dir models/SmolLM2-135M --quant q8_0 --threads 8 --port 8080
  ```
  不传 `--model-dir` 时仍默认使用合成 Q8_0 压测模式，保持向后兼容。

### 2. 与 Hugging Face Transformers（FP32）参考精度对比
通过 `scripts/verify_reference.py` 与 `transformers 5.27.1` / `torch 2.16.0+cpu` 对比 4 条提示词（含数字、缩写、多行与制表符）以及 168-token 公共领域文本（葛底斯堡演说）的困惑度（Perplexity）：

| 模式 | 分词 ID 完全一致 | Logits 最大绝对误差 | Logits 最小余弦相似度 | 贪心生成一致（4×24 tok） | 困惑度 PPL（168 tok） |
|---|---:|---:|---:|---:|---:|
| Hugging Face FP32（参考） | — | 0 | 1.00000000 | 96 / 96 | 9.7501 |
| `infer-runtime` **F32** | **100% (4/4)** | **3.7e-5** | **0.99999988** | **96 / 96 (100%)** | **9.7502**（`Δ = 0.0001`） |
| `infer-runtime` **Q8_0** | **100% (4/4)** | 0.7349 | 0.99902743 | 75 / 96 | **9.8538**（`Δ = +0.1037`） |

实测贪心续写示例（`SmolLM2-135M`，F32）：
- 输入：`"In computer science, a hash table is a data structure that"`
- 输出：`" stores a set of keys and their associated values. The key is the unique identifier for each element in the set, while"`

### 3. 真正的前缀缓存跳过重算与实测加速
- `PagedKVCache` 新增物理块级 `kv_ready` 状态（新分配/淘汰时清零，KV 写入后经 `mark_kv_ready()` 置位，`swap_in_sequence()` 恢复时同步置位），并提供 `ready_prefix_tokens(seq_id)`。
- `ContinuousScheduler` 在 prefill 前查询已就绪前缀长度，只对未命中后缀 `[start_pos, n)` 执行前向计算；当整个 prompt 100% 命中缓存（`cached == n`）时，仅以 `write_kv = false` 重算最后一个 token 获取 logits，绝不覆盖共享的已缓存 KV 块。
- 跳过的 token 数实时计入 `infer_prefix_skipped_tokens_total`（`/v1/metrics`）和 `usage.cached_prompt_tokens`（`/v1/completions`）。

在 `./build-release/bench_real_model --mode bench_prefix --threads 8` 上实测（6 个请求共享 128-token 系统前缀，总 prompt 885 tokens，每请求生成 16 tokens；跳过 768/885 = **86.8%** prompt 计算）：

| 模式 | 前缀缓存 | 跳过 Token 数 | 平均 TTFT | TTFT 加速 | 平均总延迟 | 生成吞吐 | 与无缓存输出一致 |
|---|---|---:|---:|---:|---:|---:|---:|
| **F32** | 关闭 | 0 / 885 | 322.52 ms | 1.00× | 607.05 ms | 26.32 tok/s | — |
| **F32** | **开启（Radix）** | **768 / 885** | **86.77 ms** | **3.72× (-73.1%)** | **361.69 ms** | **44.14 tok/s (+67.7%)** | **YES (100%)** |
| **Q8_0** | 关闭 | 0 / 885 | 184.12 ms | 1.00× | 338.50 ms | 47.16 tok/s | — |
| **Q8_0** | **开启（Radix）** | **768 / 885** | **44.81 ms** | **4.11× (-75.7%)** | **187.58 ms** | **84.96 tok/s (+80.2%)** | **YES (100%)** |

### 4. 验证结果与客观局限
- **测试验证**：Release（`-Wall -Wextra -Wpedantic` 零警告）、**ASan+UBSan**、**TSan** 下全部 29 项测试 100% 通过，覆盖部分命中、100% 全量命中、4 线程并发、LRU 淘汰与 Recompute/SwapOut 抢占下的输出等价性，以及真实 SmolLM2-135M 端到端 HTTP 推理（无权重时自动干净跳过）；`pybind11` 与 `inferctl`（`go vet`、`go test -race`）全部通过。
- **当前局限**：目前为纯 CPU 后端（尚未接入 CUDA/GPU）；仅实现贪心 argmax 解码（尚未实现 temperature/top-p/top-k 采样）；批量 GEMM 目前作用于单序列 prefill，尚未将多并发序列的 decode 步合并为跨序列批量 GEMM。

---

## Phase 7：跨序列融合批量 Decode、分块 Prefill 与可复现采样（v0.7.0）

Phase 7 将多个并发真实模型序列的 decode 步融合为单次批量前向计算，使 QKV/O 投影、SwiGLU MLP 和 LM Head 在多序列间共享权重读取；同时加入可选分块 prefill，以及经过严格参数校验的完整采样与停止序列控制。

### 1. 跨序列融合批量 Decode 与分块 Prefill
- **融合批量 Decode**（`LlamaModel::forward_decode_batch`，位于 `cpp/src/llama_model.cpp`，已接入 `ContinuousScheduler::execute_step`）：
  - 单步内所有处于 decode 阶段的活跃序列合并为一次 `M = B` 的批量 GEMM（共享权重读取），同时对每条序列独立执行 RoPE、KV 写入与并行 GQA Paged Attention（`B × num_heads` 并行拆分）。
  - 将 `LlamaModel::linear_forward` 升级为对 `M == 1` 与 `M > 1` 统一按输出行 `N` 切分到 `--threads` 线程，既保持全部核心满载，又让每个加载的权重块在 `B` 条序列间复用。
  - 默认开启（可通过 `--no-batched-decode` 关闭做 A/B 对比）。
- **可选分块 Prefill**（`--prefill-chunk-size <N>`）：限制每步处理的 prompt token 上限，避免长 prompt 阻塞活跃序列的 decode 吐字。

### 2. 采样策略、停止序列与严格参数校验
- **采样引擎**（`cpp/include/infer/sampling.hpp`、`cpp/src/sampling.cpp`）：
  - 支持 `temperature`（默认 `0.0` 即贪心 argmax）、`top_k`、`top_p`（核采样）、`repetition_penalty`（CTRL/HF 定义）、`stop`（单个字符串或最多 16 个非空字符串数组，单条 ≤256 字节）以及请求级 `seed`。
  - **跨抢占可复现**：每步随机数由 `SplitMix64(seed ^ SplitMix64(step_index))` 确定性生成，保证在 `Recompute` 与 `SwapOut` 抢占及任意批处理顺序下采样结果完全一致。
  - **严格校验**：非法类型或越界参数（`temperature < 0`、`top_k < 0`、`top_p <= 0 || top_p > 1`、`repetition_penalty <= 0`、空停止串或负 `seed`）直接返回 HTTP `400 Bad Request`。

### 3. 正确性复核与交错 A/B 基准测试（`SmolLM2-135M`，8 线程）
- **Hugging Face FP32 精度复核**（`scripts/verify_reference.py`）：完全保持一致——分词 100% 一致，`max_abs_err = 3.7e-5`，`min_cos = 0.99999988`，96/96 贪心 token 完全一致，葛底斯堡演说困惑度 `9.7502` vs HF `9.7501`。
- **批量 vs 单序列等价性**：在 F32 与 Q8_0 的全部并发档位（`c = 1, 2, 4, 8`）下，融合批量 decode 与单序列贪心输出 100% 逐 token 一致。

通过 `./build-release/bench_real_model --mode bench_batched_decode --threads 8 --max-new-tokens 16` 实测（每并发档位 3 轮交错 A/B 中位数）：

#### Q8_0 模式（SmolLM2-135M，8 线程）
| 并发数 | 未融合 tok/s | 融合批量 tok/s | 吞吐加速 | 未融合平均 TPOT | 融合平均 TPOT | 输出完全一致 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 81.06 | 89.09 | 1.10× | 11.01 ms | 10.08 ms | YES |
| 2 | 80.86 | **122.16** | **1.51×** | 23.29 ms | **13.86 ms** (-40.5%) | YES |
| 4 | 84.66 | **156.55** | **1.85×** | 44.24 ms | **21.93 ms** (-50.4%) | YES |
| 8 | 96.97 | **178.56** | **1.84×** | 75.36 ms | **36.19 ms** (-52.0%) | YES |

#### F32 模式（SmolLM2-135M，8 线程）
| 并发数 | 未融合 tok/s | 融合批量 tok/s | 吞吐加速 | 未融合平均 TPOT | 融合平均 TPOT | 输出完全一致 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 46.46 | 44.98 | 0.97×（-3.2%，测量波动） | 20.07 ms | 21.29 ms | YES |
| 2 | 47.22 | **71.34** | **1.51×** | 40.45 ms | **25.50 ms** (-37.0%) | YES |
| 4 | 52.52 | **123.17** | **2.35×** | 72.91 ms | **28.33 ms** (-61.1%) | YES |
| 8 | 51.16 | **139.11** | **2.72×** | 150.74 ms | **47.54 ms** (-68.5%) | YES |

### 4. 验证与客观局限
- **验证**：Release（零警告）、**ASan+UBSan**、**TSan** 下全部 33 项 C++20 测试 100% 通过；`pybind11` 与 `inferctl`（`go vet`、`go test -race`）全部通过。
- **局限**：仍为纯 CPU 后端；`forward_decode_batch` 每次调用仍存在临时缓冲区分配（无分配 decode 与热点算子剖析留待 Phase 8）；prefill 与 decode 在同一步内分两段执行而非合并为单次不规则矩阵乘；SSE 流式输出遇到跨多 token 边界的停止序列时，前序 token 可能已提前发给客户端（非流式 JSON 会完整裁剪）。

## Phase 8：真实模型算子剖析与优化（v0.8.0）

Phase 8 使用显式的逐算子墙钟计时器剖析 SmolLM2-135M 前向过程（本机没有硬件性能计数器），并针对主要热点进行优化：FP32 GEMM/GEMV 微内核、权重分块的 cache blocking、多 token 投影中去掉每线程临时缓冲区、SIMD Q8_0 量化，以及 prefill 阶段串行的 attention / SwiGLU。

### 1. 逐算子剖析器
- `cpp/include/infer/op_profile.hpp` / `cpp/src/op_profile.cpp`：顺序分段计时器把相邻阶段边界之间的时间归入 13 个算子之一，并按 `prefill`、`decode_single`、`decode_batch` 分别统计。默认关闭（每次前向只有一次 relaxed 原子读），仅由基准程序开启。
- `./build-release/bench_real_model --mode profile --quant f32|q8_0 --threads 8 --max-new-tokens 64` 输出 JSON 分解：14 次 128 token 的 prefill、64 步单序列 decode、64 步 batch=8 的融合批量 decode。
- 原始数据：`bench/results/phase8/op_profile_{before_v070,after}_{f32,q8_0}.json`。v0.7.0 基线是把同样的计时器仅作插桩地打到 `c2807a5` 的副本上测得的。

| 阶段 | F32 v0.7.0 | F32 v0.8.0 | Q8_0 v0.7.0 | Q8_0 v0.8.0 |
|---|---:|---:|---:|---:|
| prefill（14 × 128 token） | 3921.6 ms | 1472.7 ms | 3343.5 ms | 1754.2 ms |
| decode_single（64 步） | 1259.0 ms | 1176.9 ms | 653.9 ms | 702.5 ms |
| decode_batch（64 步，B=8） | 2475.3 ms | 1769.5 ms | 1720.0 ms | 1280.2 ms |

v0.7.0 的热点是线性投影（约占各阶段 70-85%）；prefill 中 `paged_attention` 为串行（16-18%），SwiGLU 也为串行且被计入 `gate_up_proj` 区间。`scratch_alloc` 在所有阶段均 ≤ 0.5%，因此没有做无分配 decode。

### 2. 优化项
- **FP32 GEMM/GEMV 微内核**：寄存器分块的 MR × NR tile，编译期选择 AVX-512F 或 AVX2+FMA；GEMV（`M == 1`）使用 1 × 8 tile；否则使用可移植标量实现。归约顺序与 v0.7.0 不同，F32 logits 在末位有差异（验证 logits 最大绝对差 1.8e-5），但与 HF 的一致性不变。
- **Cache blocking**：`M > 1` 时在权重行分块内遍历 M 面板（F32 为 192 列，Q8_0 为 384 列），使权重分块在激活行之间从缓存复用。
- **线程化投影去掉临时缓冲**：`gemm_f32` / `gemm_q8_0` 新增可选输出行跨度 `ldc`，每个线程把列切片直接写入输出矩阵。
- **SIMD Q8_0 量化**：AVX2 实现，对有限输入与标量路径逐位一致（非有限块回退到标量参考）。Q8_0 验证 logits 与 v0.7.0 逐位一致。
- **并行 prefill attention**：`forward_batch` 按 `S * H` 个 (token, head) 并行。
- **并行 SwiGLU**：当 `S * I >= 4096` 时在工作线程池上切分。

### 3. 与 v0.7.0 的交错 A/B（SmolLM2-135M，8 线程，5 轮交错取中位数，每轮交替顺序）

基线为在独立目录以相同 Release 选项构建的 `c2807a5`（v0.7.0）。原始输出：`bench/results/phase8/ab/`。

| 模式 | 指标 | v0.7.0 中位数 [min, max] | v0.8.0 中位数 [min, max] | 加速比 |
|---|---|---:|---:|---:|
| F32，关闭前缀缓存 | 平均 TTFT | 274.08 ms [256.47, 281.61] | 112.41 ms [104.78, 120.79] | **2.44x** |
| F32，开启前缀缓存 | 平均 TTFT | 58.78 ms [56.71, 61.71] | 31.69 ms [28.98, 37.23] | **1.86x** |
| Q8_0，关闭前缀缓存 | 平均 TTFT | 288.13 ms [274.29, 311.53] | 143.00 ms [130.97, 157.70] | **2.02x** |
| Q8_0，开启前缀缓存 | 平均 TTFT | 50.79 ms [48.96, 55.66] | 29.90 ms [25.33, 30.51] | **1.70x** |

| 量化 | 并发 | v0.7.0 批量 decode tok/s | v0.8.0 批量 decode tok/s | 比值 | v0.7.0 非批量 tok/s | v0.8.0 非批量 tok/s | 比值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F32 | 1 | 47.78 | 54.00 | 1.13x | 48.07 | 51.74 | 1.08x |
| F32 | 4 | 111.42 | 134.62 | 1.21x | 49.94 | 55.80 | 1.12x |
| F32 | 8 | 148.02 | 191.79 | 1.30x | 50.51 | 56.92 | 1.13x |
| Q8_0 | 1 | 97.07 | 102.49 | 1.06x | 91.60 | 89.66 | 0.98x |
| Q8_0 | 4 | 180.94 | 225.38 | 1.25x | 97.19 | 96.14 | 0.99x |
| Q8_0 | 8 | 198.08 | 287.48 | **1.45x** | 98.25 | 101.10 | 1.03x |

单序列 decode（`M == 1`，受内存带宽限制的 GEMV）基本不变：F32 提升约 8-13%，Q8_0 在噪声范围内（0.97-1.06x）。A/B 中 40 次等价性检查全部为 token 完全一致。

### 4. 正确性
- **HF F32 参考**：分词完全一致，96/96 贪心 token 一致，`max_abs_err = 3.4e-5`，Gettysburg 困惑度 `9.7502` vs HF `9.7501`。
- **Q8_0 对比 v0.7.0**：验证 logits 逐位一致；对比 HF 的 PPL 为 `9.8538`。

### 5. 验证与客观局限
- **验证**：全新 Release 构建（`-Wall -Wextra -Wpedantic`，0 警告）；Release、ASan+UBSan、TSan 下 35 项 C++ 测试全部通过；`pybind11` 导入、`tools/inferctl` 的 `go vet` 与 `go test -race ./...` 通过。
- **TSan 耗时**：完整 TSan 测试在 v0.7.0（453 s）与本版本（450-451 s）都约需 450 s 墙钟时间，因为 sanitizer 构建关闭了 `-march=native`（标量内核）且 TSan 会插桩真实模型测试。测试能正常完成并通过；stdout 重定向到文件时为块缓冲，运行中看起来可能像卡住。未发现死锁或数据竞争，也没有缩减测试负载。
- **局限**：纯 CPU；单序列 decode 没有明显加速；未改动权重打包与线程池唤醒开销；每次调用的临时激活缓冲仍存在（实测 ≤ 0.5%）；本版本未加入真实模型的 Q4_0 / 混合精度；已知的 SSE 停止序列前缀泄漏留待 Phase 9。


## Phase 9：真实模型健壮性与服务报告（v0.9.0）

Phase 9 加固 SmolLM2 真实模型路径，修复调度器忙循环和断连后继续生成的问题，阻止停止序列的部分前缀泄漏到 SSE 流，通过 pybind11 暴露真实模型，并给出实测服务延迟。

### 1. 加固
- **畸形 `tokenizer.json`**：token id 改为带溢出检查的无符号累加（此前超长数字串会发生有符号溢出，属于未定义行为），大于 2^21 的 id 在触发巨大的 `id_to_token_` 扩容前被拒绝。
- **畸形 `config.json`**：根节点必须是 JSON 对象，并通过严格的 RFC 8259 语法检查（尾部垃圾、`NaN`、截断都会被拒绝）。整数字段必须是范围内的整数；`bos_token_id`/`eos_token_id` 必须在 `[0, vocab_size)`；`head_dim` 必须为偶数。
- **张量形状**：逐个权重检查精确形状，元素个数相同但被转置的张量会被拒绝。
- **RoPE 上下文**：RoPE 表此前只覆盖 4096 个位置并截断之后的位置；现在覆盖配置的 `max_position_embeddings`（SmolLM2 为 8192）。
- **请求**：非字符串 prompt 和非法 UTF-8（过长编码、代理项、截断序列）返回 HTTP 400。非法采样参数原本就会被拒绝，本次补充了回归测试。
- **超长 prompt**：所需 KV 块超过池容量（或超过模型上下文）的 prompt 返回 HTTP 400 `prompt too long`，不再被无限重试。
- **断连**：客户端在生成过程中断开时，请求在下一个调度步被取消并释放 KV 块（epoll 与 io_uring）。
- **模糊测试**：`cpp/fuzz/fuzz_tokenizer.cpp` 与 `cpp/fuzz/fuzz_model_config.cpp`（libFuzzer + ASan + UBSan）。

### 2. 发现并修复的问题
- **无法服务的 prompt 导致调度器忙循环**：准入逻辑对大于 KV 池的 prompt 每轮都重试 `allocate_sequence`，调度线程占满一个核，之后的请求全部挂起。问题来自先前运行遗留的服务进程（pid 896407，端口 18090）：5 秒内 501 个 CPU tick，调度线程采样位于 `PagedKVCache::allocate_sequence` 中反复分配并回滚；该进程上的后续请求一直没有响应。用该二进制的副本加重现：约 6000 token 的 prompt 之后为 501 tick / 5 秒，后续请求超时。修复后同样的 prompt 约 11 ms 返回 400，后续请求成功，空闲服务 10 秒内使用 6 个 CPU tick（约单核 0.6%）。另加一道保护：没有运行中序列时若分配失败，直接让等待中的请求失败。
- **io_uring 非流式断连**：io_uring 把生成期间的对端关闭当作半关闭，继续解码。非流式客户端断开后，进程在 2 秒窗口内使用 594 个 CPU tick；流式断连原本会在发送失败时被发现。现在 io_uring 与 epoll 一样关闭连接并取消请求。副作用（与 epoll 一致）：等待响应时只关闭写端的客户端也会被视为断开。
- **SSE 停止序列泄漏**：多 token 停止串的部分前缀可能在停止串完成前被流出，且调度器截断了最后一个 token 片段，导致累积文本丢失停止串。现在流式输出会扣留任何构成停止序列真前缀的后缀（以及不完整的结尾 UTF-8），仅在停止串未完成或生成结束时才发出。

### 3. Python
```python
import infer_runtime as ir
m = ir.RealModel("models/SmolLM2-135M", quant="f32", threads=8)  # quant: "f32" 或 "q8_0"
print(m.config())
print(m.generate("The capital of France is", max_new_tokens=8)["text"])
```

### 4. 真实模型服务报告
SmolLM2-135M，8 个服务线程，`--kv-blocks 512`，epoll，本机回环，使用 `inferctl bench -stream` 流式压测，每个请求生成 32 个 token，每格 10 秒，3 轮，每个测试格使用全新服务进程。`inferctl` 每次调用都从 bodies 文件第一行重新开始，复用服务进程会让重复 prompt 变成完整前缀缓存命中，因此每格重启服务。所有请求体互不相同。"unique" prompt 为 64-92 token，相邻 prompt 最多共享 5 个开头 token。"shared_prefix" prompt 为 73-77 token，共享 59 token 的前缀。表中数值为 3 轮的中位数。原始 JSON：`bench/results/phase9/`。脚本：`scripts/phase9_serving_bench.sh`。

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

- 前缀复用降低 TTFT P50：F32 unique -> shared 为 66.0 -> 39.5 ms（c=1）、133.7 -> 94.2 ms（c=4）、314.1 -> 184.4 ms（c=8）；Q8_0 为 72.9 -> 34.9 ms（c=1）、171.6 -> 89.7 ms（c=4）、349.0 -> 161.0 ms（c=8）。
- Q8_0 相对 F32 的输出吞吐：unique 在 c=1/4/8 为 1.56x / 1.20x / 1.14x；shared prefix 为 1.59x / 1.55x / 1.57x。
- 加载模型后的 RSS：F32 约 996.7 MiB，Q8_0 约 633.0 MiB；压测后约 999 MiB 与 636-638 MiB。
- 本次 c=1 unique 的 Q8_0 TTFT P50（72.9 ms）高于 F32（66.0 ms）；这里 Q8_0 对 decode（TPOT）的帮助大于 prefill。

### 5. 验证与局限
- 全新 Release 构建（`-Wall -Wextra -Wpedantic`）0 警告。Release、ASan+UBSan、TSan 下 39/39 项 C++ 测试通过，包括新增的 Phase 9 测试。pybind11 `RealModel` 可加载 F32 与 Q8_0 并在 python3 中生成。`tools/inferctl` 的 `go vet ./...` 与 `go test -race ./...` 通过。
- 修复后的模糊测试：tokenizer 用例 61 秒 1297 次，config/加载器用例 93 秒 512 次，无崩溃。
- 局限：c=1 每轮只有约 15-27 个请求，P99 较粗。单台共享 8 vCPU 虚拟机，仅回环。io_uring 现在也会取消半关闭的客户端，与 epoll 一致。会超出上下文或 KV 池的生成长度会被截短而不是拒绝。
