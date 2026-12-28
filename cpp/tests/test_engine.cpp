#include "infer/kv_cache.hpp"
#include "infer/lockfree_queue.hpp"
#include "infer/memory_pool.hpp"
#include "infer/metrics.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"
#if defined(__linux__)
#include "infer/server.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <sys/time.h>
#include <cerrno>
#endif

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <cstdlib>
#include <algorithm>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";   \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

void test_memory_pool() {
    infer::AlignedSlabPool pool(32, 100, 64);
    CHECK(pool.total_blocks() == 32);
    CHECK(pool.block_size() == 128);

    std::vector<void*> ptrs;
    for (int i = 0; i < 32; ++i) {
        void* p = pool.allocate();
        CHECK(p != nullptr);
        CHECK((reinterpret_cast<std::uintptr_t>(p) % 64) == 0);
        ptrs.push_back(p);
    }
    CHECK(pool.allocate() == nullptr);
    CHECK(pool.stats().oom_count == 1);
    CHECK(pool.stats().used_blocks == 32);

    CHECK(pool.deallocate(ptrs[0]) == true);
    CHECK(pool.deallocate(ptrs[0]) == false);
    for (std::size_t i = 1; i < ptrs.size(); ++i) {
        CHECK(pool.deallocate(ptrs[i]) == true);
    }
    CHECK(pool.stats().used_blocks == 0);

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&pool] {
            for (int iter = 0; iter < 5000; ++iter) {
                void* p = pool.allocate();
                if (p != nullptr) {
                    std::memset(p, 0x5A, 64);
                    pool.deallocate(p);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(pool.stats().used_blocks == 0);
    std::cout << "[PASS] test_memory_pool\n";
}

void test_lockfree_queues() {
    constexpr std::uint64_t kSpscCount = 100000;
    infer::SPSCQueue<std::uint64_t, 1024> spsc;
    std::uint64_t spsc_sum = 0;

    std::thread prod([&] {
        for (std::uint64_t i = 1; i <= kSpscCount; ++i) {
            while (!spsc.try_push(i)) {
                std::this_thread::yield();
            }
        }
    });
    std::thread cons([&] {
        std::uint64_t v = 0;
        for (std::uint64_t i = 0; i < kSpscCount; ++i) {
            while (!spsc.try_pop(v)) {
                std::this_thread::yield();
            }
            spsc_sum += v;
        }
    });
    prod.join();
    cons.join();
    CHECK(spsc_sum == (kSpscCount * (kSpscCount + 1)) / 2);

    constexpr std::uint64_t kPerProd = 25000;
    constexpr int kProds = 4;
    constexpr int kCons = 4;
    infer::MPMCQueue<std::uint64_t> mpmc(1024);
    std::atomic<std::uint64_t> total_popped{0};
    std::atomic<std::uint64_t> total_sum{0};

    std::vector<std::thread> producers;
    std::vector<std::thread> consumers;
    for (int p = 0; p < kProds; ++p) {
        producers.emplace_back([&, p] {
            for (std::uint64_t i = 1; i <= kPerProd; ++i) {
                const std::uint64_t val = static_cast<std::uint64_t>(p) * kPerProd + i;
                while (!mpmc.try_push(val)) {
                    std::this_thread::yield();
                }
            }
        });
    }
    const std::uint64_t expected_total = static_cast<std::uint64_t>(kProds) * kPerProd;
    for (int c = 0; c < kCons; ++c) {
        consumers.emplace_back([&] {
            std::uint64_t v = 0;
            while (total_popped.load(std::memory_order_relaxed) < expected_total) {
                if (mpmc.try_pop(v)) {
                    total_sum.fetch_add(v, std::memory_order_relaxed);
                    total_popped.fetch_add(1, std::memory_order_relaxed);
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (auto& t : producers) t.join();
    for (auto& t : consumers) t.join();
    CHECK(total_popped.load() == expected_total);
    CHECK(total_sum.load() == (expected_total * (expected_total + 1)) / 2);
    std::cout << "[PASS] test_lockfree_queues\n";
}

void test_kv_cache_prefix_cow_lru() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 8;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 8;
    cfg.enable_prefix_caching = true;

    infer::PagedKVCache kv(cfg);

    std::vector<std::int32_t> prompt1 = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    std::vector<std::int32_t> prompt2 = {10, 20, 30, 40, 50, 60, 70, 80, 99};
    CHECK(kv.allocate_sequence(1, prompt1));
    CHECK(kv.allocate_sequence(2, prompt2));

    auto st = kv.stats();
    CHECK(st.prefix_hit_blocks == 2);
    CHECK(st.active_blocks == 4);

    std::vector<float> k1(8, 1.5f), v1(8, 2.5f);
    CHECK(kv.write_kv(1, 8, 0, 0, k1.data(), v1.data()));
    CHECK(kv.fork_sequence(1, 3));

    std::vector<std::uint32_t> bt1, bt3;
    std::size_t nt1 = 0, nt3 = 0;
    CHECK(kv.get_block_table(1, bt1, nt1));
    CHECK(kv.get_block_table(3, bt3, nt3));
    CHECK(bt1 == bt3);

    CHECK(kv.append_token(3, 101));
    CHECK(kv.stats().cow_copies == 1);
    CHECK(kv.get_block_table(3, bt3, nt3));
    CHECK(bt3.back() != bt1.back());

    CHECK(kv.free_sequence(1));
    CHECK(kv.free_sequence(2));
    CHECK(kv.free_sequence(3));
    CHECK(kv.stats().cached_evictable_blocks == 2);

    std::vector<std::int32_t> big_prompt(28);
    for (int i = 0; i < 28; ++i) big_prompt[static_cast<std::size_t>(i)] = 1000 + i;
    CHECK(kv.allocate_sequence(4, big_prompt));
    CHECK(kv.stats().lru_evictions >= 1);
    CHECK(kv.free_sequence(4));
    std::cout << "[PASS] test_kv_cache_prefix_cow_lru\n";
}

void test_quant_kernels_and_paged_attention() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    constexpr std::size_t kVecN = 1024;
    std::vector<float> orig(kVecN), deq(kVecN);
    for (float& x : orig) x = dist(rng);
    std::vector<infer::BlockQ8_0> q8(kVecN / infer::kQ8GroupSize);
    infer::quantize_q8_0(orig.data(), q8.data(), kVecN);
    infer::dequantize_q8_0(q8.data(), deq.data(), kVecN);
    const auto err = infer::compute_quant_error(orig.data(), deq.data(), kVecN);
    CHECK(err.cosine_similarity > 0.9999);
    CHECK(err.sqnr_db > 35.0);

    constexpr std::size_t M = 8, N = 32, K = 128;
    std::vector<float> A(M * K), B(N * K), C_ref(M * N), C_f32(M * N), C_q8(M * N);
    for (float& x : A) x = dist(rng);
    for (float& x : B) x = dist(rng);

    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) acc += A[m * K + k] * B[n * K + k];
            C_ref[m * N + n] = acc;
        }
    }

    infer::gemm_f32(A.data(), B.data(), C_f32.data(), M, N, K);
    const auto f32_err = infer::compute_quant_error(C_ref.data(), C_f32.data(), M * N);
    CHECK(f32_err.max_abs_error < 1e-4);

    std::vector<infer::BlockQ8_0> B_q8((N * K) / infer::kQ8GroupSize);
    infer::quantize_q8_0(B.data(), B_q8.data(), N * K);
    infer::gemm_q8_0(A.data(), B_q8.data(), C_q8.data(), M, N, K);
    const auto q8_err = infer::compute_quant_error(C_ref.data(), C_q8.data(), M * N);
    CHECK(q8_err.cosine_similarity > 0.999);

    constexpr std::size_t seq_len = 37;
    constexpr std::size_t head_dim = 64;
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 16;
    cfg.block_size_tokens = 16;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = head_dim;
    infer::PagedKVCache kv(cfg);

    std::vector<std::int32_t> toks(seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) toks[i] = static_cast<std::int32_t>(i + 1);
    CHECK(kv.allocate_sequence(77, toks));

    std::vector<float> query(head_dim), keys(seq_len * head_dim), vals(seq_len * head_dim);
    for (float& x : query) x = dist(rng);
    for (float& x : keys) x = dist(rng);
    for (float& x : vals) x = dist(rng);
    for (std::size_t t = 0; t < seq_len; ++t) {
        CHECK(kv.write_kv(77, t, 0, 0, keys.data() + t * head_dim, vals.data() + t * head_dim));
    }

    std::vector<float> out_ref(head_dim), out_paged(head_dim);
    infer::reference_attention_f32(query.data(), keys.data(), vals.data(), seq_len, head_dim, out_ref.data());
    CHECK(infer::paged_attention_f32(query.data(), kv, 77, 0, 0, out_paged.data()));
    const auto attn_err = infer::compute_quant_error(out_ref.data(), out_paged.data(), head_dim);
    CHECK(attn_err.max_abs_error < 1e-5);
    CHECK(attn_err.cosine_similarity > 0.999999);
    std::cout << "[PASS] test_quant_kernels_and_paged_attention (isa=" << infer::active_simd_isa()
              << ", q8_cos=" << q8_err.cosine_similarity << ", attn_max_err=" << attn_err.max_abs_error << ")\n";
}

void test_metrics_and_scheduler() {
    infer::MetricsRegistry reg;
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&reg] {
            for (int i = 1; i <= 1000; ++i) {
                reg.requests_total.add(1);
                reg.request_latency_us.record_us(static_cast<std::uint64_t>(i));
            }
        });
    }
    for (auto& t : ths) t.join();
    CHECK(reg.requests_total.load() == 4000);
    const auto snap = reg.request_latency_us.snapshot();
    CHECK(snap.count == 4000);
    CHECK(snap.p50_us >= 450 && snap.p50_us <= 600);
    CHECK(snap.p99_us >= 950 && snap.p99_us <= 1100);

    infer::SchedulerConfig scfg;
    scfg.max_batch_size = 8;
    scfg.hidden_dim = 64;
    scfg.vocab_size = 128;
    scfg.kv_config.num_blocks = 64;
    scfg.kv_config.block_size_tokens = 4;
    scfg.kv_config.num_layers = 1;
    scfg.kv_config.num_kv_heads = 1;
    scfg.kv_config.head_dim = 64;

    infer::ContinuousScheduler sched(scfg);
    sched.start();

    std::vector<std::thread> clients;
    std::atomic<int> ok_cnt{0};
    for (int c = 0; c < 4; ++c) {
        clients.emplace_back([&, c] {
            for (int r = 0; r < 5; ++r) {
                const std::string prompt = "system prompt shared prefix block user " + std::to_string(c);
                auto res = sched.infer_sync(prompt, 6);
                if (res.ok && res.output_tokens.size() == 6) {
                    ok_cnt.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : clients) t.join();
    sched.stop();

    CHECK(ok_cnt.load() == 20);
    CHECK(sched.metrics().requests_completed.load() == 20);
    CHECK(sched.kv_cache().stats().prefix_hit_blocks > 0);
    std::cout << "[PASS] test_metrics_and_scheduler (prefix_hits="
              << sched.kv_cache().stats().prefix_hit_blocks << ")\n";
}


void test_q8_gemm_tail_tiles_match_reference() {
    // Shapes that exercise 4x4 tiles plus M%4 / N%4 tails and the M=1 decode path.
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const std::vector<std::array<std::size_t, 3>> shapes = {{1, 128, 64}, {1, 131, 64}, {3, 7, 96},
                                                           {5, 13, 256}, {6, 33, 128}, {17, 65, 64}};
    for (const auto& sh : shapes) {
        const std::size_t M = sh[0], N = sh[1], K = sh[2];
        std::vector<float> A(M * K), B(N * K), C(M * N);
        for (float& x : A) x = dist(rng);
        for (float& x : B) x = dist(rng);
        std::vector<infer::BlockQ8_0> A_q8(M * K / infer::kQ8GroupSize), B_q8(N * K / infer::kQ8GroupSize);
        infer::quantize_q8_0(A.data(), A_q8.data(), M * K);
        infer::quantize_q8_0(B.data(), B_q8.data(), N * K);
        std::vector<float> A_deq(M * K), B_deq(N * K);
        infer::dequantize_q8_0(A_q8.data(), A_deq.data(), M * K);
        infer::dequantize_q8_0(B_q8.data(), B_deq.data(), N * K);
        infer::gemm_q8_0(A.data(), B_q8.data(), C.data(), M, N, K);
        double max_err = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    ref += static_cast<double>(A_deq[m * K + k]) * static_cast<double>(B_deq[n * K + k]);
                }
                max_err = std::max(max_err, std::fabs(ref - static_cast<double>(C[m * N + n])));
            }
        }
        CHECK(max_err < 1e-2);
    }
    std::cout << "[PASS] test_q8_gemm_tail_tiles_match_reference (kernel=" << infer::q8_kernel_isa() << ")\n";
}

#if defined(__linux__)
std::string http_exchange(std::uint16_t port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return "";
    }
    ::send(fd, raw_req.data(), raw_req.size(), MSG_NOSIGNAL);
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;  // interrupted by a signal: retry
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return resp;
}

void test_linux_epoll_server() {
    infer::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.scheduler.kv_config.num_blocks = 64;
    cfg.scheduler.kv_config.head_dim = 64;

    infer::InferenceServer server(cfg);
    CHECK(server.start());
    const std::uint16_t port = server.bound_port();
    CHECK(port > 0);

    std::thread srv_thread([&] { server.serve_forever(); });

    const std::string health =
        http_exchange(port, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(health.find("200 OK") != std::string::npos);
    CHECK(health.find("\"backend\":\"epoll\"") != std::string::npos);

    const std::string body = "{\"prompt\":\"paged kv cache inference\",\"max_tokens\":4,\"stream\":false}";
    const std::string comp = http_exchange(
        port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
              "Content-Length: " +
                  std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
    CHECK(comp.find("200 OK") != std::string::npos);
    CHECK(comp.find("\"completion_tokens\":4") != std::string::npos);

    const std::string sse_body = "{\"prompt\":\"stream test\",\"max_tokens\":3,\"stream\":true}";
    const std::string sse = http_exchange(
        port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
              "Content-Length: " +
                  std::to_string(sse_body.size()) + "\r\nConnection: close\r\n\r\n" + sse_body);
    CHECK(sse.find("text/event-stream") != std::string::npos);
    CHECK(sse.find("data: [DONE]") != std::string::npos);

    const std::string metrics =
        http_exchange(port, "GET /v1/metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(metrics.find("infer_requests_completed_total 2") != std::string::npos);

    server.stop();
    srv_thread.join();
    std::cout << "[PASS] test_linux_epoll_server (port=" << port << ")\n";
}

// Reads one HTTP response (headers + Content-Length body, or SSE until [DONE]
// or EOF) from a keep-alive capable socket, buffering surplus bytes in `pending`.
std::string read_http_response(int fd, std::string& pending) {
    char buf[4096];
    for (;;) {
        const auto hdr_end = pending.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
            const std::string headers = pending.substr(0, hdr_end);
            if (headers.find("text/event-stream") != std::string::npos) {
                while (pending.find("data: [DONE]") == std::string::npos) {
                    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    pending.append(buf, static_cast<std::size_t>(n));
                }
                std::string out = pending;
                pending.clear();
                return out;
            }
            std::size_t clen = 0;
            const auto cl = headers.find("Content-Length:");
            if (cl != std::string::npos) {
                clen = static_cast<std::size_t>(std::strtoull(headers.c_str() + cl + 15, nullptr, 10));
            }
            const std::size_t total = hdr_end + 4 + clen;
            if (pending.size() >= total) {
                std::string out = pending.substr(0, total);
                pending.erase(0, total);
                return out;
            }
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            std::string out = pending;
            pending.clear();
            return out;
        }
        pending.append(buf, static_cast<std::size_t>(n));
    }
}

int connect_local(std::uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    timeval tv{};
    tv.tv_sec = 5;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

std::string post_request(const std::string& body, bool close_after) {
    return "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n" + (close_after ? "Connection: close\r\n" : "") + "\r\n" + body;
}

void test_backend(infer::BackendKind kind, bool sqpoll, const char* expect_backend, bool disable_uring) {
    if (disable_uring) {
        ::setenv("INFER_DISABLE_IO_URING", "1", 1);
    } else {
        ::unsetenv("INFER_DISABLE_IO_URING");
    }
    infer::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.backend = kind;
    cfg.sqpoll = sqpoll;
    cfg.scheduler.kv_config.num_blocks = 256;
    cfg.scheduler.kv_config.head_dim = 64;

    infer::InferenceServer server(cfg);
    CHECK(server.start());
    const std::uint16_t port = server.bound_port();
    CHECK(port > 0);
    std::thread srv_thread([&] { server.serve_forever(); });

    const std::string health =
        http_exchange(port, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(health.find("200 OK") != std::string::npos);
    const std::string want = std::string("\"backend\":\"") + expect_backend + "\"";
    CHECK(health.find(want) != std::string::npos);
    if (disable_uring) {
        CHECK(!server.using_io_uring());
        CHECK(server.backend_detail().find("fallback") != std::string::npos);
    }

    // Keep-alive: many sequential requests on one connection, including
    // fragmented writes and a pipelined pair.
    {
        const int fd = connect_local(port);
        CHECK(fd >= 0);
        std::string pending;
        for (int i = 0; i < 40; ++i) {
            std::string req;
            if (i % 2 == 0) {
                req = "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n";
            } else {
                req = post_request("{\"prompt\":\"keep alive\",\"max_tokens\":5}", false);
            }
            if (i % 4 == 1) {
                // Fragment the request into small writes.
                for (std::size_t off = 0; off < req.size(); off += 7) {
                    const std::size_t len = std::min<std::size_t>(7, req.size() - off);
                    ::send(fd, req.data() + off, len, 0);
                }
            } else {
                ::send(fd, req.data(), req.size(), 0);
            }
            const std::string resp = read_http_response(fd, pending);
            CHECK(resp.find("200 OK") != std::string::npos);
            if (i % 2 == 1) {
                CHECK(resp.find("\"completion_tokens\":5") != std::string::npos);
            }
        }
        const std::string pipe = "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\nGET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n";
        ::send(fd, pipe.data(), pipe.size(), 0);
        CHECK(read_http_response(fd, pending).find("200 OK") != std::string::npos);
        CHECK(read_http_response(fd, pending).find("200 OK") != std::string::npos);
        ::close(fd);
    }

    // Concurrent clients mixing JSON and SSE streaming completions.
    {
        constexpr int kClients = 16;
        constexpr int kReqs = 12;
        std::atomic<int> ok{0};
        std::vector<std::thread> clients;
        for (int c = 0; c < kClients; ++c) {
            clients.emplace_back([&, c] {
                int fd = connect_local(port);
                if (fd < 0) return;
                std::string pending;
                for (int i = 0; i < kReqs; ++i) {
                    const bool stream = ((i + c) % 3) == 0;
                    const std::string body = std::string("{\"prompt\":\"concurrent client\",\"max_tokens\":6,\"stream\":") +
                                             (stream ? "true}" : "false}");
                    // SSE responses are Connection: close, so reconnect afterwards.
                    const std::string req = post_request(body, stream);
                    if (::send(fd, req.data(), req.size(), 0) <= 0) break;
                    const std::string resp = read_http_response(fd, pending);
                    if (stream) {
                        if (resp.find("text/event-stream") != std::string::npos &&
                            resp.find("data: [DONE]") != std::string::npos) {
                            ok.fetch_add(1);
                        }
                        ::close(fd);
                        fd = connect_local(port);
                        pending.clear();
                        if (fd < 0) break;
                    } else if (resp.find("\"completion_tokens\":6") != std::string::npos) {
                        ok.fetch_add(1);
                    }
                }
                if (fd >= 0) ::close(fd);
            });
        }
        for (auto& t : clients) t.join();
        CHECK(ok.load() == kClients * kReqs);
    }

    // Abrupt client disconnects while requests are in flight must not leak or crash.
    for (int i = 0; i < 100; ++i) {
        const int fd = connect_local(port);
        if (fd < 0) continue;
        const std::string req = post_request("{\"prompt\":\"disconnect\",\"max_tokens\":16,\"stream\":true}", false);
        ::send(fd, req.data(), req.size(), 0);
        ::close(fd);
    }
    const std::string health2 =
        http_exchange(port, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(health2.find("200 OK") != std::string::npos);

    server.stop();
    srv_thread.join();
    ::unsetenv("INFER_DISABLE_IO_URING");
    std::cout << "[PASS] test_backend (" << expect_backend << (disable_uring ? ", forced fallback" : "")
              << ", detail=\"" << server.backend_detail() << "\", port=" << port << ")\n";
}

void test_io_uring_probe_and_fallback() {
    ::unsetenv("INFER_DISABLE_IO_URING");
    const auto probe = infer::probe_io_uring();
    std::cout << "[INFO] io_uring probe: available=" << (probe.available ? "yes" : "no")
              << " errno=" << probe.error_code << "\n";
    ::setenv("INFER_DISABLE_IO_URING", "1", 1);
    const auto forced = infer::probe_io_uring();
    CHECK(!forced.available);
    ::unsetenv("INFER_DISABLE_IO_URING");
}
#endif

}  // namespace

int main() {
    test_memory_pool();
    test_lockfree_queues();
    test_kv_cache_prefix_cow_lru();
    test_quant_kernels_and_paged_attention();
    test_metrics_and_scheduler();
    test_q8_gemm_tail_tiles_match_reference();
#if defined(__linux__)
    test_linux_epoll_server();
    test_io_uring_probe_and_fallback();
    test_backend(infer::BackendKind::IoUring, false, "io_uring", false);
    test_backend(infer::BackendKind::IoUring, true, "io_uring-sqpoll", false);
    test_backend(infer::BackendKind::IoUring, false, "epoll", true);
#endif
    extern int run_adversarial_tests();
    g_failures += run_adversarial_tests();
    extern int run_model_loader_tests();
    g_failures += run_model_loader_tests();
    extern int run_phase4_tests();
    g_failures += run_phase4_tests();
    extern int run_phase6_tests();
    g_failures += run_phase6_tests();
    extern int run_phase7_tests();
    g_failures += run_phase7_tests();
    extern int run_phase9_tests();
    g_failures += run_phase9_tests();

    if (g_failures > 0) {
        std::cerr << "FAILED with " << g_failures << " assertion failure(s).\n";
        return 1;
    }
    std::cout << "ALL C++20 ENGINE TESTS PASSED.\n";
    return 0;
}
