#include "infer/kv_cache.hpp"
#include "infer/lockfree_queue.hpp"
#include "infer/memory_pool.hpp"
#include "infer/quant_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

void bench_memory_pool() {
    infer::AlignedSlabPool pool(1024, 4096, 64);
    constexpr std::size_t kIters = 1000000;
    const auto t0 = Clock::now();
    for (std::size_t i = 0; i < kIters; ++i) {
        void* p = pool.allocate();
        pool.deallocate(p);
    }
    const double s = elapsed_sec(t0, Clock::now());
    std::cout << "[BENCH] AlignedSlabPool (64B-aligned 4KiB alloc+free): "
              << std::fixed << std::setprecision(2) << (static_cast<double>(kIters) / s / 1e6)
              << " Mops/s (" << (s * 1e9 / static_cast<double>(kIters)) << " ns/op)\n";
}

void bench_kv_cache_prefix() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 512;
    cfg.block_size_tokens = 16;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;
    cfg.enable_prefix_caching = true;
    infer::PagedKVCache kv(cfg);

    std::vector<std::int32_t> prompt(64);
    for (std::size_t i = 0; i < 64; ++i) prompt[i] = static_cast<std::int32_t>(i + 1);
    kv.allocate_sequence(1, prompt);
    kv.free_sequence(1);

    constexpr std::size_t kIters = 100000;
    const auto t0 = Clock::now();
    for (std::size_t i = 0; i < kIters; ++i) {
        const auto id = static_cast<std::uint64_t>(i + 10);
        kv.allocate_sequence(id, prompt);
        kv.free_sequence(id);
    }
    const double s = elapsed_sec(t0, Clock::now());
    const auto st = kv.stats();
    std::cout << "[BENCH] PagedKVCache (64-tok prompt prefix-hit alloc+free): "
              << std::fixed << std::setprecision(2) << (static_cast<double>(kIters) / s / 1e3)
              << " Kseq/s (prefix_hits=" << st.prefix_hit_blocks << ")\n";
}

void bench_lockfree_queues() {
    constexpr std::uint64_t kSpscN = 2000000;
    infer::SPSCQueue<std::uint64_t, 4096> spsc;
    const auto t0 = Clock::now();
    std::thread p([&] {
        for (std::uint64_t i = 0; i < kSpscN; ++i) {
            while (!spsc.try_push(i)) {
            }
        }
    });
    std::thread c([&] {
        std::uint64_t v = 0;
        for (std::uint64_t i = 0; i < kSpscN; ++i) {
            while (!spsc.try_pop(v)) {
            }
        }
    });
    p.join();
    c.join();
    const double s_spsc = elapsed_sec(t0, Clock::now());
    std::cout << "[BENCH] SPSCQueue (1P1C wait-free): "
              << std::fixed << std::setprecision(2) << (static_cast<double>(kSpscN) / s_spsc / 1e6)
              << " Mops/s\n";

    constexpr std::uint64_t kPerProd = 250000;
    constexpr int kProds = 4;
    constexpr int kCons = 4;
    infer::MPMCQueue<std::uint64_t> mpmc(4096);
    std::atomic<std::uint64_t> popped{0};
    const std::uint64_t total = static_cast<std::uint64_t>(kProds) * kPerProd;

    const auto t1 = Clock::now();
    std::vector<std::thread> ths;
    for (int i = 0; i < kProds; ++i) {
        ths.emplace_back([&] {
            for (std::uint64_t k = 0; k < kPerProd; ++k) {
                while (!mpmc.try_push(k)) {
                }
            }
        });
    }
    for (int i = 0; i < kCons; ++i) {
        ths.emplace_back([&] {
            std::uint64_t v = 0;
            while (popped.load(std::memory_order_relaxed) < total) {
                if (mpmc.try_pop(v)) {
                    popped.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : ths) t.join();
    const double s_mpmc = elapsed_sec(t1, Clock::now());
    std::cout << "[BENCH] MPMCQueue (4P4C lock-free): "
              << std::fixed << std::setprecision(2) << (static_cast<double>(total) / s_mpmc / 1e6)
              << " Mops/s\n";
}

void bench_gemm_and_attention() {
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    constexpr std::size_t M = 64, N = 512, K = 512;
    std::vector<float> A(M * K), B(N * K), C_f32(M * N), C_q8(M * N);
    for (float& x : A) x = dist(rng);
    for (float& x : B) x = dist(rng);

    std::vector<infer::BlockQ8_0> B_q8((N * K) / infer::kQ8GroupSize);
    infer::quantize_q8_0(B.data(), B_q8.data(), N * K);

    infer::gemm_f32(A.data(), B.data(), C_f32.data(), M, N, K);
    infer::gemm_q8_0(A.data(), B_q8.data(), C_q8.data(), M, N, K);

    constexpr int kReps = 50;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) * kReps;

    const auto t0 = Clock::now();
    for (int r = 0; r < kReps; ++r) {
        infer::gemm_f32(A.data(), B.data(), C_f32.data(), M, N, K);
    }
    const double s_f32 = elapsed_sec(t0, Clock::now());

    const auto t1 = Clock::now();
    for (int r = 0; r < kReps; ++r) {
        infer::gemm_q8_0(A.data(), B_q8.data(), C_q8.data(), M, N, K);
    }
    const double s_q8 = elapsed_sec(t1, Clock::now());

    const auto err = infer::compute_quant_error(C_f32.data(), C_q8.data(), M * N);
    std::cout << "[BENCH] GEMM FP32  (" << M << "x" << N << "x" << K << ", " << infer::active_simd_isa()
              << "): " << std::fixed << std::setprecision(2) << (flops / s_f32 / 1e9) << " GFLOPS ("
              << (s_f32 * 1e3 / kReps) << " ms/call)\n";
    std::cout << "[BENCH] GEMM Q8_0  (" << M << "x" << N << "x" << K << ", " << infer::active_simd_isa()
              << "): " << std::fixed << std::setprecision(2) << (flops / s_q8 / 1e9) << " GFLOPS ("
              << (s_q8 * 1e3 / kReps) << " ms/call, speedup=" << (s_f32 / s_q8) << "x, cos="
              << std::setprecision(5) << err.cosine_similarity << ", sqnr=" << std::setprecision(1)
              << err.sqnr_db << " dB)\n";

    for (std::size_t seq_len : {128UL, 512UL, 1024UL}) {
        infer::KVCacheConfig cfg;
        cfg.num_blocks = 128;
        cfg.block_size_tokens = 16;
        cfg.num_layers = 1;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 64;
        infer::PagedKVCache kv(cfg);
        std::vector<std::int32_t> toks(seq_len, 1);
        kv.allocate_sequence(1, toks);
        std::vector<float> q(64, 0.25f), k(64, 0.1f), v(64, 0.2f), out(64);
        for (std::size_t t = 0; t < seq_len; ++t) {
            kv.write_kv(1, t, 0, 0, k.data(), v.data());
        }
        constexpr int kAttnIters = 2000;
        const auto ta0 = Clock::now();
        for (int i = 0; i < kAttnIters; ++i) {
            infer::paged_attention_f32(q.data(), kv, 1, 0, 0, out.data());
        }
        const double sa = elapsed_sec(ta0, Clock::now());
        std::cout << "[BENCH] PagedAttention (seq_len=" << seq_len << ", head_dim=64): "
                  << std::fixed << std::setprecision(2) << (sa * 1e6 / kAttnIters) << " us/op\n";
    }
}


// False-sharing micro-benchmark: three atomics packed into one cache line vs
// each padded to its own 64B line (the layout used by the scheduler's hot atomics).
struct FsPacked {
    std::atomic<std::uint64_t> a{0};
    std::atomic<std::uint64_t> b{0};
    std::atomic<std::uint64_t> c{0};
};
struct FsPadded {
    alignas(64) std::atomic<std::uint64_t> a{0};
    alignas(64) std::atomic<std::uint64_t> b{0};
    alignas(64) std::atomic<std::uint64_t> c{0};
};

template <class S>
double fs_run(int threads) {
    S s;
    constexpr std::uint64_t kIters = 10000000;
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        std::vector<std::thread> ts;
        const auto t0 = Clock::now();
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&s, t] {
                std::atomic<std::uint64_t>& x = (t % 3 == 0) ? s.a : (t % 3 == 1 ? s.b : s.c);
                for (std::uint64_t i = 0; i < kIters; ++i) {
                    x.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& t : ts) t.join();
        best = std::min(best, elapsed_sec(t0, Clock::now()));
    }
    return static_cast<double>(kIters) * threads / best / 1e6;
}

void bench_false_sharing() {
    for (int th : {1, 2, 3, 8}) {
        const double packed = fs_run<FsPacked>(th);
        const double padded = fs_run<FsPadded>(th);
        std::cout << "[BENCH] False sharing (" << th << " threads, packed vs alignas(64)): packed="
                  << std::fixed << std::setprecision(2) << packed << " Mops/s padded=" << padded
                  << " Mops/s speedup=" << (padded / packed) << "x\n";
    }
}

}  // namespace

int main() {
    std::cout << "=== infer-runtime C++20 Micro-Benchmarks (ISA=" << infer::active_simd_isa() << ") ===\n";
    bench_memory_pool();
    bench_kv_cache_prefix();
    bench_lockfree_queues();
    bench_gemm_and_attention();
    bench_false_sharing();
    return 0;
}
