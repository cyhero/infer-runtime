#include "infer/kv_cache.hpp"
#include "infer/lockfree_queue.hpp"
#include "infer/memory_pool.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <future>
#include <tuple>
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


void bench_quant_accuracy_harness() {
    std::cout << "\n=== Phase 4: Quantization Accuracy Harness (Q8_0 vs Q4_0) ===\n";

    auto gen_weights = [](std::size_t n, const std::string& dist_name, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> norm(0.0f, 0.02f);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        std::vector<float> w(n);
        if (dist_name == "gaussian") {
            for (float& x : w) x = norm(rng);
        } else if (dist_name == "heavy_tailed") {
            // Student-t (df=3) scaled to sigma=0.02
            std::gamma_distribution<float> gam(1.5f, 2.0f);
            for (float& x : w) {
                const float chi2 = std::max(gam(rng), 1e-4f);
                x = norm(rng) / std::sqrt(chi2 / 3.0f);
            }
        } else {
            // Gaussian + 0.5% 15x emergent outliers
            for (float& x : w) {
                float v = norm(rng);
                if (uni(rng) < 0.005f) {
                    v *= 15.0f;
                }
                x = v;
            }
        }
        return w;
    };

    constexpr std::size_t kWSize = 512 * 512;
    for (const char* dist_name_c : {"gaussian", "heavy_tailed", "outliers"}) {
        const std::string dist_name(dist_name_c);
        auto w = gen_weights(kWSize, dist_name, 42);
        std::vector<infer::BlockQ8_0> q8(kWSize / infer::kQ8GroupSize);
        std::vector<infer::BlockQ4_0> q4(kWSize / infer::kQ4GroupSize);
        std::vector<float> d8(kWSize), d4(kWSize);

        infer::quantize_q8_0(w.data(), q8.data(), kWSize);
        infer::dequantize_q8_0(q8.data(), d8.data(), kWSize);
        const auto m8 = infer::compute_quant_error(w.data(), d8.data(), kWSize);

        infer::quantize_q4_0(w.data(), q4.data(), kWSize);
        infer::dequantize_q4_0(q4.data(), d4.data(), kWSize);
        const auto m4 = infer::compute_quant_error(w.data(), d4.data(), kWSize);

        std::cout << "[QUANT-WEIGHT] dist=" << std::setw(12) << dist_name
                  << " | Q8_0: cos=" << std::fixed << std::setprecision(6) << m8.cosine_similarity
                  << " sqnr=" << std::setprecision(2) << m8.sqnr_db << " dB"
                  << " max_err=" << std::scientific << std::setprecision(2) << m8.max_abs_error
                  << " mean_err=" << m8.mean_abs_error
                  << " | Q4_0: cos=" << std::fixed << std::setprecision(6) << m4.cosine_similarity
                  << " sqnr=" << std::setprecision(2) << m4.sqnr_db << " dB"
                  << " max_err=" << std::scientific << std::setprecision(2) << m4.max_abs_error
                  << " mean_err=" << m4.mean_abs_error << "\n";
    }

    // Layerwise projection & cumulative activation drift across a 4-layer Transformer block.
    struct LayerSpec {
        const char* name;
        std::size_t in_dim;
        std::size_t out_dim;
    };
    const std::vector<LayerSpec> layers = {
        {"attn_qkv", 256, 768},
        {"attn_out", 768, 256},
        {"ffn_up",   256, 512},
        {"ffn_down", 512, 256},
    };
    constexpr std::size_t kBatch = 16;

    for (const char* dist_name_c : {"gaussian", "heavy_tailed", "outliers"}) {
        const std::string dist_name(dist_name_c);
        std::mt19937 rng(777);
        std::normal_distribution<float> act_dist(0.0f, 1.0f);
        std::vector<float> x_f32(kBatch * layers[0].in_dim);
        for (float& v : x_f32) v = act_dist(rng);
        std::vector<float> x_q8 = x_f32;
        std::vector<float> x_q4 = x_f32;

        std::uint32_t seed = 100;
        for (const auto& l : layers) {
            auto w = gen_weights(l.out_dim * l.in_dim, dist_name, seed++);
            std::vector<infer::BlockQ8_0> w_q8((l.out_dim * l.in_dim) / infer::kQ8GroupSize);
            std::vector<infer::BlockQ4_0> w_q4((l.out_dim * l.in_dim) / infer::kQ4GroupSize);
            infer::quantize_q8_0(w.data(), w_q8.data(), w.size());
            infer::quantize_q4_0(w.data(), w_q4.data(), w.size());

            std::vector<float> y_f32(kBatch * l.out_dim);
            std::vector<float> y_q8(kBatch * l.out_dim);
            std::vector<float> y_q4(kBatch * l.out_dim);
            infer::gemm_f32(x_f32.data(), w.data(), y_f32.data(), kBatch, l.out_dim, l.in_dim);
            infer::gemm_q8_0(x_q8.data(), w_q8.data(), y_q8.data(), kBatch, l.out_dim, l.in_dim);
            infer::gemm_q4_0(x_q4.data(), w_q4.data(), y_q4.data(), kBatch, l.out_dim, l.in_dim);

            const auto e8 = infer::compute_quant_error(y_f32.data(), y_q8.data(), y_f32.size());
            const auto e4 = infer::compute_quant_error(y_f32.data(), y_q4.data(), y_f32.size());
            std::cout << "[QUANT-LAYER] dist=" << std::setw(12) << dist_name
                      << " layer=" << std::setw(8) << l.name
                      << " (" << l.in_dim << "->" << l.out_dim << ")"
                      << " | Q8_0 cos=" << std::fixed << std::setprecision(6) << e8.cosine_similarity
                      << " sqnr=" << std::setprecision(2) << e8.sqnr_db << " dB"
                      << " | Q4_0 cos=" << std::setprecision(6) << e4.cosine_similarity
                      << " sqnr=" << std::setprecision(2) << e4.sqnr_db << " dB\n";

            x_f32 = std::move(y_f32);
            x_q8 = std::move(y_q8);
            x_q4 = std::move(y_q4);
        }
    }
}

void bench_prefix_cache_hash_vs_radix() {
    std::cout << "\n=== Phase 4: Prefix Cache A/B (Hash vs RadixTree, median of 5 runs) ===\n";

    auto run_workload = [](infer::PrefixCacheMode mode,
                           std::size_t num_blocks,
                           std::size_t sys_blocks,
                           std::size_t suf_blocks,
                           std::size_t num_sys,
                           std::size_t num_suf,
                           std::size_t iters) {
        constexpr std::size_t bs = 16;
        std::vector<std::vector<std::int32_t>> prompts;
        prompts.reserve(num_sys * num_suf);
        for (std::size_t s = 0; s < num_sys; ++s) {
            for (std::size_t u = 0; u < num_suf; ++u) {
                std::vector<std::int32_t> p((sys_blocks + suf_blocks) * bs);
                for (std::size_t i = 0; i < sys_blocks * bs; ++i) {
                    p[i] = static_cast<std::int32_t>(10000 + s * 1000 + i);
                }
                for (std::size_t i = 0; i < suf_blocks * bs; ++i) {
                    p[sys_blocks * bs + i] = static_cast<std::int32_t>(900000 + s * 10000 + u * 200 + i);
                }
                prompts.push_back(std::move(p));
            }
        }

        std::vector<double> kops_runs;
        double hit_rate = 0.0;
        std::uint64_t evictions = 0;
        std::uint64_t splits = 0;

        for (int rep = 0; rep < 5; ++rep) {
            infer::KVCacheConfig cfg;
            cfg.num_blocks = num_blocks;
            cfg.block_size_tokens = bs;
            cfg.num_layers = 1;
            cfg.num_kv_heads = 2;
            cfg.head_dim = 32;
            cfg.enable_prefix_caching = true;
            cfg.prefix_cache_mode = mode;
            infer::PagedKVCache kv(cfg);

            std::mt19937 rng(2026);
            const auto t0 = Clock::now();
            for (std::size_t i = 0; i < iters; ++i) {
                // Zipf-like skew toward the first system prompts + rotating suffixes.
                const std::size_t s = (rng() % 10 < 7) ? (rng() % std::max<std::size_t>(1, num_sys / 2))
                                                       : (rng() % num_sys);
                const std::size_t u = i % num_suf;
                const auto& p = prompts[s * num_suf + u];
                const std::uint64_t id = static_cast<std::uint64_t>(i + 1);
                if (kv.allocate_sequence(id, p)) {
                    kv.free_sequence(id);
                }
            }
            const double sec = elapsed_sec(t0, Clock::now());
            kops_runs.push_back(static_cast<double>(iters) / sec / 1e3);
            if (rep == 4) {
                const auto st = kv.stats();
                const double total_blk = static_cast<double>(st.prefix_hit_blocks + st.prefix_miss_blocks);
                hit_rate = (total_blk > 0.0) ? (100.0 * static_cast<double>(st.prefix_hit_blocks) / total_blk) : 0.0;
                evictions = st.lru_evictions;
                splits = st.radix_splits;
            }
        }
        std::sort(kops_runs.begin(), kops_runs.end());
        return std::tuple<double, double, std::uint64_t, std::uint64_t>{
            kops_runs[2], hit_rate, evictions, splits};
    };

    // Workload A: bounded KV cache (64 blocks), 4 system prompts (8 blks each) x 24 rotating suffixes (4 blks each)
    auto [h_kops_a, h_hit_a, h_ev_a, h_sp_a] =
        run_workload(infer::PrefixCacheMode::Hash, 64, 8, 4, 4, 24, 10000);
    auto [r_kops_a, r_hit_a, r_ev_a, r_sp_a] =
        run_workload(infer::PrefixCacheMode::Radix, 64, 8, 4, 4, 24, 10000);
    std::cout << "[BENCH-PREFIX-A] Pressure (64 blks, 128-tok sys + 64-tok suf, 10k reqs):\n"
              << "  Hash : " << std::fixed << std::setprecision(2) << h_kops_a
              << " Kseq/s, hit_rate=" << h_hit_a << "%, evictions=" << h_ev_a << "\n"
              << "  Radix: " << r_kops_a
              << " Kseq/s, hit_rate=" << r_hit_a << "%, evictions=" << r_ev_a
              << ", splits=" << r_sp_a << " (speedup=" << (r_kops_a / h_kops_a) << "x)\n";

    // Workload B: long shared prefix (512 tokens = 32 blocks: 24 sys + 8 suf), 256 blocks
    auto [h_kops_b, h_hit_b, h_ev_b, h_sp_b] =
        run_workload(infer::PrefixCacheMode::Hash, 256, 24, 8, 2, 16, 10000);
    auto [r_kops_b, r_hit_b, r_ev_b, r_sp_b] =
        run_workload(infer::PrefixCacheMode::Radix, 256, 24, 8, 2, 16, 10000);
    std::cout << "[BENCH-PREFIX-B] Long-prefix (256 blks, 384-tok sys + 128-tok suf, 10k reqs):\n"
              << "  Hash : " << std::fixed << std::setprecision(2) << h_kops_b
              << " Kseq/s, hit_rate=" << h_hit_b << "%, evictions=" << h_ev_b << "\n"
              << "  Radix: " << r_kops_b
              << " Kseq/s, hit_rate=" << r_hit_b << "%, evictions=" << r_ev_b
              << ", splits=" << r_sp_b << " (speedup=" << (r_kops_b / h_kops_b) << "x)\n";
}

void bench_preemption_cost() {
    std::cout << "\n=== Phase 4: Preemption Cost Benchmark (median of 5 runs) ===\n";
    constexpr std::size_t kNumReqs = 16;
    constexpr std::size_t kPromptTokens = 32;
    constexpr std::size_t kMaxNew = 32;

    auto run_sched = [&](std::size_t num_blocks, infer::PreemptionPolicy policy) {
        std::vector<double> ms_runs;
        std::uint64_t preempts = 0;
        std::uint64_t swaps = 0;
        for (int rep = 0; rep < 5; ++rep) {
            infer::SchedulerConfig cfg;
            cfg.max_batch_size = kNumReqs;
            cfg.max_tokens_per_step = 512;
            cfg.hidden_dim = 128;
            cfg.vocab_size = 256;
            cfg.preemption_policy = policy;
            cfg.swap_space_blocks = 512;
            cfg.kv_config.num_blocks = num_blocks;
            cfg.kv_config.block_size_tokens = 8;
            cfg.kv_config.num_layers = 1;
            cfg.kv_config.num_kv_heads = 1;
            cfg.kv_config.head_dim = 128;
            cfg.kv_config.enable_prefix_caching = false;

            infer::ContinuousScheduler sched(cfg);
            std::vector<std::future<bool>> futs;
            futs.reserve(kNumReqs);
            for (std::size_t r = 0; r < kNumReqs; ++r) {
                auto req = std::make_shared<infer::InferenceRequest>();
                req->prompt_tokens.resize(kPromptTokens);
                for (std::size_t t = 0; t < kPromptTokens; ++t) {
                    req->prompt_tokens[t] = static_cast<std::int32_t>((r * 31 + t * 7) % cfg.vocab_size);
                }
                req->max_new_tokens = kMaxNew;
                auto prom = std::make_shared<std::promise<bool>>();
                futs.push_back(prom->get_future());
                req->on_token = [prom](std::int32_t, const std::string&, bool is_final, const std::string& err) {
                    if (is_final || !err.empty()) {
                        prom->set_value(err.empty());
                    }
                };
                sched.submit(req);
            }
            const auto t0 = Clock::now();
            sched.start();
            for (auto& f : futs) (void)f.get();
            const double ms = elapsed_sec(t0, Clock::now()) * 1e3;
            sched.stop();
            ms_runs.push_back(ms);
            if (rep == 4) {
                preempts = sched.metrics().preemptions_total.load();
                swaps = sched.metrics().preemptions_swap_total.load();
            }
        }
        std::sort(ms_runs.begin(), ms_runs.end());
        return std::tuple<double, std::uint64_t, std::uint64_t>{ms_runs[2], preempts, swaps};
    };

    // Each request starts with 4 blocks (32 tok / 8) and grows to 8 blocks (64 tok / 8).
    // 16 requests need 128 blocks peak; 64 blocks forces heavy mid-decode preemption.
    const double total_gen_tokens = static_cast<double>(kNumReqs * kMaxNew);
    auto [base_ms, base_pre, base_sw] = run_sched(256, infer::PreemptionPolicy::Recompute);
    auto [rec_ms, rec_pre, rec_sw] = run_sched(64, infer::PreemptionPolicy::Recompute);
    auto [swp_ms, swp_pre, swp_sw] = run_sched(64, infer::PreemptionPolicy::SwapOut);

    std::cout << "[BENCH-PREEMPT] No-preempt (256 blks, 16x32 tok): " << std::fixed << std::setprecision(2)
              << base_ms << " ms (" << (total_gen_tokens / (base_ms / 1e3)) << " tok/s, preempts=" << base_pre << ")\n"
              << "[BENCH-PREEMPT] Recompute  ( 64 blks, 16x32 tok): " << rec_ms << " ms ("
              << (total_gen_tokens / (rec_ms / 1e3)) << " tok/s, preempts=" << rec_pre
              << ", overhead=" << (rec_ms / base_ms) << "x)\n"
              << "[BENCH-PREEMPT] SwapOut    ( 64 blks, 16x32 tok): " << swp_ms << " ms ("
              << (total_gen_tokens / (swp_ms / 1e3)) << " tok/s, preempts=" << swp_pre
              << ", swaps=" << swp_sw << ", overhead=" << (swp_ms / base_ms) << "x)\n";
}

}  // namespace

int main() {
    std::cout << "=== infer-runtime C++20 Micro-Benchmarks (ISA=" << infer::active_simd_isa() << ") ===\n";
    bench_memory_pool();
    bench_kv_cache_prefix();
    bench_lockfree_queues();
    bench_gemm_and_attention();
    bench_false_sharing();
    bench_quant_accuracy_harness();
    bench_prefix_cache_hash_vs_radix();
    bench_preemption_cost();
    return 0;
}
