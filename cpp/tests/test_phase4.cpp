#include "infer/kv_cache.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_p4_failures = 0;

#define P4_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";      \
            ++g_p4_failures;                                                                \
        }                                                                                   \
    } while (0)

void test_radix_shared_prefix_and_splits() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 32;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.enable_prefix_caching = true;
    cfg.prefix_cache_mode = infer::PrefixCacheMode::Radix;
    infer::PagedKVCache kv(cfg);

    // Prompt A: 4 full blocks [1..16] -> 1 compressed radix node.
    std::vector<std::int32_t> pA(16);
    for (int i = 0; i < 16; ++i) pA[i] = i + 1;
    P4_CHECK(kv.allocate_sequence(1, pA));
    auto st = kv.stats();
    P4_CHECK(st.radix_nodes == 1);
    P4_CHECK(st.radix_splits == 0);
    P4_CHECK(st.prefix_miss_blocks == 4);
    std::vector<std::uint32_t> bA;
    std::size_t nA = 0;
    P4_CHECK(kv.get_block_table(1, bA, nA));
    P4_CHECK(bA.size() == 4 && nA == 16);

    // Write distinguishable KV to block 0 and block 1.
    float k0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float v0[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    P4_CHECK(kv.write_kv(1, 0, 0, 0, k0, v0));
    P4_CHECK(kv.free_sequence(1));

    // Prompt B: shares first 2 blocks [1..8], diverges at block 2 [99..102].
    // Must split the 4-block node into parent [1..8], old tail [9..16], new child [99..102].
    std::vector<std::int32_t> pB = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102};
    P4_CHECK(kv.allocate_sequence(2, pB));
    st = kv.stats();
    P4_CHECK(st.prefix_hit_blocks == 2);
    P4_CHECK(st.radix_splits == 1);
    P4_CHECK(st.radix_nodes == 3);

    std::vector<std::uint32_t> bB;
    std::size_t nB = 0;
    P4_CHECK(kv.get_block_table(2, bB, nB));
    P4_CHECK(bB.size() == 3);
    P4_CHECK(bB[0] == bA[0] && bB[1] == bA[1] && bB[2] != bA[2]);
    P4_CHECK(std::fabs(kv.k_block_ptr(bB[0], 0, 0)[0] - 1.0f) < 1e-6f);

    // Prompt C: matches [1..12] (splits tail [9..16] into [9..12] and [13..16]).
    std::vector<std::int32_t> pC(12);
    for (int i = 0; i < 12; ++i) pC[i] = i + 1;
    P4_CHECK(kv.allocate_sequence(3, pC));
    st = kv.stats();
    P4_CHECK(st.prefix_hit_blocks == 5);  // 2 from B + 3 from C
    P4_CHECK(st.radix_splits == 2);

    P4_CHECK(kv.free_sequence(2));
    P4_CHECK(kv.free_sequence(3));
    st = kv.stats();
    P4_CHECK(st.active_sequences == 0);
    P4_CHECK(st.active_blocks == 0);
    P4_CHECK(kv.available_blocks() == cfg.num_blocks);

    std::cout << "[PASS] test_radix_shared_prefix_and_splits (nodes=" << st.radix_nodes
              << ", splits=" << st.radix_splits << ", hits=" << st.prefix_hit_blocks << ")\n";
}

void test_radix_leaf_lru_eviction() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 8;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.enable_prefix_caching = true;
    cfg.prefix_cache_mode = infer::PrefixCacheMode::Radix;
    infer::PagedKVCache kv(cfg);

    // Shared 2-block prefix P = [1..8], plus three 2-block leaves L1, L2, L3 -> 2 + 2 + 2 + 2 = 8 blocks.
    std::vector<std::int32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<std::int32_t> p2 = {1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23, 24, 25, 26, 27};
    std::vector<std::int32_t> p3 = {1, 2, 3, 4, 5, 6, 7, 8, 30, 31, 32, 33, 34, 35, 36, 37};

    P4_CHECK(kv.allocate_sequence(1, p1));
    P4_CHECK(kv.free_sequence(1));
    P4_CHECK(kv.allocate_sequence(2, p2));
    P4_CHECK(kv.free_sequence(2));
    P4_CHECK(kv.allocate_sequence(3, p3));
    P4_CHECK(kv.free_sequence(3));

    auto st = kv.stats();
    P4_CHECK(st.free_blocks == 0);
    P4_CHECK(st.cached_evictable_blocks == 8);

    // Allocate a brand new 2-block sequence -> must evict oldest leaf (L1), keeping shared prefix P!
    std::vector<std::int32_t> pNew = {90, 91, 92, 93, 94, 95, 96, 97};
    P4_CHECK(kv.allocate_sequence(4, pNew));
    P4_CHECK(kv.free_sequence(4));
    st = kv.stats();
    P4_CHECK(st.lru_evictions == 2);
    P4_CHECK(st.radix_evicted_leaves >= 1);

    // Query shared prefix P alone: must STILL hit both blocks!
    const std::uint64_t hits_before = st.prefix_hit_blocks;
    std::vector<std::int32_t> pShared = {1, 2, 3, 4, 5, 6, 7, 8};
    P4_CHECK(kv.allocate_sequence(5, pShared));
    P4_CHECK(kv.stats().prefix_hit_blocks == hits_before + 2);

    // While seq 5 holds P, allocate 6 more blocks (evicts L2, L3, pNew) -> must succeed without touching P.
    std::vector<std::int32_t> pFill(24);
    for (int i = 0; i < 24; ++i) pFill[i] = 500 + i;
    P4_CHECK(kv.allocate_sequence(6, pFill));
    // Now all 8 blocks are actively referenced (2 by seq 5, 6 by seq 6) -> next alloc must fail cleanly.
    P4_CHECK(!kv.allocate_sequence(7, {999, 998, 997, 996}));

    P4_CHECK(kv.free_sequence(5));
    P4_CHECK(kv.free_sequence(6));
    P4_CHECK(kv.available_blocks() == cfg.num_blocks);

    std::cout << "[PASS] test_radix_leaf_lru_eviction (evictions=" << kv.stats().lru_evictions
              << ", evicted_leaves=" << kv.stats().radix_evicted_leaves << ")\n";
}

void test_preemption_recompute_and_swap_identical_output() {
    const std::vector<std::string> prompts = {
        "infer cache paged block token",
        "simd avx2 quant scale kernel",
        "epoll uring async stream engine",
        "arena lock free queue metric",
    };
    constexpr std::size_t kMaxNewTokens = 10;

    // 1. Uninterrupted reference run (abundant KV blocks, one by one).
    std::vector<std::vector<std::int32_t>> ref_outputs;
    {
        infer::SchedulerConfig cfg;
        cfg.max_batch_size = 4;
        cfg.max_tokens_per_step = 64;
        cfg.hidden_dim = 64;
        cfg.vocab_size = 128;
        cfg.kv_config.num_blocks = 64;
        cfg.kv_config.block_size_tokens = 4;
        cfg.kv_config.num_layers = 1;
        cfg.kv_config.num_kv_heads = 1;
        cfg.kv_config.head_dim = 64;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        for (const auto& p : prompts) {
            auto r = sched.infer_sync(p, kMaxNewTokens);
            P4_CHECK(r.ok);
            P4_CHECK(r.output_tokens.size() == kMaxNewTokens);
            ref_outputs.push_back(r.output_tokens);
        }
        sched.stop();
        P4_CHECK(sched.metrics().preemptions_total.load() == 0);
    }

    auto run_under_pressure = [&](infer::PreemptionPolicy policy, const char* label) {
        infer::SchedulerConfig cfg;
        cfg.max_batch_size = 4;
        cfg.max_tokens_per_step = 64;
        cfg.hidden_dim = 64;
        cfg.vocab_size = 128;
        cfg.preemption_policy = policy;
        cfg.swap_space_blocks = 64;
        // 4 prompts each start needing 2 blocks (5 prompt tokens / 4 = 2 blocks),
        // and grow to 4 blocks (14 tokens / 4 = 4 blocks). With 8 total blocks,
        // all 4 enter the batch simultaneously (4*2 = 8 blocks) and MUST preempt
        // as soon as any sequence crosses into its 3rd block!
        cfg.kv_config.num_blocks = 8;
        cfg.kv_config.block_size_tokens = 4;
        cfg.kv_config.num_layers = 1;
        cfg.kv_config.num_kv_heads = 1;
        cfg.kv_config.head_dim = 64;
        cfg.kv_config.enable_prefix_caching = true;
        cfg.kv_config.prefix_cache_mode = infer::PrefixCacheMode::Radix;

        infer::ContinuousScheduler sched(cfg);
        // Submit all 4 BEFORE starting worker so all 4 enter waiting together!
        std::vector<std::future<infer::InferenceResult>> futs;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            auto req = std::make_shared<infer::InferenceRequest>();
            req->prompt = prompts[i];
            req->prompt_tokens = sched.tokenize(prompts[i]);
            req->max_new_tokens = kMaxNewTokens;
            auto prom = std::make_shared<std::promise<infer::InferenceResult>>();
            auto accum = std::make_shared<infer::InferenceResult>();
            futs.push_back(prom->get_future());
            req->on_token = [accum, prom](std::int32_t tok,
                                          const std::string& text,
                                          bool is_final,
                                          const std::string& err) {
                if (!err.empty()) {
                    accum->ok = false;
                    accum->error = err;
                    prom->set_value(*accum);
                    return;
                }
                accum->output_tokens.push_back(tok);
                if (!accum->text.empty()) accum->text.push_back(' ');
                accum->text += text;
                if (is_final) {
                    accum->ok = true;
                    prom->set_value(*accum);
                }
            };
            P4_CHECK(sched.submit(req));
        }

        sched.start();
        for (std::size_t i = 0; i < futs.size(); ++i) {
            auto r = futs[i].get();
            P4_CHECK(r.ok);
            P4_CHECK(r.output_tokens.size() == kMaxNewTokens);
            P4_CHECK(r.output_tokens == ref_outputs[i]);
        }
        sched.stop();

        const auto pre_total = sched.metrics().preemptions_total.load();
        const auto pre_recomp = sched.metrics().preemptions_recompute_total.load();
        const auto pre_swap = sched.metrics().preemptions_swap_total.load();
        const auto swap_in = sched.metrics().swap_in_total.load();
        P4_CHECK(pre_total >= 1);
        if (policy == infer::PreemptionPolicy::Recompute) {
            P4_CHECK(pre_recomp >= 1);
            P4_CHECK(pre_swap == 0);
        } else {
            P4_CHECK(pre_swap >= 1);
            P4_CHECK(swap_in >= 1);
        }
        P4_CHECK(sched.kv_cache().available_blocks() == cfg.kv_config.num_blocks);
        std::cout << "[PASS] test_preemption_" << label << " (preemptions=" << pre_total
                  << ", recompute=" << pre_recomp << ", swap=" << pre_swap
                  << ", swap_in=" << swap_in << ", exact_match=yes)\n";
    };

    run_under_pressure(infer::PreemptionPolicy::Recompute, "recompute");
    run_under_pressure(infer::PreemptionPolicy::SwapOut, "swap_out");
}

void test_radix_concurrency_torture() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 24;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.enable_prefix_caching = true;
    cfg.prefix_cache_mode = infer::PrefixCacheMode::Radix;
    infer::PagedKVCache kv(cfg);

    constexpr int kThreads = 8;
    constexpr int kIters = 2500;
    std::atomic<std::uint64_t> next_id{1};
    std::atomic<std::uint64_t> ok_allocs{0};
    std::atomic<std::uint64_t> ok_swaps{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(static_cast<std::uint32_t>(1000 + t * 97));
            float kvec[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            float vvec[8] = {8, 7, 6, 5, 4, 3, 2, 1};
            for (int i = 0; i < kIters; ++i) {
                const std::uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
                // Mix shared prefixes of varying lengths (4, 8, 12, 16) to trigger splits & evictions.
                const std::size_t plen = static_cast<std::size_t>(4 + (rng() % 13));
                std::vector<std::int32_t> prompt(plen);
                const std::int32_t prefix_group = static_cast<std::int32_t>(rng() % 4);
                for (std::size_t j = 0; j < plen; ++j) {
                    if (j < 4) {
                        prompt[j] = prefix_group * 10 + static_cast<std::int32_t>(j);
                    } else if (j < 8) {
                        prompt[j] = static_cast<std::int32_t>(rng() % 3) * 100 + static_cast<std::int32_t>(j);
                    } else {
                        prompt[j] = static_cast<std::int32_t>(rng() % 50);
                    }
                }
                if (!kv.allocate_sequence(id, prompt)) {
                    continue;
                }
                ok_allocs.fetch_add(1, std::memory_order_relaxed);
                kv.write_kv(id, 0, 0, 0, kvec, vvec);

                if ((rng() & 3U) == 0) {
                    const std::uint64_t fid = next_id.fetch_add(1, std::memory_order_relaxed);
                    if (kv.fork_sequence(id, fid)) {
                        kv.append_token(fid, static_cast<std::int32_t>(rng() % 64));
                        kv.free_sequence(fid);
                    }
                }
                if ((rng() & 7U) == 0) {
                    infer::SwappedSequence sw;
                    if (kv.swap_out_sequence(id, sw)) {
                        if (kv.swap_in_sequence(id, sw)) {
                            ok_swaps.fetch_add(1, std::memory_order_relaxed);
                            kv.append_token(id, 42);
                            kv.free_sequence(id);
                        }
                        continue;
                    }
                }
                kv.append_token(id, static_cast<std::int32_t>(rng() % 64));
                kv.free_sequence(id);
            }
        });
    }
    for (auto& th : threads) th.join();

    const auto st = kv.stats();
    P4_CHECK(st.active_sequences == 0);
    P4_CHECK(st.active_blocks == 0);
    P4_CHECK(kv.available_blocks() == cfg.num_blocks);
    P4_CHECK(ok_allocs.load() > 1000);
    std::cout << "[PASS] test_radix_concurrency_torture (allocs=" << ok_allocs.load()
              << ", swaps=" << ok_swaps.load() << ", splits=" << st.radix_splits
              << ", hits=" << st.prefix_hit_blocks << ", evictions=" << st.lru_evictions << ")\n";
}

void test_q4_0_quantization_and_gemm() {
    constexpr std::size_t kM = 8;
    constexpr std::size_t kN = 32;
    constexpr std::size_t kK = 128;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> A(kM * kK), B(kN * kK);
    for (float& x : A) x = dist(rng);
    for (float& x : B) x = dist(rng);

    std::vector<infer::BlockQ4_0> B_q4((kN * kK) / infer::kQ4GroupSize);
    std::vector<float> B_deq(kN * kK);
    infer::quantize_q4_0(B.data(), B_q4.data(), B.size());
    infer::dequantize_q4_0(B_q4.data(), B_deq.data(), B.size());
    const auto err_w = infer::compute_quant_error(B.data(), B_deq.data(), B.size());
    P4_CHECK(err_w.cosine_similarity > 0.99);
    P4_CHECK(err_w.sqnr_db > 17.0);
    P4_CHECK(err_w.mean_abs_error > 0.0 && err_w.mean_abs_error <= err_w.max_abs_error);

    std::vector<float> C_ref(kM * kN), C_q4(kM * kN);
    infer::gemm_f32(A.data(), B.data(), C_ref.data(), kM, kN, kK);
    infer::gemm_q4_0(A.data(), B_q4.data(), C_q4.data(), kM, kN, kK);
    const auto err_gemm = infer::compute_quant_error(C_ref.data(), C_q4.data(), C_ref.size());
    P4_CHECK(err_gemm.cosine_similarity > 0.99);
    P4_CHECK(err_gemm.sqnr_db > 17.0);

    // Non-finite input sanitization for Q4_0.
    std::vector<float> bad(32, 0.5f);
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    bad[1] = std::numeric_limits<float>::infinity();
    bad[2] = -std::numeric_limits<float>::infinity();
    infer::BlockQ4_0 bq4{};
    std::vector<float> out(32);
    infer::quantize_q4_0(bad.data(), &bq4, 32);
    infer::dequantize_q4_0(&bq4, out.data(), 32);
    P4_CHECK(std::isfinite(bq4.scale));
    for (float v : out) P4_CHECK(std::isfinite(v));

    std::cout << "[PASS] test_q4_0_quantization_and_gemm (w_cos=" << err_w.cosine_similarity
              << ", w_sqnr_db=" << err_w.sqnr_db << ", gemm_cos=" << err_gemm.cosine_similarity << ")\n";
}

}  // namespace

int run_phase4_tests();

int run_phase4_tests() {
    g_p4_failures = 0;
    test_radix_shared_prefix_and_splits();
    test_radix_leaf_lru_eviction();
    test_preemption_recompute_and_swap_identical_output();
    test_radix_concurrency_torture();
    test_q4_0_quantization_and_gemm();
    return g_p4_failures;
}
