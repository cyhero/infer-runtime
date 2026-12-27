#include "infer/llama_model.hpp"
#include "infer/scheduler.hpp"
#include "infer/server.hpp"
#include "infer/tokenizer.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_p6_failures = 0;

#define P6_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";         \
            ++g_p6_failures;                                                                   \
        }                                                                                      \
    } while (0)

#if defined(__linux__)
std::string p6_http_exchange(std::uint16_t port, const std::string& raw_req) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {};
    }
    std::size_t sent = 0;
    while (sent < raw_req.size()) {
        const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return resp;
}
#endif

// 1. Prefix-skipping equivalence on synthetic mode (always runs, including under ASan/TSan):
//    - Partial hit, 100% full-prompt hit (last-token recompute without mutating shared KV),
//    - Concurrency across 4 threads,
//    - Eviction and Recompute/SwapOut preemption under tight KV block pressure.
void test_prefix_skipping_synthetic_equivalence() {
    const std::string shared_16 =
        "t00 t01 t02 t03 t04 t05 t06 t07 t08 t09 t10 t11 t12 t13 t14 t15";
    const std::string full_32 =
        shared_16 + " a00 a01 a02 a03 a04 a05 a06 a07 a08 a09 a10 a11 a12 a13 a14 a15";
    const std::vector<std::string> prompts = {
        full_32,
        shared_16 + " b00 b01 b02 b03",
        shared_16 + " c00 c01 c02 c03 c04 c05",
        full_32,  // exact 100% full-prompt repeat (32 tokens == 2 full blocks)
        shared_16 + " d00 d01 d02",
    };

    // Uncached reference outputs
    std::vector<std::vector<std::int32_t>> ref_outputs(prompts.size());
    {
        infer::SchedulerConfig cfg;
        cfg.kv_config.num_blocks = 64;
        cfg.kv_config.block_size_tokens = 16;
        cfg.kv_config.enable_prefix_caching = false;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            auto r = sched.infer_sync(prompts[i], 8);
            P6_CHECK(r.ok);
            P6_CHECK(r.cached_prompt_tokens == 0);
            ref_outputs[i] = r.output_tokens;
        }
        sched.stop();
    }

    // Cached sequential: verify partial hit AND 100% full-prompt hit (cached_prompt_tokens == 31)
    {
        infer::SchedulerConfig cfg;
        cfg.kv_config.num_blocks = 64;
        cfg.kv_config.block_size_tokens = 16;
        cfg.kv_config.enable_prefix_caching = true;
        cfg.kv_config.prefix_cache_mode = infer::PrefixCacheMode::Radix;
        infer::ContinuousScheduler sched(cfg);
        sched.start();

        auto r0 = sched.infer_sync(prompts[0], 8);
        P6_CHECK(r0.ok);
        P6_CHECK(r0.output_tokens == ref_outputs[0]);
        P6_CHECK(r0.cached_prompt_tokens == 0);

        auto r1 = sched.infer_sync(prompts[1], 8);
        P6_CHECK(r1.ok);
        P6_CHECK(r1.output_tokens == ref_outputs[1]);
        P6_CHECK(r1.cached_prompt_tokens == 16);

        auto r2 = sched.infer_sync(prompts[2], 8);
        P6_CHECK(r2.ok);
        P6_CHECK(r2.output_tokens == ref_outputs[2]);
        P6_CHECK(r2.cached_prompt_tokens == 16);

        // Full 32-token prompt is 100% cached -> must skip 31 tokens and recompute only token 31
        auto r3 = sched.infer_sync(prompts[3], 8);
        P6_CHECK(r3.ok);
        P6_CHECK(r3.output_tokens == ref_outputs[3]);
        P6_CHECK(r3.cached_prompt_tokens == 31);

        P6_CHECK(sched.metrics().prefix_skipped_tokens_total.load() >= 16 + 16 + 31);
        sched.stop();
    }

    // Concurrent + Eviction + Preemption (Recompute & SwapOut) under tight KV blocks
    for (auto policy : {infer::PreemptionPolicy::Recompute, infer::PreemptionPolicy::SwapOut}) {
        infer::SchedulerConfig cfg;
        cfg.max_batch_size = 4;
        cfg.max_tokens_per_step = 64;
        cfg.preemption_policy = policy;
        cfg.swap_space_blocks = 32;
        cfg.kv_config.num_blocks = 10;  // tight: forces eviction + preemption
        cfg.kv_config.block_size_tokens = 16;
        cfg.kv_config.enable_prefix_caching = true;
        cfg.kv_config.prefix_cache_mode = infer::PrefixCacheMode::Radix;

        infer::ContinuousScheduler sched(cfg);
        sched.start();

        std::atomic<int> mismatches{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (int iter = 0; iter < 5; ++iter) {
                    const std::size_t idx = static_cast<std::size_t>((t + iter) % prompts.size());
                    auto r = sched.infer_sync(prompts[idx], 8);
                    if (!r.ok || r.output_tokens != ref_outputs[idx]) {
                        mismatches.fetch_add(1);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        P6_CHECK(mismatches.load() == 0);
        sched.stop();
    }

    std::cout << "[PASS] test_prefix_skipping_synthetic_equivalence (partial+full+concurrent+eviction+preemption)\n";
}

// 2. Real SmolLM2-135M end-to-end test (skips cleanly if model weights are not downloaded).
void test_real_model_smollm2_end_to_end() {
    const std::string model_dir = "models/SmolLM2-135M";
    if (!std::filesystem::exists(model_dir + "/model.safetensors") ||
        !std::filesystem::exists(model_dir + "/tokenizer.json") ||
        !std::filesystem::exists(model_dir + "/config.json")) {
        std::cout << "[SKIP] test_real_model_smollm2_end_to_end (weights absent; run scripts/download_model.sh)\n";
        return;
    }

    const std::string p_coherent = "In computer science, a hash table is a data structure that";
    const std::string shared_prefix =
        "Linux systems programming requires careful attention to memory alignment, cache lines, "
        "non-blocking I/O, and deterministic concurrency control across threads. Topic: ";
    const std::string p_s1 = shared_prefix + "mutexes and atomics";
    const std::string p_s2 = shared_prefix + "epoll and io_uring";

    // Uncached baseline on real model (Q8_0 for fast sanitizer execution)
    std::vector<std::int32_t> ref_s1, ref_s2, ref_full;
    std::string full_prompt;
    std::size_t full_prompt_len = 0;
    {
        infer::SchedulerConfig cfg;
        cfg.model_dir = model_dir;
        cfg.quant_mode = infer::ModelQuantMode::Q8_0;
        cfg.model_threads = 4;
        cfg.kv_config.num_blocks = 64;
        cfg.kv_config.block_size_tokens = 16;
        cfg.kv_config.enable_prefix_caching = false;
        infer::ContinuousScheduler sched(cfg);
        P6_CHECK(sched.has_real_model());
        sched.start();

        auto rc = sched.infer_sync(p_coherent, 8);
        P6_CHECK(rc.ok);
        P6_CHECK(rc.text.find("stores") != std::string::npos);

        // Construct an exact 32-token (2 full blocks) prompt to test 100% full-prompt cache hit
        auto toks = sched.tokenize(shared_prefix);
        P6_CHECK(toks.size() >= 16);
        toks.resize(32, toks.back());
        full_prompt = sched.tokenizer()->decode(toks);
        full_prompt_len = sched.tokenize(full_prompt).size();
        auto r1 = sched.infer_sync(p_s1, 6);
        auto r2 = sched.infer_sync(p_s2, 6);
        auto rf = sched.infer_sync(full_prompt, 6);
        P6_CHECK(r1.ok && r2.ok && rf.ok);
        ref_s1 = r1.output_tokens;
        ref_s2 = r2.output_tokens;
        ref_full = rf.output_tokens;
        sched.stop();
    }

    // Cached run: verify partial prefix skip, 100% full-prompt hit, concurrent reuse, and HTTP server
    {
        infer::ServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0;
        scfg.scheduler.model_dir = model_dir;
        scfg.scheduler.quant_mode = infer::ModelQuantMode::Q8_0;
        scfg.scheduler.model_threads = 4;
        scfg.scheduler.kv_config.num_blocks = 64;
        scfg.scheduler.kv_config.block_size_tokens = 16;
        scfg.scheduler.kv_config.enable_prefix_caching = true;
        scfg.scheduler.kv_config.prefix_cache_mode = infer::PrefixCacheMode::Radix;

        infer::InferenceServer server(scfg);
        P6_CHECK(server.start());
        std::thread srv_thread([&] { server.serve_forever(); });

        auto& sched = server.scheduler();
        auto r1 = sched.infer_sync(p_s1, 6);
        P6_CHECK(r1.ok && r1.output_tokens == ref_s1);

        auto r2 = sched.infer_sync(p_s2, 6);
        P6_CHECK(r2.ok && r2.output_tokens == ref_s2);
        P6_CHECK(r2.cached_prompt_tokens >= 16);

        // Full-prompt warm + 100% cached repeat
        auto rf1 = sched.infer_sync(full_prompt, 6);
        auto rf2 = sched.infer_sync(full_prompt, 6);
        P6_CHECK(rf1.ok && rf2.ok);
        P6_CHECK(rf1.output_tokens == ref_full);
        P6_CHECK(rf2.output_tokens == ref_full);
        if (full_prompt_len % 16 == 0) {
            P6_CHECK(rf2.cached_prompt_tokens == full_prompt_len - 1);
        } else {
            P6_CHECK(rf2.cached_prompt_tokens == (full_prompt_len / 16) * 16);
        }

        // Concurrent prefix reuse
        std::atomic<int> conc_err{0};
        std::thread t1([&] {
            auto r = sched.infer_sync(p_s1, 6);
            if (!r.ok || r.output_tokens != ref_s1) conc_err.fetch_add(1);
        });
        std::thread t2([&] {
            auto r = sched.infer_sync(p_s2, 6);
            if (!r.ok || r.output_tokens != ref_s2) conc_err.fetch_add(1);
        });
        t1.join();
        t2.join();
        P6_CHECK(conc_err.load() == 0);

#if defined(__linux__)
        const std::uint16_t port = server.bound_port();
        const std::string health = p6_http_exchange(
            port, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        P6_CHECK(health.find("\"model\":\"llama/q8_0\"") != std::string::npos);

        const std::string body =
            "{\"prompt\":\"" + p_s1 + "\",\"max_tokens\":4,\"stream\":false}";
        const std::string comp = p6_http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
        P6_CHECK(comp.find("200 OK") != std::string::npos);
        P6_CHECK(comp.find("\"cached_prompt_tokens\":") != std::string::npos);

        const std::string metrics = p6_http_exchange(
            port, "GET /v1/metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        P6_CHECK(metrics.find("infer_prefix_skipped_tokens_total ") != std::string::npos);
#endif

        server.stop();
        srv_thread.join();
    }

    std::cout << "[PASS] test_real_model_smollm2_end_to_end (coherent+prefix_skip+full_hit+concurrent+http)\n";
}

}  // namespace

int run_phase6_tests() {
    g_p6_failures = 0;
    test_prefix_skipping_synthetic_equivalence();
    test_real_model_smollm2_end_to_end();
    return g_p6_failures;
}
