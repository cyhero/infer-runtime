#include "infer/http_parser.hpp"
#include "infer/llama_model.hpp"
#include "infer/sampling.hpp"
#include "infer/scheduler.hpp"
#include "infer/server.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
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

int g_p7_failures = 0;

#define P7_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";         \
            ++g_p7_failures;                                                                   \
        }                                                                                      \
    } while (0)

#if defined(__linux__)
std::string p7_http_exchange(std::uint16_t port, const std::string& raw_req) {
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

void test_sampling_unit_and_validation() {
    std::string err;
    infer::SamplingParams p{};
    P7_CHECK(infer::validate_sampling_params(p, err));

    // Invalid parameters
    {
        auto bad = p; bad.temperature = -0.1f;
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.temperature = std::numeric_limits<float>::quiet_NaN();
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.top_k = -1;
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.top_p = 0.0f;
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.top_p = 1.01f;
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.repetition_penalty = 0.0f;
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.stop_sequences = {""};
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.stop_sequences.assign(17, "x");
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }
    {
        auto bad = p; bad.stop_sequences = {std::string(257, 'a')};
        P7_CHECK(!infer::validate_sampling_params(bad, err));
    }

    // Greedy & top_k=1 match argmax
    std::vector<float> logits = {0.1f, 2.5f, 1.8f, -0.5f, 2.4f};
    {
        auto l = logits;
        P7_CHECK(infer::sample_next_token(l.data(), l.size(), p, {}, 0) == 1);
    }
    {
        infer::SamplingParams tk1{};
        tk1.temperature = 1.0f;
        tk1.top_k = 1;
        tk1.has_seed = true;
        tk1.seed = 99;
        auto l = logits;
        P7_CHECK(infer::sample_next_token(l.data(), l.size(), tk1, {}, 0) == 1);
    }
    // Repetition penalty reduces score of seen token 1 so token 4 wins greedy
    {
        infer::SamplingParams rp{};
        rp.repetition_penalty = 1.5f;
        auto l = logits;
        P7_CHECK(infer::sample_next_token(l.data(), l.size(), rp, {1}, 0) == 4);
    }
    // Seeded determinism
    {
        infer::SamplingParams sp{};
        sp.temperature = 0.9f;
        sp.top_k = 4;
        sp.top_p = 0.95f;
        sp.has_seed = true;
        sp.seed = 12345;
        auto l1 = logits, l2 = logits;
        const auto t1 = infer::sample_next_token(l1.data(), l1.size(), sp, {}, 7);
        const auto t2 = infer::sample_next_token(l2.data(), l2.size(), sp, {}, 7);
        P7_CHECK(t1 == t2);
    }

    // Strict JSON parser validation
    {
        auto ok = infer::parse_completion_json(
            "{\"prompt\":\"hi\",\"temperature\":0.7,\"top_k\":40,\"top_p\":0.9,"
            "\"repetition_penalty\":1.1,\"seed\":42,\"stop\":[\".\",\"\\n\"]}");
        P7_CHECK(ok.valid && ok.temperature_valid && ok.top_k_valid && ok.top_p_valid &&
                 ok.repetition_penalty_valid && ok.seed_valid && ok.stop_valid &&
                 ok.stop_sequences.size() == 2);

        auto b1 = infer::parse_completion_json("{\"temperature\":-0.5}");
        P7_CHECK(b1.valid && b1.has_temperature && !b1.temperature_valid);
        auto b2 = infer::parse_completion_json("{\"top_p\":1.5}");
        P7_CHECK(b2.valid && b2.has_top_p && !b2.top_p_valid);
        auto b3 = infer::parse_completion_json("{\"top_k\":-3}");
        P7_CHECK(b3.valid && b3.has_top_k && !b3.top_k_valid);
        auto b4 = infer::parse_completion_json("{\"seed\":-1}");
        P7_CHECK(b4.valid && b4.has_seed && !b4.seed_valid);
        auto b5 = infer::parse_completion_json("{\"stop\":[\"\"]}");
        P7_CHECK(b5.valid && b5.has_stop && !b5.stop_valid);
    }

    std::cout << "[PASS] test_sampling_unit_and_validation\n";
}

void test_seeded_sampling_reproducible_across_preemption() {
    infer::SamplingParams sp{};
    sp.temperature = 0.85f;
    sp.top_k = 16;
    sp.top_p = 0.9f;
    sp.repetition_penalty = 1.15f;
    sp.has_seed = true;
    sp.seed = 424242ULL;

    const std::string pA = "alpha beta gamma delta epsilon zeta eta theta";
    const std::string pB = "one two three four five six seven eight";

    // Uninterrupted baseline
    std::vector<std::int32_t> refA, refB;
    {
        infer::SchedulerConfig cfg;
        cfg.kv_config.num_blocks = 64;
        cfg.kv_config.block_size_tokens = 4;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        auto rA = sched.infer_sync(pA, 16, sp);
        auto rB = sched.infer_sync(pB, 16, sp);
        P7_CHECK(rA.ok && rB.ok);
        refA = rA.output_tokens;
        refB = rB.output_tokens;
        sched.stop();
    }

    // Tight KV blocks forcing preemption under both Recompute and SwapOut
    for (auto policy : {infer::PreemptionPolicy::Recompute, infer::PreemptionPolicy::SwapOut}) {
        infer::SchedulerConfig cfg;
        cfg.max_batch_size = 4;
        cfg.max_tokens_per_step = 64;
        cfg.preemption_policy = policy;
        cfg.swap_space_blocks = 32;
        cfg.kv_config.num_blocks = 7;  // tight: two 8+16 tok sequences need 12 blocks -> forces preemption
        cfg.kv_config.block_size_tokens = 4;
        cfg.kv_config.enable_prefix_caching = false;
        infer::ContinuousScheduler sched(cfg);
        sched.start();

        infer::InferenceResult outA, outB;
        std::thread t1([&] { outA = sched.infer_sync(pA, 16, sp); });
        std::thread t2([&] { outB = sched.infer_sync(pB, 16, sp); });
        t1.join();
        t2.join();

        P7_CHECK(outA.ok && outB.ok);
        P7_CHECK(outA.output_tokens == refA);
        P7_CHECK(outB.output_tokens == refB);
        sched.stop();
    }

    std::cout << "[PASS] test_seeded_sampling_reproducible_across_preemption (Recompute+SwapOut exact)\n";
}

void test_chunked_prefill_and_http_validation() {
    const std::string long_prompt =
        "w01 w02 w03 w04 w05 w06 w07 w08 w09 w10 w11 w12 w13 w14 w15 w16 "
        "w17 w18 w19 w20 w21 w22 w23 w24 w25 w26 w27 w28 w29 w30 w31 w32";

    std::vector<std::int32_t> ref_toks;
    {
        infer::SchedulerConfig cfg;
        cfg.prefill_chunk_size = 0;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        auto r = sched.infer_sync(long_prompt, 8);
        P7_CHECK(r.ok);
        ref_toks = r.output_tokens;
        sched.stop();
    }
    {
        infer::SchedulerConfig cfg;
        cfg.prefill_chunk_size = 8;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        auto r = sched.infer_sync(long_prompt, 8);
        P7_CHECK(r.ok);
        P7_CHECK(r.output_tokens == ref_toks);
        sched.stop();
    }

#if defined(__linux__)
    infer::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    infer::InferenceServer server(scfg);
    P7_CHECK(server.start());
    std::thread srv_t([&] { server.serve_forever(); });
    const std::uint16_t port = server.bound_port();

    auto post = [&](const std::string& body) {
        return p7_http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
    };

    P7_CHECK(post("{\"prompt\":\"hi\",\"temperature\":-1}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"top_p\":1.2}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"top_k\":-1}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"repetition_penalty\":0}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"seed\":-5}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"stop\":[\"\"]}").find("400 Bad Request") != std::string::npos);
    P7_CHECK(post("{\"prompt\":\"hi\",\"max_tokens\":4,\"temperature\":0.7,\"top_k\":10,\"top_p\":0.9,\"seed\":7}")
                 .find("200 OK") != std::string::npos);

    server.stop();
    srv_t.join();
#endif

    std::cout << "[PASS] test_chunked_prefill_and_http_validation\n";
}

void test_real_model_batched_decode_and_sampling() {
    const std::string model_dir = "models/SmolLM2-135M";
    if (!std::filesystem::exists(model_dir + "/model.safetensors") ||
        !std::filesystem::exists(model_dir + "/tokenizer.json") ||
        !std::filesystem::exists(model_dir + "/config.json")) {
        std::cout << "[SKIP] test_real_model_batched_decode_and_sampling (weights absent)\n";
        return;
    }

    const std::vector<std::string> prompts = {
        "The capital of France is",
        "In computer science, a hash table is a data structure that",
        "1 + 2 = 3, 2 + 3 = 5, 3 + 4 =",
        "Linux kernel epoll and io_uring are used for",
    };

    // 1. Prove fused batched decode == single-sequence greedy output on SmolLM2-135M (Q8_0)
    std::vector<std::vector<std::int32_t>> single_out(prompts.size());
    std::vector<std::vector<std::int32_t>> batched_out(prompts.size());
    {
        infer::SchedulerConfig cfg;
        cfg.model_dir = model_dir;
        cfg.quant_mode = infer::ModelQuantMode::Q8_0;
        cfg.model_threads = 4;
        cfg.max_batch_size = 8;
        cfg.enable_batched_decode = false;
        cfg.kv_config.num_blocks = 128;
        cfg.kv_config.block_size_tokens = 16;
        infer::ContinuousScheduler sched(cfg);
        P7_CHECK(sched.has_real_model());
        sched.start();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            auto r = sched.infer_sync(prompts[i], 10);
            P7_CHECK(r.ok);
            single_out[i] = r.output_tokens;
        }
        sched.stop();
    }
    {
        infer::SchedulerConfig cfg;
        cfg.model_dir = model_dir;
        cfg.quant_mode = infer::ModelQuantMode::Q8_0;
        cfg.model_threads = 4;
        cfg.max_batch_size = 8;
        cfg.enable_batched_decode = true;
        cfg.kv_config.num_blocks = 128;
        cfg.kv_config.block_size_tokens = 16;
        infer::ContinuousScheduler sched(cfg);
        P7_CHECK(sched.has_real_model());
        sched.start();

        std::vector<std::thread> ths;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            ths.emplace_back([&, i] {
                auto r = sched.infer_sync(prompts[i], 10);
                P7_CHECK(r.ok);
                batched_out[i] = r.output_tokens;
            });
        }
        for (auto& t : ths) t.join();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            P7_CHECK(batched_out[i] == single_out[i]);
        }

        // 2. Verify stop sequence "." trims output on real model
        infer::SamplingParams stop_p{};
        stop_p.stop_sequences = {"."};
        auto rs = sched.infer_sync("The capital of France is", 16, stop_p);
        P7_CHECK(rs.ok);
        P7_CHECK(rs.text.find('.') == std::string::npos);
        P7_CHECK(rs.output_tokens.size() < 16);

        // 3. Verify seeded sampling reproducibility on real model
        infer::SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_k = 40;
        sp.top_p = 0.9f;
        sp.repetition_penalty = 1.1f;
        sp.has_seed = true;
        sp.seed = 2026ULL;
        auto s1 = sched.infer_sync(prompts[1], 10, sp);
        auto s2 = sched.infer_sync(prompts[1], 10, sp);
        P7_CHECK(s1.ok && s2.ok);
        P7_CHECK(s1.output_tokens == s2.output_tokens);

        sched.stop();
    }

    // 4. Verify chunked prefill matches unchunked prefill on real model
    {
        infer::SchedulerConfig cfg;
        cfg.model_dir = model_dir;
        cfg.quant_mode = infer::ModelQuantMode::Q8_0;
        cfg.model_threads = 4;
        cfg.prefill_chunk_size = 6;
        cfg.kv_config.num_blocks = 128;
        cfg.kv_config.block_size_tokens = 16;
        infer::ContinuousScheduler sched(cfg);
        sched.start();
        auto r = sched.infer_sync(prompts[1], 10);
        P7_CHECK(r.ok);
        P7_CHECK(r.output_tokens == single_out[1]);
        sched.stop();
    }

    std::cout << "[PASS] test_real_model_batched_decode_and_sampling (batched==single+stop+seed+chunked_prefill)\n";
}

}  // namespace

int run_phase7_tests() {
    g_p7_failures = 0;
    test_sampling_unit_and_validation();
    test_seeded_sampling_reproducible_across_preemption();
    test_chunked_prefill_and_http_validation();
    test_real_model_batched_decode_and_sampling();
    return g_p7_failures;
}
