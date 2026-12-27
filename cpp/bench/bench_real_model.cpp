#include "infer/llama_model.hpp"
#include "infer/scheduler.hpp"
#include "infer/tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

double compute_log_softmax_nll(const float* logits, std::size_t vocab, std::int32_t target) {
    if (target < 0 || static_cast<std::size_t>(target) >= vocab) return 0.0;
    float max_v = logits[0];
    for (std::size_t i = 1; i < vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    const double log_sum = static_cast<double>(max_v) + std::log(sum_exp);
    return log_sum - static_cast<double>(logits[target]);
}

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/SmolLM2-135M";
    std::string mode = "verify";
    std::string quant_str = "f32";
    std::string logits_out;
    std::string ppl_text_file;
    std::size_t threads = 4;
    std::size_t max_new_tokens = 24;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nv = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model-dir") model_dir = nv();
        else if (a == "--mode") mode = nv();
        else if (a == "--quant") quant_str = nv();
        else if (a == "--threads") threads = std::strtoull(nv().c_str(), nullptr, 10);
        else if (a == "--max-new-tokens") max_new_tokens = std::strtoull(nv().c_str(), nullptr, 10);
        else if (a == "--logits-out") logits_out = nv();
        else if (a == "--ppl-file") ppl_text_file = nv();
    }

    const auto qmode = (quant_str == "q8_0") ? infer::ModelQuantMode::Q8_0 : infer::ModelQuantMode::F32;

    if (mode == "verify") {
        infer::BpeTokenizer tok;
        infer::LlamaModel model;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!tok.load_from_file(model_dir + "/tokenizer.json", err)) {
            std::cerr << "Tokenizer error: " << err << "\n";
            return 1;
        }
        if (!model.load_from_dir(model_dir, qmode, threads, err)) {
            std::cerr << "Model error: " << err << "\n";
            return 1;
        }
        const auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();

        infer::KVCacheConfig kv_cfg;
        kv_cfg.num_blocks = 128;
        kv_cfg.block_size_tokens = 16;
        kv_cfg.num_layers = model.config().num_hidden_layers;
        kv_cfg.num_kv_heads = model.config().num_key_value_heads;
        kv_cfg.head_dim = model.config().head_dim;
        kv_cfg.enable_prefix_caching = false;
        infer::PagedKVCache kv(kv_cfg);

        const std::vector<std::string> prompts = {
            "The capital of France is",
            "In computer science, a hash table is a data structure that",
            "1 + 2 = 3, 2 + 3 = 5, 3 + 4 =",
            "Don't stop believing! It's 2026.\nNew line\twith tabs.",
        };

        std::ofstream logits_ofs;
        if (!logits_out.empty()) {
            logits_ofs.open(logits_out, std::ios::binary);
        }

        std::cout << "{\"load_ms\":" << load_ms << ",\"quant\":\"" << quant_str
                  << "\",\"vocab_size\":" << model.config().vocab_size << ",\"prompts\":[";
        for (std::size_t idx = 0; idx < prompts.size(); ++idx) {
            if (idx > 0) std::cout << ",";
            const auto ids = tok.encode(prompts[idx]);
            const std::uint64_t sid = idx + 1;
            kv.allocate_sequence(sid, ids);
            std::vector<float> logits(model.config().vocab_size);
            model.forward_batch(kv, sid, ids.data(), ids.size(), 0, true, logits.data());
            if (logits_ofs) {
                logits_ofs.write(reinterpret_cast<const char*>(logits.data()),
                                 static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }

            std::vector<std::int32_t> gen_ids;
            std::int32_t next_tok = infer::LlamaModel::argmax(logits.data(), logits.size());
            gen_ids.push_back(next_tok);
            for (std::size_t g = 1; g < max_new_tokens; ++g) {
                kv.append_token(sid, next_tok);
                model.forward_batch(kv, sid, &next_tok, 1, ids.size() + g - 1, true, logits.data());
                next_tok = infer::LlamaModel::argmax(logits.data(), logits.size());
                gen_ids.push_back(next_tok);
            }
            kv.free_sequence(sid);

            std::cout << "{\"prompt\":\"" << json_esc(prompts[idx]) << "\",\"ids\":[";
            for (std::size_t j = 0; j < ids.size(); ++j) {
                if (j > 0) std::cout << ",";
                std::cout << ids[j];
            }
            std::cout << "],\"gen_ids\":[";
            for (std::size_t j = 0; j < gen_ids.size(); ++j) {
                if (j > 0) std::cout << ",";
                std::cout << gen_ids[j];
            }
            std::cout << "],\"gen_text\":\"" << json_esc(tok.decode(gen_ids)) << "\"}";
        }
        std::cout << "]";

        // Perplexity on small public-domain passage
        if (!ppl_text_file.empty()) {
            std::ifstream pfs(ppl_text_file, std::ios::binary);
            std::string text((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
            const auto ids = tok.encode(text);
            if (ids.size() > 2) {
                const std::size_t eval_len = std::min<std::size_t>(ids.size(), 256);
                std::vector<std::int32_t> sub(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(eval_len));
                kv.allocate_sequence(999, sub);
                std::vector<float> all_logits(eval_len * model.config().vocab_size);
                model.forward_batch(kv, 999, sub.data(), eval_len, 0, true, nullptr, all_logits.data());
                kv.free_sequence(999);
                double nll_sum = 0.0;
                for (std::size_t p = 0; p + 1 < eval_len; ++p) {
                    nll_sum += compute_log_softmax_nll(
                        all_logits.data() + p * model.config().vocab_size,
                        model.config().vocab_size, sub[p + 1]);
                }
                const double avg_nll = nll_sum / static_cast<double>(eval_len - 1);
                const double ppl = std::exp(avg_nll);
                std::cout << ",\"ppl_tokens\":" << eval_len
                          << ",\"avg_nll\":" << std::fixed << std::setprecision(6) << avg_nll
                          << ",\"perplexity\":" << std::fixed << std::setprecision(4) << ppl;
            }
        }
        std::cout << "}\n";
        return 0;
    }

    if (mode == "bench_prefix") {
        // Shared system-prompt prefix (~112+ tokens) + distinct suffixes
        const std::string shared_prefix =
            "You are a systems engineering assistant specializing in Linux kernel internals, "
            "C++20 lock-free data structures, NUMA-aware memory allocators, SIMD vectorization, "
            "and high-throughput LLM inference serving engines with paged KV caches. "
            "Always provide concise, accurate, and technically rigorous answers grounded in "
            "hardware realities such as L1/L2/L3 cache line alignment, memory bandwidth limits, "
            "branch prediction, and kernel bypass I/O using io_uring and registered buffers. "
            "When explaining an algorithm, describe its time complexity, space complexity, and "
            "practical cache behavior on modern x86_64 server processors. Question: ";

        const std::vector<std::string> suffixes = {
            "Explain how a ring buffer avoids false sharing between producer and consumer.",
            "Explain why paged KV caching reduces memory fragmentation during serving.",
            "Explain how grouped-query attention reduces KV cache bandwidth during decode.",
            "Explain how radix tree prefix caching avoids redundant prefill computation.",
            "Explain why Q8_0 symmetric quantization preserves accuracy for linear layers.",
            "Explain how continuous batching improves GPU and CPU utilization under load.",
        };

        auto run_bench = [&](bool enable_prefix) {
            infer::SchedulerConfig scfg;
            scfg.model_dir = model_dir;
            scfg.quant_mode = qmode;
            scfg.model_threads = threads;
            scfg.max_batch_size = 8;
            scfg.max_tokens_per_step = 512;
            scfg.kv_config.num_blocks = 256;
            scfg.kv_config.block_size_tokens = 16;
            scfg.kv_config.enable_prefix_caching = enable_prefix;
            scfg.kv_config.prefix_cache_mode = infer::PrefixCacheMode::Radix;

            infer::ContinuousScheduler sched(scfg);
            if (!sched.has_real_model()) {
                std::cerr << "Failed to load model: " << sched.model_load_error() << "\n";
                std::exit(1);
            }
            sched.start();

            // Warmup request (populates prefix cache when enabled)
            auto warm = sched.infer_sync(shared_prefix + "Explain what a cache line is.", 16);

            const auto t_start = std::chrono::steady_clock::now();
            std::vector<std::uint64_t> ttfts;
            std::vector<std::uint64_t> totals;
            std::size_t total_prompt_toks = 0;
            std::size_t total_cached_toks = 0;
            std::size_t total_gen_toks = 0;
            std::vector<std::vector<std::int32_t>> outputs;

            for (const auto& suf : suffixes) {
                auto r = sched.infer_sync(shared_prefix + suf, 16);
                ttfts.push_back(r.ttft_us);
                totals.push_back(r.total_latency_us);
                total_prompt_toks += r.prompt_tokens;
                total_cached_toks += r.cached_prompt_tokens;
                total_gen_toks += r.output_tokens.size();
                outputs.push_back(r.output_tokens);
            }
            const double wall_s = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t_start)
                                      .count();
            const auto kv_s = sched.kv_cache().stats();
            const auto skipped_metric = sched.metrics().prefix_skipped_tokens_total.load();
            sched.stop();

            double sum_ttft = 0.0, sum_tot = 0.0;
            for (auto v : ttfts) sum_ttft += static_cast<double>(v);
            for (auto v : totals) sum_tot += static_cast<double>(v);
            const double mean_ttft_ms = (sum_ttft / static_cast<double>(ttfts.size())) / 1000.0;
            const double mean_tot_ms = (sum_tot / static_cast<double>(totals.size())) / 1000.0;

            std::cout << (enable_prefix ? "[PREFIX_ON ]" : "[PREFIX_OFF]")
                      << " quant=" << quant_str
                      << " threads=" << threads
                      << " reqs=" << suffixes.size()
                      << " prompt_toks=" << total_prompt_toks
                      << " cached_toks=" << total_cached_toks
                      << " skipped_metric=" << skipped_metric
                      << " kv_hit_blocks=" << kv_s.prefix_hit_blocks
                      << " mean_ttft_ms=" << std::fixed << std::setprecision(2) << mean_ttft_ms
                      << " mean_lat_ms=" << mean_tot_ms
                      << " wall_s=" << std::setprecision(3) << wall_s
                      << " gen_tok_s=" << std::setprecision(2) << (static_cast<double>(total_gen_toks) / wall_s)
                      << " total_tok_s=" << (static_cast<double>(total_prompt_toks + total_gen_toks) / wall_s)
                      << "\n";
            return outputs;
        };

        auto out_off = run_bench(false);
        auto out_on = run_bench(true);
        bool exact = (out_off == out_on);
        std::cout << "[EQUIVALENCE] cached_vs_uncached_exact_match=" << (exact ? "YES" : "NO") << "\n";
        return exact ? 0 : 2;
    }

    return 0;
}
