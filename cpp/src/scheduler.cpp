#include "infer/scheduler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>

namespace infer {

namespace {

constexpr std::array<const char*, 32> kVocabWords = {
    "infer", "cache", "paged", "block", "token", "batch", "async", "epoll",
    "uring", "simd", "avx2", "quant", "scale", "graph", "kernel", "memory",
    "arena", "lock", "free", "queue", "shard", "metric", "trace", "flame",
    "numa", "align", "stream", "prefill", "decode", "engine", "system", "fast"};

}  // namespace

ContinuousScheduler::ContinuousScheduler(const SchedulerConfig& cfg)
    : cfg_(cfg),
      ingress_(cfg.ingress_capacity) {
    if (!cfg_.model_dir.empty()) {
        auto tok = std::make_unique<BpeTokenizer>();
        auto mdl = std::make_unique<LlamaModel>();
        std::string err;
        if (!tok->load_from_file(cfg_.model_dir + "/tokenizer.json", err)) {
            model_load_error_ = "tokenizer load failed: " + err;
        } else if (!mdl->load_from_dir(cfg_.model_dir, cfg_.quant_mode, cfg_.model_threads, err)) {
            model_load_error_ = "model load failed: " + err;
        } else {
            const auto& mc = mdl->config();
            cfg_.hidden_dim = mc.hidden_size;
            cfg_.vocab_size = mc.vocab_size;
            cfg_.kv_config.num_layers = mc.num_hidden_layers;
            cfg_.kv_config.num_kv_heads = mc.num_key_value_heads;
            cfg_.kv_config.head_dim = mc.head_dim;
            tokenizer_ = std::move(tok);
            model_ = std::move(mdl);
        }
    }

    kv_ = std::make_unique<PagedKVCache>(cfg_.kv_config);

    if (!has_real_model()) {
        const std::size_t d = cfg_.hidden_dim;
        const std::size_t v = cfg_.vocab_size;

        token_embed_.resize(v * d);
        for (std::size_t tok = 0; tok < v; ++tok) {
            for (std::size_t j = 0; j < d; ++j) {
                const float angle = static_cast<float>((tok + 1) * (j + 3)) * 0.03125f;
                token_embed_[tok * d + j] = std::sin(angle) * 0.5f;
            }
        }

        std::vector<float> w_qkv_fp32(3 * d * d);
        for (std::size_t r = 0; r < 3 * d; ++r) {
            for (std::size_t c = 0; c < d; ++c) {
                const float angle = static_cast<float>((r + 7) * (c + 11)) * 0.0173f;
                w_qkv_fp32[r * d + c] = std::cos(angle) * (1.0f / std::sqrt(static_cast<float>(d)));
            }
        }
        w_qkv_q8_.resize((3 * d * d) / kQ8GroupSize);
        quantize_q8_0(w_qkv_fp32.data(), w_qkv_q8_.data(), w_qkv_fp32.size());

        std::vector<float> w_lm_fp32(v * d);
        for (std::size_t r = 0; r < v; ++r) {
            for (std::size_t c = 0; c < d; ++c) {
                const float angle = static_cast<float>((r + 5) * (c + 13)) * 0.0191f;
                w_lm_fp32[r * d + c] = std::sin(angle) * (1.0f / std::sqrt(static_cast<float>(d)));
            }
        }
        w_lm_q8_.resize((v * d) / kQ8GroupSize);
        quantize_q8_0(w_lm_fp32.data(), w_lm_q8_.data(), w_lm_fp32.size());
    }
}

ContinuousScheduler::~ContinuousScheduler() {
    stop();
}

void ContinuousScheduler::start() {
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) {
        return;
    }
    worker_ = std::thread(&ContinuousScheduler::run_loop, this);
}

void ContinuousScheduler::stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) {
        return;
    }
    wake_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::vector<std::int32_t> ContinuousScheduler::tokenize(const std::string& text) const {
    if (has_real_model()) {
        auto ids = tokenizer_->encode(text);
        if (ids.empty()) {
            ids.push_back(model_->config().bos_token_id);
        }
        return ids;
    }
    std::vector<std::int32_t> tokens;
    if (text.empty()) {
        tokens.push_back(1);
        return tokens;
    }
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && text[i] == ' ') {
            ++i;
        }
        if (i >= text.size()) {
            break;
        }
        std::uint32_t h = 2166136261U;
        while (i < text.size() && text[i] != ' ') {
            h ^= static_cast<std::uint8_t>(text[i]);
            h *= 16777619U;
            ++i;
        }
        tokens.push_back(static_cast<std::int32_t>(h % cfg_.vocab_size));
    }
    if (tokens.empty()) {
        tokens.push_back(1);
    }
    return tokens;
}

std::string ContinuousScheduler::detokenize_token(std::int32_t token_id) const {
    if (has_real_model()) {
        return tokenizer_->decode_token(token_id);
    }
    const auto idx = static_cast<std::size_t>(token_id >= 0 ? token_id : -token_id);
    return std::string(kVocabWords[idx % kVocabWords.size()]);
}

bool ContinuousScheduler::submit(std::shared_ptr<InferenceRequest> req) {
    if (!req) {
        return false;
    }
    if (req->request_id == 0) {
        req->request_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    }
    if (req->prompt_tokens.empty()) {
        req->prompt_tokens = tokenize(req->prompt);
    }
    if (req->max_new_tokens == 0) {
        req->max_new_tokens = 1;
    }
    metrics_.requests_total.add(1);
    if (!ingress_.try_push(std::move(req))) {
        metrics_.requests_failed.add(1);
        return false;
    }
    wake_cv_.notify_one();
    return true;
}

InferenceResult ContinuousScheduler::infer_sync(const std::string& prompt,
                                                std::size_t max_new_tokens) {
    auto req = std::make_shared<InferenceRequest>();
    req->prompt = prompt;
    req->prompt_tokens = tokenize(prompt);
    req->max_new_tokens = max_new_tokens;
    req->stream = false;

    const auto start = std::chrono::steady_clock::now();
    std::promise<InferenceResult> prom;
    auto fut = prom.get_future();

    req->request_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    auto accum = std::make_shared<InferenceResult>();
    accum->request_id = req->request_id;
    accum->prompt_tokens = req->prompt_tokens.size();
    bool first_seen = false;
    const bool real_model = has_real_model();
    const InferenceRequest* req_raw = req.get();

    req->on_token = [accum, start, first_seen, real_model, req_raw, &prom](
                        std::int32_t tok,
                        const std::string& text,
                        bool is_final,
                        const std::string& err) mutable {
        const auto now = std::chrono::steady_clock::now();
        if (!err.empty()) {
            accum->ok = false;
            accum->error = err;
            accum->total_latency_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - start).count());
            prom.set_value(*accum);
            return;
        }
        if (!first_seen) {
            first_seen = true;
            accum->cached_prompt_tokens = req_raw->cached_prompt_tokens;
            accum->ttft_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - start).count());
        }
        accum->output_tokens.push_back(tok);
        if (!real_model && !accum->text.empty()) {
            accum->text.push_back(' ');
        }
        accum->text += text;
        if (is_final) {
            accum->ok = true;
            accum->total_latency_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - start).count());
            prom.set_value(*accum);
        }
    };

    if (!submit(req)) {
        InferenceResult res;
        res.ok = false;
        res.error = "ingress queue full";
        return res;
    }
    return fut.get();
}

std::int32_t ContinuousScheduler::compute_next_token_synthetic(std::uint64_t seq_id,
                                                               std::int32_t input_token,
                                                               std::size_t token_pos,
                                                               bool write_kv) {
    const std::size_t d = cfg_.hidden_dim;
    const std::size_t v = cfg_.vocab_size;
    const auto tok_idx = static_cast<std::size_t>(input_token >= 0 ? input_token : 0) % v;

    std::vector<float> x(d);
    const float* emb = token_embed_.data() + tok_idx * d;
    const float pos_scale = 1.0f + 0.01f * static_cast<float>(token_pos % 64);
    for (std::size_t i = 0; i < d; ++i) {
        x[i] = emb[i] * pos_scale;
    }

    std::vector<float> qkv(3 * d);
    gemm_q8_0(x.data(), w_qkv_q8_.data(), qkv.data(), 1, 3 * d, d);

    const float* q = qkv.data();
    const float* k = qkv.data() + d;
    const float* val = qkv.data() + 2 * d;

    const std::size_t head_dim = kv_->config().head_dim;
    std::vector<float> attn_out(d, 0.0f);
    if (head_dim <= d) {
        if (write_kv) {
            kv_->write_kv(seq_id, token_pos, 0, 0, k, val);
        }
        paged_attention_f32(q, *kv_, seq_id, 0, 0, attn_out.data(), token_pos + 1);
    }

    for (std::size_t i = 0; i < d; ++i) {
        attn_out[i] += x[i];
    }

    std::vector<float> logits(v);
    gemm_q8_0(attn_out.data(), w_lm_q8_.data(), logits.data(), 1, v, d);

    std::size_t best_id = 0;
    float best_val = logits[0];
    for (std::size_t i = 1; i < v; ++i) {
        const float score = logits[i] + 0.001f * static_cast<float>((i + token_pos) % 7);
        if (score > best_val) {
            best_val = score;
            best_id = i;
        }
    }
    return static_cast<std::int32_t>(best_id);
}

void ContinuousScheduler::execute_step(std::vector<ActiveSeq>& running,
                                       std::deque<ActiveSeq>& waiting,
                                       std::size_t& swapped_blocks_used) {
    std::shared_ptr<InferenceRequest> incoming;
    while (ingress_.try_pop(incoming)) {
        ActiveSeq seq;
        seq.req = std::move(incoming);
        seq.arrival_time = std::chrono::steady_clock::now();
        waiting.push_back(std::move(seq));
    }

    while (!waiting.empty() && running.size() < cfg_.max_batch_size) {
        auto& next = waiting.front();
        if (next.swapped_out) {
            if (!kv_->swap_in_sequence(next.req->request_id, next.swapped_kv)) {
                break;
            }
            if (swapped_blocks_used >= next.swapped_kv.num_blocks) {
                swapped_blocks_used -= next.swapped_kv.num_blocks;
            } else {
                swapped_blocks_used = 0;
            }
            next.swapped_kv = {};
            next.swapped_out = false;
            next.kv_allocated = true;
            metrics_.swap_in_total.add(1);
            running.push_back(std::move(next));
            waiting.pop_front();
            continue;
        }

        if (next.generated_tokens.empty()) {
            if (!kv_->allocate_sequence(next.req->request_id, next.req->prompt_tokens)) {
                break;
            }
        } else {
            std::vector<std::int32_t> replay = next.req->prompt_tokens;
            if (next.generated_tokens.size() > 1) {
                replay.insert(replay.end(),
                              next.generated_tokens.begin(),
                              next.generated_tokens.end() - 1);
            }
            if (!kv_->allocate_sequence(next.req->request_id, replay)) {
                break;
            }
        }
        next.kv_allocated = true;
        running.push_back(std::move(next));
        waiting.pop_front();
    }

    active_sequences_.store(running.size(), std::memory_order_relaxed);
    if (running.empty()) {
        return;
    }

    metrics_.scheduler_steps_total.add(1);

    std::size_t token_budget = cfg_.max_tokens_per_step;
    std::vector<ActiveSeq> still_running;
    still_running.reserve(running.size());

    auto preempt_victim = [&](ActiveSeq victim) {
        bool did_swap = false;
        if (cfg_.preemption_policy == PreemptionPolicy::SwapOut && victim.kv_allocated) {
            std::vector<std::uint32_t> bt;
            std::size_t nt = 0;
            if (kv_->get_block_table(victim.req->request_id, bt, nt) &&
                swapped_blocks_used + bt.size() <= cfg_.swap_space_blocks &&
                kv_->swap_out_sequence(victim.req->request_id, victim.swapped_kv)) {
                victim.swapped_out = true;
                victim.kv_allocated = false;
                swapped_blocks_used += victim.swapped_kv.num_blocks;
                metrics_.preemptions_swap_total.add(1);
                metrics_.swap_out_blocks_total.add(victim.swapped_kv.num_blocks);
                did_swap = true;
            }
        }
        if (!did_swap) {
            if (victim.kv_allocated) {
                kv_->free_sequence(victim.req->request_id);
            }
            victim.kv_allocated = false;
            victim.prefilled = false;
            metrics_.preemptions_recompute_total.add(1);
        }
        metrics_.preemptions_total.add(1);
        waiting.push_front(std::move(victim));
    };

    const bool real_model = has_real_model();
    std::vector<float> logits;
    if (real_model) {
        logits.resize(model_->config().vocab_size);
    }

    for (std::size_t idx = 0; idx < running.size(); ++idx) {
        auto& seq = running[idx];
        if (token_budget == 0) {
            still_running.push_back(std::move(seq));
            continue;
        }

        std::int32_t next_tok = 0;
        bool seq_failed = false;

        if (!seq.prefilled) {
            if (!seq.generated_tokens.empty()) {
                // Recompute KV state for prompt + already-KV'd generated tokens without re-emitting.
                std::vector<std::int32_t> replay = seq.req->prompt_tokens;
                if (seq.generated_tokens.size() > 1) {
                    replay.insert(replay.end(),
                                  seq.generated_tokens.begin(),
                                  seq.generated_tokens.end() - 1);
                }
                const std::size_t cached = kv_->ready_prefix_tokens(seq.req->request_id);
                const std::size_t start_pos = std::min(cached, replay.size());
                if (start_pos > 0) {
                    metrics_.prefix_skipped_tokens_total.add(start_pos);
                }
                const std::size_t to_compute = replay.size() - start_pos;
                if (to_compute > 0) {
                    if (real_model) {
                        model_->forward_batch(*kv_, seq.req->request_id,
                                              replay.data() + start_pos, to_compute,
                                              start_pos, true, nullptr);
                    } else {
                        for (std::size_t p = start_pos; p < replay.size(); ++p) {
                            (void)compute_next_token_synthetic(seq.req->request_id, replay[p], p, true);
                        }
                    }
                    kv_->mark_kv_ready(seq.req->request_id, replay.size());
                }
                token_budget = (token_budget > to_compute) ? (token_budget - to_compute) : 0;
                seq.prefilled = true;
                still_running.push_back(std::move(seq));
                continue;
            }

            const auto& pt = seq.req->prompt_tokens;
            const std::size_t n = pt.size();
            const std::size_t cached = kv_->ready_prefix_tokens(seq.req->request_id);
            // If all prompt tokens are already cached, recompute only the last token
            // without overwriting shared KV so exact logits exist for token n - 1.
            const std::size_t start_pos = (cached >= n && n > 0) ? (n - 1) : cached;
            const bool write_kv = (cached < n);
            const std::size_t skipped = start_pos;
            const std::size_t to_compute = (n > start_pos) ? (n - start_pos) : 0;

            seq.req->cached_prompt_tokens = skipped;
            if (skipped > 0) {
                metrics_.prefix_skipped_tokens_total.add(skipped);
            }

            if (real_model) {
                model_->forward_batch(*kv_, seq.req->request_id,
                                      pt.data() + start_pos, to_compute,
                                      start_pos, write_kv, logits.data());
                next_tok = LlamaModel::argmax(logits.data(), logits.size());
            } else {
                for (std::size_t p = start_pos; p < n; ++p) {
                    next_tok = compute_next_token_synthetic(seq.req->request_id, pt[p], p, write_kv);
                }
            }
            if (write_kv) {
                kv_->mark_kv_ready(seq.req->request_id, n);
            }

            metrics_.prompt_tokens_total.add(n);
            token_budget = (token_budget > to_compute) ? (token_budget - to_compute) : 0;
            seq.prefilled = true;
            seq.first_token_time = std::chrono::steady_clock::now();
            seq.last_token_time = seq.first_token_time;
            const auto ttft = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    seq.first_token_time - seq.arrival_time)
                    .count());
            metrics_.ttft_us.record_us(ttft);
        } else {
            while (!kv_->append_token(seq.req->request_id, seq.last_token)) {
                if (running.size() > idx + 1) {
                    ActiveSeq victim = std::move(running.back());
                    running.pop_back();
                    preempt_victim(std::move(victim));
                } else if (!still_running.empty()) {
                    ActiveSeq victim = std::move(still_running.back());
                    still_running.pop_back();
                    preempt_victim(std::move(victim));
                } else {
                    if (seq.req->on_token) {
                        seq.req->on_token(-1, "", true, "KV cache exhausted");
                    }
                    kv_->free_sequence(seq.req->request_id);
                    metrics_.requests_failed.add(1);
                    seq_failed = true;
                    break;
                }
            }
            if (seq_failed) {
                continue;
            }
            const std::size_t token_pos = seq.req->prompt_tokens.size() + seq.generated - 1;
            if (real_model) {
                model_->forward_batch(*kv_, seq.req->request_id,
                                      &seq.last_token, 1, token_pos,
                                      true, logits.data());
                next_tok = LlamaModel::argmax(logits.data(), logits.size());
            } else {
                next_tok = compute_next_token_synthetic(seq.req->request_id, seq.last_token, token_pos, true);
            }
            kv_->mark_kv_ready(seq.req->request_id, token_pos + 1);
            token_budget = (token_budget > 0) ? (token_budget - 1) : 0;

            const auto now = std::chrono::steady_clock::now();
            const auto tpot = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - seq.last_token_time)
                    .count());
            seq.last_token_time = now;
            metrics_.tpot_us.record_us(tpot);
        }

        seq.last_token = next_tok;
        seq.generated_tokens.push_back(next_tok);
        ++seq.generated;
        metrics_.generated_tokens_total.add(1);

        const bool hit_eos =
            real_model && cfg_.stop_on_eos && (next_tok == model_->config().eos_token_id);
        const bool is_final = (seq.generated >= seq.req->max_new_tokens) || hit_eos;
        if (seq.req->on_token) {
            seq.req->on_token(next_tok, detokenize_token(next_tok), is_final, "");
        }

        if (is_final) {
            kv_->free_sequence(seq.req->request_id);
            metrics_.requests_completed.add(1);
            const auto total_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - seq.arrival_time)
                    .count());
            metrics_.request_latency_us.record_us(total_us);
        } else {
            still_running.push_back(std::move(seq));
        }
    }

    running = std::move(still_running);
    active_sequences_.store(running.size(), std::memory_order_relaxed);
}

void ContinuousScheduler::run_loop() {
    std::vector<ActiveSeq> running;
    std::deque<ActiveSeq> waiting;
    std::size_t swapped_blocks_used = 0;

    while (running_.load(std::memory_order_acquire) || !running.empty() || !waiting.empty() ||
           ingress_.size_approx() > 0) {
        execute_step(running, waiting, swapped_blocks_used);
        if (running.empty() && waiting.empty() && ingress_.size_approx() == 0) {
            std::unique_lock<std::mutex> lock(wake_mu_);
            wake_cv_.wait_for(lock, std::chrono::milliseconds(2), [this] {
                return !running_.load(std::memory_order_acquire) || ingress_.size_approx() > 0;
            });
        }
    }
}

}  // namespace infer
