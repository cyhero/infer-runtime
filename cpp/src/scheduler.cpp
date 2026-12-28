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

bool ContinuousScheduler::check_request_bounds(InferenceRequest& req, std::string& err) const {
    const std::size_t n = req.prompt_tokens.size();
    const std::size_t bs = std::max<std::size_t>(1, kv_->config().block_size_tokens);
    const std::size_t total_blocks = kv_->config().num_blocks;
    if (has_real_model()) {
        const std::size_t ctx = model_->context_limit();
        if (n > ctx) {
            err = "prompt too long: " + std::to_string(n) + " tokens exceeds model context limit " +
                  std::to_string(ctx);
            return false;
        }
        // Keep prompt + generated tokens within the context window.
        if (n + req.max_new_tokens > ctx) {
            req.max_new_tokens = (ctx > n) ? (ctx - n) : 1;
        }
    }
    const std::size_t blocks_needed = (n + req.max_new_tokens + bs - 1) / bs;
    const std::size_t prompt_blocks = (n + bs - 1) / bs;
    if (prompt_blocks > total_blocks) {
        err = "prompt too long: requires " + std::to_string(prompt_blocks) + " KV blocks but only " +
              std::to_string(total_blocks) + " exist";
        return false;
    }
    if (blocks_needed > total_blocks) {
        // Trim generation so the sequence fits the pool rather than failing.
        const std::size_t max_tokens_fit = total_blocks * bs;
        if (max_tokens_fit > n) {
            req.max_new_tokens = std::min(req.max_new_tokens, max_tokens_fit - n);
        } else {
            req.max_new_tokens = 1;
        }
    }
    return true;
}

bool ContinuousScheduler::submit(std::shared_ptr<InferenceRequest> req) {
    if (!req) {
        return false;
    }
    std::string verr;
    if (!validate_sampling_params(req->sampling, verr)) {
        metrics_.requests_total.add(1);
        metrics_.requests_failed.add(1);
        if (req->on_token) {
            req->on_token(-1, "", true, verr);
        }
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
    // Reject requests that can never be served instead of letting the admission
    // loop retry an impossible KV allocation forever (which previously spun the
    // scheduler thread at 100% CPU and blocked every later request).
    std::string rerr;
    if (!check_request_bounds(*req, rerr)) {
        metrics_.requests_total.add(1);
        metrics_.requests_failed.add(1);
        if (req->on_token) {
            req->on_token(-1, "", true, rerr);
        }
        return false;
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
    return infer_sync(prompt, max_new_tokens, SamplingParams{});
}

InferenceResult ContinuousScheduler::infer_sync(const std::string& prompt,
                                                std::size_t max_new_tokens,
                                                const SamplingParams& sampling) {
    std::string verr;
    if (!validate_sampling_params(sampling, verr)) {
        InferenceResult res;
        res.ok = false;
        res.error = verr;
        return res;
    }

    auto req = std::make_shared<InferenceRequest>();
    req->prompt = prompt;
    req->prompt_tokens = tokenize(prompt);
    req->max_new_tokens = max_new_tokens;
    req->stream = false;
    req->sampling = sampling;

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
    const auto stop_seqs = sampling.stop_sequences;

    req->on_token = [accum, start, first_seen, real_model, req_raw, stop_seqs, &prom](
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
        if (!text.empty()) {
            if (!real_model && !accum->text.empty()) {
                accum->text.push_back(' ');
            }
            accum->text += text;
        }
        if (is_final) {
            std::size_t trim_pos = 0;
            if (find_stop_sequence(accum->text, stop_seqs, trim_pos)) {
                accum->text.resize(trim_pos);
            }
            accum->ok = true;
            accum->total_latency_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - start).count());
            prom.set_value(*accum);
        }
    };

    if (!submit(req)) {
        if (fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            return fut.get();  // rejected with a specific error via on_token
        }
        InferenceResult res;
        res.ok = false;
        res.error = "ingress queue full";
        return res;
    }
    return fut.get();
}

void ContinuousScheduler::compute_logits_synthetic(std::uint64_t seq_id,
                                                   std::int32_t input_token,
                                                   std::size_t token_pos,
                                                   bool write_kv,
                                                   std::vector<float>& out_logits) {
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

    out_logits.resize(v);
    gemm_q8_0(attn_out.data(), w_lm_q8_.data(), out_logits.data(), 1, v, d);
    for (std::size_t i = 1; i < v; ++i) {
        out_logits[i] += 0.001f * static_cast<float>((i + token_pos) % 7);
    }
}

std::int32_t ContinuousScheduler::sample_synthetic(std::uint64_t seq_id,
                                                   std::int32_t input_token,
                                                   std::size_t token_pos,
                                                   bool write_kv,
                                                   const SamplingParams& sampling,
                                                   const std::vector<std::int32_t>& seen_tokens,
                                                   std::uint64_t step_index) {
    std::vector<float> logits;
    compute_logits_synthetic(seq_id, input_token, token_pos, write_kv, logits);
    return sample_next_token(logits.data(), logits.size(), sampling, seen_tokens, step_index);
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

    // Drop running requests whose clients disconnected, releasing their KV blocks.
    {
        std::vector<ActiveSeq> kept;
        kept.reserve(running.size());
        for (auto& seq : running) {
            if (seq.req->is_cancelled()) {
                if (seq.kv_allocated) {
                    kv_->free_sequence(seq.req->request_id);
                }
                metrics_.requests_failed.add(1);
            } else {
                kept.push_back(std::move(seq));
            }
        }
        running = std::move(kept);
    }

    // Drop queued requests whose clients disconnected.
    for (auto it = waiting.begin(); it != waiting.end();) {
        if (it->req->is_cancelled()) {
            if (it->kv_allocated) {
                kv_->free_sequence(it->req->request_id);
            }
            if (it->swapped_out) {
                swapped_blocks_used = (swapped_blocks_used >= it->swapped_kv.num_blocks)
                                          ? swapped_blocks_used - it->swapped_kv.num_blocks
                                          : 0;
                it->swapped_kv = {};
            }
            metrics_.requests_failed.add(1);
            it = waiting.erase(it);
        } else {
            ++it;
        }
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

        bool admitted = false;
        if (next.generated_tokens.empty()) {
            admitted = kv_->allocate_sequence(next.req->request_id, next.req->prompt_tokens);
        } else {
            std::vector<std::int32_t> replay = next.req->prompt_tokens;
            if (next.generated_tokens.size() > 1) {
                replay.insert(replay.end(),
                              next.generated_tokens.begin(),
                              next.generated_tokens.end() - 1);
            }
            admitted = kv_->allocate_sequence(next.req->request_id, replay);
        }
        if (!admitted) {
            // Nothing is running, so no blocks can be freed by later steps: the
            // allocation can never succeed. Fail the request instead of retrying
            // it on every loop iteration (which spun the scheduler at 100% CPU).
            if (running.empty()) {
                if (next.req->on_token) {
                    next.req->on_token(-1, "", true, "prompt too long: KV cache cannot hold the request");
                }
                metrics_.requests_failed.add(1);
                waiting.pop_front();
                continue;
            }
            break;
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
            victim.prefill_started = false;
            victim.prefill_pos = 0;
            metrics_.preemptions_recompute_total.add(1);
        }
        metrics_.preemptions_total.add(1);
        waiting.push_front(std::move(victim));
    };

    const bool real_model = has_real_model();
    const std::size_t vocab_size = real_model ? model_->config().vocab_size : cfg_.vocab_size;

    auto build_seen_tokens = [](const ActiveSeq& seq) {
        std::vector<std::int32_t> seen;
        if (seq.req->sampling.repetition_penalty == 1.0f) {
            return seen;
        }
        seen.reserve(seq.req->prompt_tokens.size() + seq.generated_tokens.size());
        seen.insert(seen.end(), seq.req->prompt_tokens.begin(), seq.req->prompt_tokens.end());
        seen.insert(seen.end(), seq.generated_tokens.begin(), seq.generated_tokens.end());
        return seen;
    };

    auto emit_token_and_update = [&](ActiveSeq& seq, std::int32_t next_tok) {
        seq.last_token = next_tok;
        seq.generated_tokens.push_back(next_tok);
        ++seq.generated;
        metrics_.generated_tokens_total.add(1);

        std::string tok_text = detokenize_token(next_tok);
        bool hit_stop = false;
        if (!seq.req->sampling.stop_sequences.empty()) {
            if (!real_model && !seq.generated_text.empty()) {
                seq.generated_text.push_back(' ');
            }
            seq.generated_text += tok_text;
            std::size_t trim_pos = 0;
            if (find_stop_sequence(seq.generated_text, seq.req->sampling.stop_sequences, trim_pos)) {
                hit_stop = true;
                // Deliver the full token text. Consumers accumulate raw pieces and
                // trim at the stop sequence themselves. Previously the piece was
                // cut here, so when the stop string began in an earlier token the
                // final piece was dropped and the accumulated text no longer
                // contained the stop string; the earlier prefix of the stop
                // string then leaked into non-streaming and streaming output.
            }
        }

        const bool hit_eos =
            real_model && cfg_.stop_on_eos && (next_tok == model_->config().eos_token_id);
        const bool is_final = (seq.generated >= seq.req->max_new_tokens) || hit_eos || hit_stop;
        if (seq.req->on_token) {
            seq.req->on_token(next_tok, tok_text, is_final, "");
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
    };

    // Partition running into prefill/recompute candidates and decode-ready candidates.
    std::vector<ActiveSeq> prefill_list;
    std::vector<ActiveSeq> decode_candidates;
    prefill_list.reserve(running.size());
    decode_candidates.reserve(running.size());
    for (auto& seq : running) {
        if (!seq.prefilled) {
            prefill_list.push_back(std::move(seq));
        } else {
            decode_candidates.push_back(std::move(seq));
        }
    }
    running.clear();

    // -------------------------------------------------------------------------
    // Pass A: Prefill & Recompute (supports optional chunked prefill so long
    //         prompts do not starve active decodes).
    // -------------------------------------------------------------------------
    std::vector<float> single_logits;
    if (real_model && !prefill_list.empty()) {
        single_logits.resize(vocab_size);
    }

    for (auto& seq : prefill_list) {
        if (token_budget == 0) {
            still_running.push_back(std::move(seq));
            continue;
        }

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
                    std::vector<float> dummy_logits;
                    for (std::size_t p = start_pos; p < replay.size(); ++p) {
                        compute_logits_synthetic(seq.req->request_id, replay[p], p, true, dummy_logits);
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
        if (!seq.prefill_started) {
            const std::size_t cached = kv_->ready_prefix_tokens(seq.req->request_id);
            const std::size_t start_pos = (cached >= n && n > 0) ? (n - 1) : cached;
            seq.prefill_write_kv = (cached < n);
            seq.prefill_pos = start_pos;
            seq.prefill_started = true;
            seq.req->cached_prompt_tokens = start_pos;
            if (start_pos > 0) {
                metrics_.prefix_skipped_tokens_total.add(start_pos);
            }
        }

        const std::size_t rem = (n > seq.prefill_pos) ? (n - seq.prefill_pos) : 0;
        std::size_t chunk = rem;
        if (cfg_.prefill_chunk_size > 0 && chunk > cfg_.prefill_chunk_size) {
            chunk = cfg_.prefill_chunk_size;
        }
        if (cfg_.prefill_chunk_size > 0 && chunk > token_budget) {
            chunk = token_budget;
        }
        const bool final_chunk = (seq.prefill_pos + chunk >= n);

        std::int32_t next_tok = 0;
        if (real_model) {
            model_->forward_batch(*kv_, seq.req->request_id,
                                  pt.data() + seq.prefill_pos, chunk,
                                  seq.prefill_pos, seq.prefill_write_kv,
                                  final_chunk ? single_logits.data() : nullptr);
            if (final_chunk) {
                const auto seen = build_seen_tokens(seq);
                next_tok = sample_next_token(single_logits.data(), vocab_size,
                                             seq.req->sampling, seen, 0);
            }
        } else {
            const auto seen = final_chunk ? build_seen_tokens(seq) : std::vector<std::int32_t>{};
            std::vector<float> dummy_logits;
            for (std::size_t p = seq.prefill_pos; p < seq.prefill_pos + chunk; ++p) {
                if (final_chunk && p + 1 == n) {
                    next_tok = sample_synthetic(seq.req->request_id, pt[p], p,
                                                seq.prefill_write_kv, seq.req->sampling, seen, 0);
                } else {
                    compute_logits_synthetic(seq.req->request_id, pt[p], p,
                                             seq.prefill_write_kv, dummy_logits);
                }
            }
        }

        seq.prefill_pos += chunk;
        if (seq.prefill_write_kv) {
            kv_->mark_kv_ready(seq.req->request_id, seq.prefill_pos);
        }
        token_budget = (token_budget > chunk) ? (token_budget - chunk) : 0;

        if (!final_chunk) {
            still_running.push_back(std::move(seq));
            continue;
        }

        metrics_.prompt_tokens_total.add(n);
        seq.prefilled = true;
        seq.first_token_time = std::chrono::steady_clock::now();
        seq.last_token_time = seq.first_token_time;
        const auto ttft = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                seq.first_token_time - seq.arrival_time)
                .count());
        metrics_.ttft_us.record_us(ttft);

        emit_token_and_update(seq, next_tok);
    }

    // -------------------------------------------------------------------------
    // Pass B: Cross-Sequence Fused Batched Decode
    //         Reserve KV slots (preempting LIFO victims if needed), then run
    //         all active decodes through one batched forward pass so projections,
    //         MLP, and LM head share weight reads across sequences.
    // -------------------------------------------------------------------------
    std::vector<ActiveSeq> decode_batch;
    decode_batch.reserve(decode_candidates.size());

    for (std::size_t idx = 0; idx < decode_candidates.size(); ++idx) {
        auto& seq = decode_candidates[idx];
        if (token_budget == 0) {
            still_running.push_back(std::move(seq));
            continue;
        }
        bool seq_failed = false;
        while (!kv_->append_token(seq.req->request_id, seq.last_token)) {
            if (decode_candidates.size() > idx + 1) {
                ActiveSeq victim = std::move(decode_candidates.back());
                decode_candidates.pop_back();
                preempt_victim(std::move(victim));
            } else if (!decode_batch.empty()) {
                ActiveSeq victim = std::move(decode_batch.back());
                decode_batch.pop_back();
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
        token_budget = (token_budget > 0) ? (token_budget - 1) : 0;
        decode_batch.push_back(std::move(seq));
    }

    if (!decode_batch.empty()) {
        if (real_model && cfg_.enable_batched_decode && decode_batch.size() > 1) {
            const std::size_t B = decode_batch.size();
            std::vector<DecodeSlot> slots(B);
            for (std::size_t b = 0; b < B; ++b) {
                const auto& seq = decode_batch[b];
                slots[b].seq_id = seq.req->request_id;
                slots[b].token = seq.last_token;
                slots[b].pos = seq.req->prompt_tokens.size() + seq.generated - 1;
                slots[b].write_kv = true;
            }
            std::vector<float> batch_logits(B * vocab_size);
            model_->forward_decode_batch(*kv_, slots, batch_logits.data());

            const auto now = std::chrono::steady_clock::now();
            for (std::size_t b = 0; b < B; ++b) {
                auto& seq = decode_batch[b];
                kv_->mark_kv_ready(seq.req->request_id, slots[b].pos + 1);
                const auto seen = build_seen_tokens(seq);
                const std::int32_t next_tok = sample_next_token(
                    batch_logits.data() + b * vocab_size, vocab_size,
                    seq.req->sampling, seen, seq.generated);

                const auto tpot = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(now - seq.last_token_time)
                        .count());
                seq.last_token_time = now;
                metrics_.tpot_us.record_us(tpot);

                emit_token_and_update(seq, next_tok);
            }
        } else {
            if (real_model && single_logits.size() != vocab_size) {
                single_logits.resize(vocab_size);
            }
            for (auto& seq : decode_batch) {
                const std::size_t token_pos = seq.req->prompt_tokens.size() + seq.generated - 1;
                const auto seen = build_seen_tokens(seq);
                std::int32_t next_tok = 0;
                if (real_model) {
                    model_->forward_batch(*kv_, seq.req->request_id,
                                          &seq.last_token, 1, token_pos,
                                          true, single_logits.data());
                    next_tok = sample_next_token(single_logits.data(), vocab_size,
                                                 seq.req->sampling, seen, seq.generated);
                } else {
                    next_tok = sample_synthetic(seq.req->request_id, seq.last_token, token_pos,
                                                true, seq.req->sampling, seen, seq.generated);
                }
                kv_->mark_kv_ready(seq.req->request_id, token_pos + 1);

                const auto now = std::chrono::steady_clock::now();
                const auto tpot = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(now - seq.last_token_time)
                        .count());
                seq.last_token_time = now;
                metrics_.tpot_us.record_us(tpot);

                emit_token_and_update(seq, next_tok);
            }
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
