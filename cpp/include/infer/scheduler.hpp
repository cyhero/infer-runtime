#pragma once

#include "infer/kv_cache.hpp"
#include "infer/llama_model.hpp"
#include "infer/lockfree_queue.hpp"
#include "infer/metrics.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/sampling.hpp"
#include "infer/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace infer {

enum class PreemptionPolicy {
    Recompute,  // Free victim's KV blocks; recompute prompt + generated tokens on resume
    SwapOut,    // Copy victim's KV blocks to host swap buffer; swap back in on resume
};

struct SchedulerConfig {
    std::size_t max_batch_size = 16;
    std::size_t max_tokens_per_step = 256;
    std::size_t hidden_dim = 64;   // Multiple of 32 (kQ8GroupSize)
    std::size_t vocab_size = 128;  // Multiple of 32
    std::size_t ingress_capacity = 1024;
    PreemptionPolicy preemption_policy = PreemptionPolicy::Recompute;
    std::size_t swap_space_blocks = 256;  // Max host swap blocks before falling back to recompute
    KVCacheConfig kv_config{};

    // Real-model options (empty model_dir = synthetic Q8_0 benchmark mode, default).
    std::string model_dir;
    ModelQuantMode quant_mode = ModelQuantMode::F32;
    std::size_t model_threads = 4;
    bool stop_on_eos = false;

    // Phase 7: cross-sequence fused batched decode & optional chunked prefill.
    bool enable_batched_decode = true;
    std::size_t prefill_chunk_size = 0;  // 0 = full uncached suffix per step; >0 = chunked prefill
};

struct InferenceRequest {
    std::uint64_t request_id = 0;
    std::string prompt;
    std::vector<std::int32_t> prompt_tokens;
    std::size_t max_new_tokens = 16;
    bool stream = false;
    SamplingParams sampling{};
    std::size_t cached_prompt_tokens = 0;  // Populated by scheduler when prefix cache skips prefill
    // Called per generated token (token_id, token_text, is_final, error_msg).
    std::function<void(std::int32_t, const std::string&, bool, const std::string&)> on_token;
    // Set by the server when the client disconnects mid-generation. The scheduler
    // drops the request (freeing its KV blocks) at the next step boundary without
    // invoking on_token again.
    std::shared_ptr<std::atomic<bool>> cancelled;
    [[nodiscard]] bool is_cancelled() const noexcept {
        return cancelled && cancelled->load(std::memory_order_relaxed);
    }
};

struct InferenceResult {
    std::uint64_t request_id = 0;
    std::string text;
    std::vector<std::int32_t> output_tokens;
    std::size_t prompt_tokens = 0;
    std::size_t cached_prompt_tokens = 0;
    std::uint64_t ttft_us = 0;
    std::uint64_t total_latency_us = 0;
    bool ok = false;
    std::string error;
};

// Iteration-Level Continuous Batching Scheduler:
//   - Lock-free MPMC request ingress
//   - Cross-sequence fused batched decode (shared weight reads) + optional chunked prefill
//   - Paged KV-Cache block reservation, RadixTree prefix reuse with true prefill
//     recomputation skipping, and vLLM-style preemption (Recompute or SwapOut)
//   - Greedy (default) and reproducible seeded sampling (temperature, top-k, top-p,
//     repetition penalty, stop sequences)
class ContinuousScheduler {
public:
    explicit ContinuousScheduler(const SchedulerConfig& cfg);
    ~ContinuousScheduler();

    ContinuousScheduler(const ContinuousScheduler&) = delete;
    ContinuousScheduler& operator=(const ContinuousScheduler&) = delete;

    void start();
    void stop();

    // Non-blocking enqueue onto lock-free MPMC ingress queue.
    bool submit(std::shared_ptr<InferenceRequest> req);

    // Synchronous convenience wrappers for tests / Python bindings.
    InferenceResult infer_sync(const std::string& prompt, std::size_t max_new_tokens = 16);
    InferenceResult infer_sync(const std::string& prompt,
                               std::size_t max_new_tokens,
                               const SamplingParams& sampling);

    // Tokenizes text using loaded BPE tokenizer (real model) or synthetic whitespace tokenizer.
    std::vector<std::int32_t> tokenize(const std::string& text) const;
    std::string detokenize_token(std::int32_t token_id) const;

    [[nodiscard]] bool has_real_model() const noexcept {
        return model_ != nullptr && model_->loaded() && tokenizer_ != nullptr && tokenizer_->loaded();
    }
    [[nodiscard]] const LlamaModel* model() const noexcept { return model_.get(); }
    [[nodiscard]] const BpeTokenizer* tokenizer() const noexcept { return tokenizer_.get(); }
    [[nodiscard]] const std::string& model_load_error() const noexcept { return model_load_error_; }

    [[nodiscard]] PagedKVCache& kv_cache() noexcept { return *kv_; }
    [[nodiscard]] const PagedKVCache& kv_cache() const noexcept { return *kv_; }
    [[nodiscard]] MetricsRegistry& metrics() noexcept { return metrics_; }
    [[nodiscard]] const MetricsRegistry& metrics() const noexcept { return metrics_; }
    [[nodiscard]] std::size_t active_sequences() const noexcept {
        return active_sequences_.load(std::memory_order_relaxed);
    }

private:
    struct ActiveSeq {
        std::shared_ptr<InferenceRequest> req;
        std::chrono::steady_clock::time_point arrival_time;
        std::chrono::steady_clock::time_point first_token_time;
        std::chrono::steady_clock::time_point last_token_time;
        bool prefilled = false;
        bool prefill_started = false;
        bool prefill_write_kv = true;
        std::size_t prefill_pos = 0;
        std::size_t generated = 0;
        std::int32_t last_token = 0;
        std::vector<std::int32_t> generated_tokens;
        std::string generated_text;
        bool kv_allocated = false;
        bool swapped_out = false;
        SwappedSequence swapped_kv;
    };

    void run_loop();
    // Returns false (and sets err) if the request's prompt/generation length can
    // never fit the model context or the KV block pool.
    bool check_request_bounds(InferenceRequest& req, std::string& err) const;
    void execute_step(std::vector<ActiveSeq>& running,
                      std::deque<ActiveSeq>& waiting,
                      std::size_t& swapped_blocks_used);
    void compute_logits_synthetic(std::uint64_t seq_id,
                                  std::int32_t input_token,
                                  std::size_t token_pos,
                                  bool write_kv,
                                  std::vector<float>& out_logits);
    std::int32_t sample_synthetic(std::uint64_t seq_id,
                                  std::int32_t input_token,
                                  std::size_t token_pos,
                                  bool write_kv,
                                  const SamplingParams& sampling,
                                  const std::vector<std::int32_t>& seen_tokens,
                                  std::uint64_t step_index);

    SchedulerConfig cfg_;
    std::unique_ptr<LlamaModel> model_;
    std::unique_ptr<BpeTokenizer> tokenizer_;
    std::string model_load_error_;
    std::unique_ptr<PagedKVCache> kv_;
    MetricsRegistry metrics_;
    MPMCQueue<std::shared_ptr<InferenceRequest>> ingress_;

    // Quantized Q8_0 synthetic weights (used only when model_dir is empty).
    std::vector<BlockQ8_0> w_qkv_q8_;    // [3 * hidden_dim, hidden_dim]
    std::vector<BlockQ8_0> w_lm_q8_;     // [vocab_size, hidden_dim]
    std::vector<float> token_embed_;     // [vocab_size, hidden_dim]

    // Each hot atomic lives on its own 64B cache line.
    alignas(64) std::atomic<bool> running_{false};
    alignas(64) std::atomic<std::uint64_t> next_req_id_{1};
    alignas(64) std::atomic<std::size_t> active_sequences_{0};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::thread worker_;
};

}  // namespace infer
