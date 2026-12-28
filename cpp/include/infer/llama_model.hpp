#pragma once

#include "infer/kv_cache.hpp"
#include "infer/quant_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infer {

enum class ModelQuantMode {
    F32,   // Exact BF16/F16/F32 safetensors weights converted to FP32
    Q8_0,  // Linear projection weights quantized to Q8_0 (32-element symmetric blocks)
};

struct DecodeSlot {
    std::uint64_t seq_id = 0;
    std::int32_t token = 0;
    std::size_t pos = 0;
    bool write_kv = true;
};

struct LlamaConfig {
    std::size_t vocab_size = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_hidden_layers = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t head_dim = 0;
    std::size_t max_position_embeddings = 2048;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool tie_word_embeddings = true;
    std::int32_t bos_token_id = 0;
    std::int32_t eos_token_id = 0;
    std::string model_type;
};

// Real decoder-only Llama-architecture Transformer (SmolLM2 / Llama / Qwen-style)
// loaded via the repo's zero-copy SafetensorsFile mmap reader.
// Supports GQA Paged Attention, half-split RoPE, RMSNorm, SwiGLU MLP,
// F32 and Q8_0 weight modes, and batched prefill GEMM.
class LlamaModel {
public:
    LlamaModel();
    ~LlamaModel();

    LlamaModel(const LlamaModel&) = delete;
    LlamaModel& operator=(const LlamaModel&) = delete;

    // Loads config.json and model.safetensors from model_dir.
    bool load_from_dir(const std::string& model_dir,
                       ModelQuantMode quant_mode,
                       std::size_t num_threads,
                       std::string& err);

    // Runs forward pass for tokens[0..num_tokens-1] starting at position start_pos.
    // - If write_kv is true, writes K/V into kv at positions [start_pos, start_pos + num_tokens).
    // - If write_kv is false (e.g. 100% prefix-cache hit recomputing the last token's logits),
    //   reads existing K/V from kv without mutating shared cached blocks.
    // - If out_last_logits != nullptr, writes [vocab_size] logits for the last token.
    // - If out_all_logits != nullptr, writes [num_tokens * vocab_size] logits for all tokens.
    void forward_batch(PagedKVCache& kv,
                       std::uint64_t seq_id,
                       const std::int32_t* tokens,
                       std::size_t num_tokens,
                       std::size_t start_pos,
                       bool write_kv,
                       float* out_last_logits,
                       float* out_all_logits = nullptr) const;

    // Fused cross-sequence batched decode forward pass.
    // Shares weight reads for QKV/O projections, SwiGLU MLP, and LM head across all
    // slots while executing per-sequence RoPE, KV writes, and GQA Paged Attention.
    // out_logits must have space for slots.size() * config().vocab_size floats.
    void forward_decode_batch(PagedKVCache& kv,
                              const std::vector<DecodeSlot>& slots,
                              float* out_logits) const;

    // Convenience: returns argmax token ID from logits[vocab_size].
    static std::int32_t argmax(const float* logits, std::size_t vocab_size) noexcept;

    [[nodiscard]] const LlamaConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] ModelQuantMode quant_mode() const noexcept { return quant_mode_; }
    [[nodiscard]] std::size_t num_threads() const noexcept { return num_threads_; }
    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    // Maximum sequence length (prompt + generated tokens) supported by the RoPE table.
    [[nodiscard]] std::size_t context_limit() const noexcept { return rope_max_pos_; }
    [[nodiscard]] std::string quant_mode_name() const noexcept {
        return quant_mode_ == ModelQuantMode::Q8_0 ? "q8_0" : "f32";
    }

private:
    struct LinearWeight {
        std::size_t out_dim = 0;
        std::size_t in_dim = 0;
        std::vector<float> f32;
        std::vector<BlockQ8_0> q8;
    };

    struct LayerWeights {
        std::vector<float> input_layernorm;
        std::vector<float> post_attention_layernorm;
        LinearWeight q_proj;
        LinearWeight k_proj;
        LinearWeight v_proj;
        LinearWeight o_proj;
        LinearWeight gate_proj;
        LinearWeight up_proj;
        LinearWeight down_proj;
    };

    struct WorkerPool;

    void linear_forward(const float* x,
                        const LinearWeight& w,
                        float* y,
                        std::size_t batch_tokens) const;
    void apply_rope(float* vec, std::size_t num_heads, std::size_t pos) const noexcept;

    LlamaConfig cfg_{};
    ModelQuantMode quant_mode_ = ModelQuantMode::F32;
    std::size_t num_threads_ = 1;
    bool loaded_ = false;

    std::vector<float> embed_tokens_;  // [vocab_size, hidden_size]
    std::vector<float> final_norm_;    // [hidden_size]
    LinearWeight lm_head_;             // [vocab_size, hidden_size]
    std::vector<LayerWeights> layers_;

    std::size_t rope_max_pos_ = 0;
    std::vector<float> rope_cos_;  // [rope_max_pos_, head_dim / 2]
    std::vector<float> rope_sin_;  // [rope_max_pos_, head_dim / 2]

    std::unique_ptr<WorkerPool> pool_;
};

}  // namespace infer
