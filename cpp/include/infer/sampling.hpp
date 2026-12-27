#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace infer {

struct SamplingParams {
    float temperature = 0.0f;         // 0.0 = greedy argmax (default); must be >= 0 and finite
    std::int32_t top_k = 0;           // 0 = disabled; must be >= 0
    float top_p = 1.0f;               // 1.0 = disabled; must be in (0, 1] and finite
    float repetition_penalty = 1.0f;  // 1.0 = disabled; must be > 0 and finite
    std::vector<std::string> stop_sequences;  // max 16 non-empty strings, each <= 256 bytes
    bool has_seed = false;
    std::uint64_t seed = 0;

    [[nodiscard]] bool is_greedy() const noexcept {
        return temperature == 0.0f;
    }
};

// Strictly validates all sampling parameters. Returns false and sets err on invalid input.
bool validate_sampling_params(const SamplingParams& params, std::string& err);

// Deterministic SplitMix64 hash -> uniform double in [0, 1).
double deterministic_uniform_01(std::uint64_t seed, std::uint64_t step_index) noexcept;

// Samples the next token ID from logits[0..vocab_size-1].
// Note: may modify logits in-place for repetition penalty / temperature scaling.
// Seeded sampling derives its draw deterministically from (params.seed, step_index),
// making sampled outputs 100% reproducible across preemption and batching order.
std::int32_t sample_next_token(float* logits,
                               std::size_t vocab_size,
                               const SamplingParams& params,
                               const std::vector<std::int32_t>& seen_tokens,
                               std::uint64_t step_index);

// Checks whether accumulated text contains any stop sequence.
// If found, sets out_trim_pos to the earliest stop-sequence start index and returns true.
bool find_stop_sequence(const std::string& text,
                        const std::vector<std::string>& stop_sequences,
                        std::size_t& out_trim_pos) noexcept;

}  // namespace infer
