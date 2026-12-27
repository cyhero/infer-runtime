#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infer {

// Zero-dependency Hugging Face tokenizer.json Byte-Level BPE tokenizer.
// Supports GPT-2 / SmolLM2 / Llama-3 style ByteLevel BPE with optional
// individual-digit pre-splitting and added special tokens.
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Loads a Hugging Face tokenizer.json file. Returns false and sets err on failure.
    bool load_from_file(const std::string& path, std::string& err);

    // Encodes UTF-8 text into token IDs (no implicit BOS/EOS added).
    [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const;

    // Decodes a sequence of token IDs back to UTF-8 text.
    [[nodiscard]] std::string decode(const std::vector<std::int32_t>& tokens) const;

    // Decodes a single token ID back to its raw UTF-8 byte sequence.
    [[nodiscard]] std::string decode_token(std::int32_t token_id) const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    [[nodiscard]] std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
    [[nodiscard]] std::int32_t bos_token_id() const noexcept { return bos_token_id_; }

private:
    struct AddedToken {
        std::string content;
        std::int32_t id = 0;
        bool special = false;
    };

    void init_byte_tables();
    void encode_segment(std::string_view seg, std::vector<std::int32_t>& out) const;
    void encode_piece_bpe(std::string_view piece, std::vector<std::int32_t>& out) const;

    bool loaded_ = false;
    bool split_individual_digits_ = false;
    bool use_gpt2_regex_ = true;
    std::int32_t bos_token_id_ = 0;
    std::int32_t eos_token_id_ = 0;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;  // key: "ab"
    std::vector<AddedToken> added_tokens_;                        // sorted longest-first

    std::string byte_to_utf8_[256];
    std::unordered_map<std::uint32_t, std::uint8_t> unicode_to_byte_;
};

}  // namespace infer
