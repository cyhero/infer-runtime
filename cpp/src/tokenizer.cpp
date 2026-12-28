#include "infer/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace infer {

namespace {

// Upper bound on token ids accepted from tokenizer.json. Real vocabularies are
// well below this (SmolLM2: 49152); the bound stops a hostile id such as 1e11
// from forcing a gigantic id_to_token_ resize (allocation failure / abort).
constexpr std::int64_t kMaxTokenizerTokenId = 1 << 21;


std::string encode_utf8(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

std::uint32_t decode_utf8(std::string_view s, std::size_t& pos) noexcept {
    if (pos >= s.size()) return 0;
    const auto b0 = static_cast<std::uint8_t>(s[pos]);
    if (b0 < 0x80U) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        pos += 2;
        return ((static_cast<std::uint32_t>(b0 & 0x1FU) << 6) | (b1 & 0x3FU));
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 2 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(s[pos + 2]);
        pos += 3;
        return ((static_cast<std::uint32_t>(b0 & 0x0FU) << 12) |
                (static_cast<std::uint32_t>(b1 & 0x3FU) << 6) | (b2 & 0x3FU));
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 3 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(s[pos + 2]);
        const auto b3 = static_cast<std::uint8_t>(s[pos + 3]);
        pos += 4;
        return ((static_cast<std::uint32_t>(b0 & 0x07U) << 18) |
                (static_cast<std::uint32_t>(b1 & 0x3FU) << 12) |
                (static_cast<std::uint32_t>(b2 & 0x3FU) << 6) | (b3 & 0x3FU));
    }
    ++pos;
    return 0xFFFDU;
}

inline bool is_unicode_space(std::uint32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0xA0U || cp == 0x2000U || cp == 0x2001U || cp == 0x2002U || cp == 0x2003U ||
           cp == 0x3000U;
}

inline bool is_unicode_digit(std::uint32_t cp) noexcept {
    return cp >= '0' && cp <= '9';
}

inline bool is_unicode_letter(std::uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0U && cp <= 0x024FU && cp != 0xD7U && cp != 0xF7U) return true;
    if (cp >= 0x0370U && cp <= 0x052FU) return true;
    if (cp >= 0x4E00U && cp <= 0x9FFFU) return true;
    return false;
}

class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) noexcept : src_(src) {}

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const noexcept { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }

    bool consume(char c) noexcept {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    err = "unterminated escape in JSON string";
                    return false;
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) {
                            err = "truncated unicode escape";
                            return false;
                        }
                        std::uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = src_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<std::uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<std::uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<std::uint32_t>(10 + h - 'A');
                            else {
                                err = "invalid hex in unicode escape";
                                return false;
                            }
                        }
                        if (cp >= 0xD800U && cp <= 0xDBFFU && pos_ + 6 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            std::uint32_t lo = 0;
                            for (int k = 0; k < 4; ++k) {
                                const char h = src_[pos_++];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= static_cast<std::uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= static_cast<std::uint32_t>(10 + h - 'a');
                                else if (h >= 'A' && h <= 'F') lo |= static_cast<std::uint32_t>(10 + h - 'A');
                                else {
                                    err = "invalid hex in surrogate unicode escape";
                                    return false;
                                }
                            }
                            if (lo >= 0xDC00U && lo <= 0xDFFFU) {
                                cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                            }
                        }
                        out += encode_utf8(cp);
                        break;
                    }
                    default:
                        out.push_back(e);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_int(std::int64_t& out, std::string& err) {
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "expected integer";
            return false;
        }
        bool neg = false;
        if (src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            err = "invalid integer";
            return false;
        }
        // Accumulate in unsigned arithmetic and reject values that do not fit in
        // int64_t instead of overflowing (undefined behaviour for signed types).
        std::uint64_t val = 0;
        bool overflow = false;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const auto digit = static_cast<std::uint64_t>(src_[pos_] - '0');
            if (val > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
                overflow = true;
            } else {
                val = val * 10 + digit;
            }
            ++pos_;
        }
        const std::uint64_t limit = neg ? (std::uint64_t{1} << 63)
                                        : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        if (overflow || val > limit) {
            err = "integer out of range";
            return false;
        }
        if (neg) {
            out = (val == (std::uint64_t{1} << 63)) ? std::numeric_limits<std::int64_t>::min()
                                                   : -static_cast<std::int64_t>(val);
        } else {
            out = static_cast<std::int64_t>(val);
        }
        return true;
    }

    bool parse_bool(bool& out, std::string& err) {
        skip_ws();
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = true;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = false;
            return true;
        }
        err = "expected boolean";
        return false;
    }

    bool skip_value(std::string& err, int depth = 0) {
        if (depth > 64) {
            err = "JSON nesting too deep";
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "unexpected EOF in JSON";
            return false;
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_string(k, err)) return false;
                if (!consume(':')) { err = "expected ':'"; return false; }
                if (!skip_value(err, depth + 1)) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume('}')) return true;
                err = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skip_value(err, depth + 1)) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume(']')) return true;
                err = "expected ',' or ']'";
                return false;
            }
        }
        while (pos_ < src_.size()) {
            const char ch = src_[pos_];
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' ||
                ch == '\r' || ch == '\n') {
                break;
            }
            ++pos_;
        }
        return true;
    }

private:
    std::string_view src_;
    std::size_t pos_ = 0;
};

}  // namespace

void BpeTokenizer::init_byte_tables() {
    unicode_to_byte_.clear();
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    std::uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const std::uint32_t cp = is_direct[b] ? static_cast<std::uint32_t>(b) : extra++;
        byte_to_utf8_[b] = encode_utf8(cp);
        unicode_to_byte_[cp] = static_cast<std::uint8_t>(b);
    }
}

bool BpeTokenizer::load_from_file(const std::string& path, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open tokenizer file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();

    init_byte_tables();
    vocab_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    added_tokens_.clear();
    split_individual_digits_ = false;
    use_gpt2_regex_ = true;
    loaded_ = false;

    JsonCursor cur(content);
    if (!cur.consume('{')) {
        err = "tokenizer.json root must be an object";
        return false;
    }

    auto parse_pre_tokenizer = [&](auto& self) -> bool {
        if (!cur.consume('{')) {
            return cur.skip_value(err);
        }
        cur.skip_ws();
        if (cur.peek() == '}') {
            cur.consume('}');
            return true;
        }
        std::string pt_type;
        bool ind_digits = false;
        bool use_regex = true;
        while (true) {
            std::string k;
            if (!cur.parse_string(k, err)) return false;
            if (!cur.consume(':')) { err = "expected ':' in pre_tokenizer"; return false; }
            if (k == "type") {
                if (!cur.parse_string(pt_type, err)) return false;
            } else if (k == "individual_digits") {
                if (!cur.parse_bool(ind_digits, err)) return false;
            } else if (k == "use_regex") {
                if (!cur.parse_bool(use_regex, err)) return false;
            } else if (k == "pretokenizers") {
                if (!cur.consume('[')) { err = "expected '[' for pretokenizers"; return false; }
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (true) {
                        if (!self(self)) return false;
                        if (cur.consume(',')) continue;
                        if (cur.consume(']')) break;
                        err = "expected ',' or ']' in pretokenizers";
                        return false;
                    }
                }
            } else {
                if (!cur.skip_value(err)) return false;
            }
            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            err = "expected ',' or '}' in pre_tokenizer";
            return false;
        }
        if (pt_type == "Digits" && ind_digits) {
            split_individual_digits_ = true;
        } else if (pt_type == "ByteLevel") {
            use_gpt2_regex_ = use_regex;
        }
        return true;
    };

    cur.skip_ws();
    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key, err)) return false;
            if (!cur.consume(':')) { err = "expected ':' in root"; return false; }

            if (key == "added_tokens") {
                if (!cur.consume('[')) { err = "expected '[' for added_tokens"; return false; }
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (true) {
                        if (!cur.consume('{')) { err = "expected '{' in added_tokens"; return false; }
                        AddedToken at;
                        cur.skip_ws();
                        if (!cur.consume('}')) {
                            while (true) {
                                std::string ak;
                                if (!cur.parse_string(ak, err)) return false;
                                if (!cur.consume(':')) { err = "expected ':'"; return false; }
                                if (ak == "id") {
                                    std::int64_t v = 0;
                                    if (!cur.parse_int(v, err)) return false;
                                    if (v > kMaxTokenizerTokenId) {
                                        err = "added_tokens id out of range";
                                        return false;
                                    }
                                    at.id = static_cast<std::int32_t>(v);
                                } else if (ak == "content") {
                                    if (!cur.parse_string(at.content, err)) return false;
                                } else if (ak == "special") {
                                    if (!cur.parse_bool(at.special, err)) return false;
                                } else {
                                    if (!cur.skip_value(err)) return false;
                                }
                                if (cur.consume(',')) continue;
                                if (cur.consume('}')) break;
                                err = "expected ',' or '}' in added_token";
                                return false;
                            }
                        }
                        if (!at.content.empty()) {
                            if (at.content == "<|endoftext|>" || at.content == "</s>") {
                                eos_token_id_ = at.id;
                                bos_token_id_ = at.id;
                            }
                            added_tokens_.push_back(std::move(at));
                        }
                        if (cur.consume(',')) continue;
                        if (cur.consume(']')) break;
                        err = "expected ',' or ']' in added_tokens";
                        return false;
                    }
                }
            } else if (key == "pre_tokenizer") {
                if (!parse_pre_tokenizer(parse_pre_tokenizer)) return false;
            } else if (key == "model") {
                if (!cur.consume('{')) { err = "expected '{' for model"; return false; }
                cur.skip_ws();
                if (!cur.consume('}')) {
                    while (true) {
                        std::string mk;
                        if (!cur.parse_string(mk, err)) return false;
                        if (!cur.consume(':')) { err = "expected ':' in model"; return false; }
                        if (mk == "vocab") {
                            if (!cur.consume('{')) { err = "expected '{' for vocab"; return false; }
                            cur.skip_ws();
                            if (!cur.consume('}')) {
                                while (true) {
                                    std::string tok;
                                    std::int64_t id = 0;
                                    if (!cur.parse_string(tok, err)) return false;
                                    if (!cur.consume(':')) { err = "expected ':' in vocab"; return false; }
                                    if (!cur.parse_int(id, err)) return false;
                                    if (id > kMaxTokenizerTokenId) {
                                        err = "vocab token id out of range";
                                        return false;
                                    }
                                    if (id >= 0) {
                                        const auto uid = static_cast<std::size_t>(id);
                                        if (uid >= id_to_token_.size()) {
                                            id_to_token_.resize(uid + 1);
                                        }
                                        id_to_token_[uid] = tok;
                                        vocab_.emplace(std::move(tok), static_cast<std::int32_t>(id));
                                    }
                                    if (cur.consume(',')) continue;
                                    if (cur.consume('}')) break;
                                    err = "expected ',' or '}' in vocab";
                                    return false;
                                }
                            }
                        } else if (mk == "merges") {
                            if (!cur.consume('[')) { err = "expected '[' for merges"; return false; }
                            cur.skip_ws();
                            std::uint32_t rank = 0;
                            if (!cur.consume(']')) {
                                while (true) {
                                    cur.skip_ws();
                                    std::string a, b;
                                    if (cur.peek() == '[') {
                                        cur.consume('[');
                                        if (!cur.parse_string(a, err)) return false;
                                        if (!cur.consume(',')) { err = "expected ',' in merge pair"; return false; }
                                        if (!cur.parse_string(b, err)) return false;
                                        if (!cur.consume(']')) { err = "expected ']' in merge pair"; return false; }
                                    } else {
                                        std::string pair_str;
                                        if (!cur.parse_string(pair_str, err)) return false;
                                        const std::size_t sp = pair_str.find(' ');
                                        if (sp != std::string::npos) {
                                            a = pair_str.substr(0, sp);
                                            b = pair_str.substr(sp + 1);
                                        }
                                    }
                                    if (!a.empty() || !b.empty()) {
                                        std::string mkey;
                                        mkey.reserve(a.size() + 1 + b.size());
                                        mkey.append(a);
                                        mkey.push_back('\x01');
                                        mkey.append(b);
                                        merge_ranks_.emplace(std::move(mkey), rank++);
                                    }
                                    if (cur.consume(',')) continue;
                                    if (cur.consume(']')) break;
                                    err = "expected ',' or ']' in merges";
                                    return false;
                                }
                            }
                        } else {
                            if (!cur.skip_value(err)) return false;
                        }
                        if (cur.consume(',')) continue;
                        if (cur.consume('}')) break;
                        err = "expected ',' or '}' in model";
                        return false;
                    }
                }
            } else {
                if (!cur.skip_value(err)) return false;
            }

            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            err = "expected ',' or '}' in root";
            return false;
        }
    }

    for (const auto& at : added_tokens_) {
        if (at.id >= 0) {
            const auto uid = static_cast<std::size_t>(at.id);
            if (uid >= id_to_token_.size()) {
                id_to_token_.resize(uid + 1);
            }
            if (id_to_token_[uid].empty()) {
                id_to_token_[uid] = at.content;
            }
        }
    }
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& x, const AddedToken& y) {
                  return x.content.size() > y.content.size();
              });

    if (vocab_.empty()) {
        err = "tokenizer.json contained empty vocab";
        return false;
    }
    loaded_ = true;
    return true;
}

void BpeTokenizer::encode_piece_bpe(std::string_view piece, std::vector<std::int32_t>& out) const {
    if (piece.empty()) return;

    std::vector<std::string> syms;
    syms.reserve(piece.size());
    for (unsigned char ch : piece) {
        syms.push_back(byte_to_utf8_[ch]);
    }

    std::string key_buf;
    while (syms.size() > 1) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        std::size_t best_idx = std::string::npos;

        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
            key_buf.clear();
            key_buf.append(syms[i]);
            key_buf.push_back('\x01');
            key_buf.append(syms[i + 1]);
            auto it = merge_ranks_.find(key_buf);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) {
            break;
        }

        const std::string first = syms[best_idx];
        const std::string second = syms[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        std::size_t i = 0;
        while (i < syms.size()) {
            if (i + 1 < syms.size() && syms[i] == first && syms[i + 1] == second) {
                next.push_back(first + second);
                i += 2;
            } else {
                next.push_back(std::move(syms[i]));
                ++i;
            }
        }
        syms = std::move(next);
    }

    for (const auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) {
            out.push_back(it->second);
        }
    }
}

void BpeTokenizer::encode_segment(std::string_view seg, std::vector<std::int32_t>& out) const {
    if (seg.empty()) return;

    std::vector<std::string_view> digit_chunks;
    if (split_individual_digits_) {
        std::size_t start = 0;
        for (std::size_t i = 0; i < seg.size(); ++i) {
            if (seg[i] >= '0' && seg[i] <= '9') {
                if (i > start) {
                    digit_chunks.push_back(seg.substr(start, i - start));
                }
                digit_chunks.push_back(seg.substr(i, 1));
                start = i + 1;
            }
        }
        if (start < seg.size()) {
            digit_chunks.push_back(seg.substr(start));
        }
    } else {
        digit_chunks.push_back(seg);
    }

    for (std::string_view chunk : digit_chunks) {
        if (!use_gpt2_regex_) {
            encode_piece_bpe(chunk, out);
            continue;
        }
        std::size_t pos = 0;
        while (pos < chunk.size()) {
            if (chunk[pos] == '\'') {
                if (pos + 2 <= chunk.size() &&
                    (chunk[pos + 1] == 's' || chunk[pos + 1] == 't' ||
                     chunk[pos + 1] == 'm' || chunk[pos + 1] == 'd')) {
                    encode_piece_bpe(chunk.substr(pos, 2), out);
                    pos += 2;
                    continue;
                }
                if (pos + 3 <= chunk.size()) {
                    const std::string_view sub = chunk.substr(pos + 1, 2);
                    if (sub == "re" || sub == "ve" || sub == "ll") {
                        encode_piece_bpe(chunk.substr(pos, 3), out);
                        pos += 3;
                        continue;
                    }
                }
            }

            std::size_t p = pos;
            const bool starts_space = (chunk[p] == ' ');
            if (starts_space) {
                ++p;
            }
            if (p < chunk.size()) {
                std::size_t probe = p;
                const std::uint32_t cp = decode_utf8(chunk, probe);
                if (is_unicode_letter(cp)) {
                    while (probe < chunk.size()) {
                        std::size_t next_p = probe;
                        const std::uint32_t c2 = decode_utf8(chunk, next_p);
                        if (!is_unicode_letter(c2)) break;
                        probe = next_p;
                    }
                    encode_piece_bpe(chunk.substr(pos, probe - pos), out);
                    pos = probe;
                    continue;
                }
                if (is_unicode_digit(cp)) {
                    while (probe < chunk.size()) {
                        std::size_t next_p = probe;
                        const std::uint32_t c2 = decode_utf8(chunk, next_p);
                        if (!is_unicode_digit(c2)) break;
                        probe = next_p;
                    }
                    encode_piece_bpe(chunk.substr(pos, probe - pos), out);
                    pos = probe;
                    continue;
                }
                if (!is_unicode_space(cp)) {
                    while (probe < chunk.size()) {
                        std::size_t next_p = probe;
                        const std::uint32_t c2 = decode_utf8(chunk, next_p);
                        if (is_unicode_space(c2) || is_unicode_letter(c2) || is_unicode_digit(c2)) {
                            break;
                        }
                        probe = next_p;
                    }
                    encode_piece_bpe(chunk.substr(pos, probe - pos), out);
                    pos = probe;
                    continue;
                }
            }

            std::size_t ws_end = pos;
            std::size_t last_ws_start = pos;
            while (ws_end < chunk.size()) {
                std::size_t next_p = ws_end;
                const std::uint32_t c2 = decode_utf8(chunk, next_p);
                if (!is_unicode_space(c2)) break;
                last_ws_start = ws_end;
                ws_end = next_p;
            }
            if (ws_end > pos) {
                if (ws_end < chunk.size() && last_ws_start > pos) {
                    encode_piece_bpe(chunk.substr(pos, last_ws_start - pos), out);
                    pos = last_ws_start;
                } else {
                    encode_piece_bpe(chunk.substr(pos, ws_end - pos), out);
                    pos = ws_end;
                }
                continue;
            }

            encode_piece_bpe(chunk.substr(pos, 1), out);
            ++pos;
        }
    }
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::int32_t> out;
    if (!loaded_ || text.empty()) {
        return out;
    }

    std::size_t pos = 0;
    std::size_t seg_start = 0;
    while (pos < text.size()) {
        bool matched_added = false;
        for (const auto& at : added_tokens_) {
            if (pos + at.content.size() <= text.size() &&
                text.substr(pos, at.content.size()) == at.content) {
                if (pos > seg_start) {
                    encode_segment(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(at.id);
                pos += at.content.size();
                seg_start = pos;
                matched_added = true;
                break;
            }
        }
        if (!matched_added) {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

std::string BpeTokenizer::decode_token(std::int32_t token_id) const {
    if (!loaded_ || token_id < 0 || static_cast<std::size_t>(token_id) >= id_to_token_.size()) {
        return {};
    }
    const std::string& raw = id_to_token_[static_cast<std::size_t>(token_id)];
    for (const auto& at : added_tokens_) {
        if (at.id == token_id) {
            return at.content;
        }
    }
    std::string out;
    out.reserve(raw.size());
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const std::uint32_t cp = decode_utf8(raw, pos);
        auto it = unicode_to_byte_.find(cp);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += encode_utf8(cp);
        }
    }
    return out;
}

std::string BpeTokenizer::decode(const std::vector<std::int32_t>& tokens) const {
    std::string out;
    for (std::int32_t tok : tokens) {
        out += decode_token(tok);
    }
    return out;
}

}  // namespace infer
