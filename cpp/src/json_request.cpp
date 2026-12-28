#include "infer/http_parser.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

namespace infer {

namespace {

// Strict RFC 8259 recursive-descent validator with bounded depth.
class JsonParser {
public:
    JsonParser(std::string_view s, std::size_t max_depth) : s_(s), max_depth_(max_depth) {}

    bool parse_document() {
        skip_ws();
        if (!parse_value(0)) return false;
        skip_ws();
        if (pos_ != s_.size()) return fail("trailing characters after JSON value");
        return true;
    }

    const std::string& error() const { return error_; }
    bool too_deep() const { return too_deep_; }

protected:
    bool fail(const char* msg) {
        if (error_.empty()) error_ = msg;
        return false;
    }

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(std::uint32_t& out) {
        if (pos_ + 4 > s_.size()) return fail("truncated \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return fail("invalid \\u escape");
        }
        return true;
    }

    bool parse_string(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected string");
        ++pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("unescaped control character in string");
            if (c != '\\') {
                if (out) out->push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) return fail("truncated escape");
            const char e = s_[pos_++];
            switch (e) {
                case '"': if (out) out->push_back('"'); break;
                case '\\': if (out) out->push_back('\\'); break;
                case '/': if (out) out->push_back('/'); break;
                case 'b': if (out) out->push_back('\b'); break;
                case 'f': if (out) out->push_back('\f'); break;
                case 'n': if (out) out->push_back('\n'); break;
                case 'r': if (out) out->push_back('\r'); break;
                case 't': if (out) out->push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            std::uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                cp = 0xFFFD;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    if (out) append_utf8(*out, cp);
                    break;
                }
                default:
                    return fail("invalid escape");
            }
        }
        return fail("unterminated string");
    }

    // Parses a JSON number and extracts its finite double value.
    bool parse_number_double(double& out_val, bool& is_finite_ok) {
        const std::size_t start = pos_;
        if (!parse_number(nullptr, nullptr)) return false;
        const std::string num_str(s_.substr(start, pos_ - start));
        char* endptr = nullptr;
        const double v = std::strtod(num_str.c_str(), &endptr);
        is_finite_ok = (endptr == num_str.c_str() + num_str.size()) && std::isfinite(v);
        out_val = v;
        return true;
    }

    // Parses a number; records whether it is a non-negative integer and its value.
    bool parse_number(bool* is_uint, std::uint64_t* uint_val) {
        const std::size_t start = pos_;
        bool negative = false;
        if (pos_ < s_.size() && s_[pos_] == '-') {
            negative = true;
            ++pos_;
        }
        if (pos_ >= s_.size()) return fail("truncated number");
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        } else {
            return fail("invalid number");
        }
        bool integral = true;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            integral = false;
            ++pos_;
            if (pos_ >= s_.size() || !is_digit(s_[pos_])) return fail("invalid fraction");
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            integral = false;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !is_digit(s_[pos_])) return fail("invalid exponent");
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        if (is_uint) {
            *is_uint = integral && !negative;
            if (*is_uint && uint_val) {
                std::uint64_t v = 0;
                for (std::size_t i = start; i < pos_; ++i) {
                    const std::uint64_t d = static_cast<std::uint64_t>(s_[i] - '0');
                    if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
                        v = std::numeric_limits<std::uint64_t>::max();
                        break;
                    }
                    v = v * 10 + d;
                }
                *uint_val = v;
            }
        }
        return true;
    }

    bool literal(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) == lit) {
            pos_ += lit.size();
            return true;
        }
        return fail("invalid literal");
    }

    virtual bool parse_value(std::size_t depth) {
        if (pos_ >= s_.size()) return fail("unexpected end of input");
        const char c = s_[pos_];
        switch (c) {
            case '{': return parse_object(depth + 1);
            case '[': return parse_array(depth + 1);
            case '"': return parse_string(nullptr);
            case 't': return literal("true");
            case 'f': return literal("false");
            case 'n': return literal("null");
            default:
                if (c == '-' || is_digit(c)) return parse_number(nullptr, nullptr);
                return fail("unexpected character");
        }
    }

    bool check_depth(std::size_t depth) {
        if (depth > max_depth_) {
            too_deep_ = true;
            return fail("JSON nesting too deep");
        }
        return true;
    }

    virtual bool parse_object(std::size_t depth) {
        if (!check_depth(depth)) return false;
        ++pos_;  // '{'
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (!parse_string(nullptr)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':'");
            ++pos_;
            skip_ws();
            if (!parse_value(depth)) return false;
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated object");
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }

    bool parse_array(std::size_t depth) {
        if (!check_depth(depth)) return false;
        ++pos_;  // '['
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (!parse_value(depth)) return false;
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated array");
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }

    std::string_view s_;
    std::size_t pos_ = 0;
    std::size_t max_depth_;
    std::string error_;
    bool too_deep_ = false;
};

class CompletionParser final : public JsonParser {
public:
    CompletionParser(std::string_view s, std::size_t max_depth, CompletionRequestJson& out)
        : JsonParser(s, max_depth), out_(out) {}

    bool parse_top_object() {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '{') return fail("top-level value must be an object");
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
        } else {
            for (;;) {
                skip_ws();
                std::string key;
                if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected string key");
                if (!parse_string(&key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':'");
                ++pos_;
                skip_ws();
                if (key == "prompt") {
                    out_.has_prompt = true;
                    out_.prompt.clear();
                    if (pos_ < s_.size() && s_[pos_] == '"') {
                        out_.prompt_is_string = true;
                        if (!parse_string(&out_.prompt)) return false;
                    } else {
                        out_.prompt.clear();
                        if (!parse_value(1)) return false;  // non-string prompt: ignored
                    }
                } else if (key == "max_tokens") {
                    out_.has_max_tokens = true;
                    out_.max_tokens_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        bool is_uint = false;
                        std::uint64_t v = 0;
                        if (!parse_number(&is_uint, &v)) return false;
                        out_.max_tokens_valid = is_uint;
                        out_.max_tokens = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "stream") {
                    out_.has_stream = true;
                    if (s_.substr(pos_, 4) == "true") {
                        out_.stream = true;
                        pos_ += 4;
                    } else if (s_.substr(pos_, 5) == "false") {
                        out_.stream = false;
                        pos_ += 5;
                    } else {
                        out_.stream = false;
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "temperature") {
                    out_.has_temperature = true;
                    out_.temperature_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        double v = 0.0;
                        bool ok = false;
                        if (!parse_number_double(v, ok)) return false;
                        out_.temperature_valid = ok && v >= 0.0;
                        out_.temperature = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "top_k") {
                    out_.has_top_k = true;
                    out_.top_k_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        bool is_uint = false;
                        std::uint64_t v = 0;
                        if (!parse_number(&is_uint, &v)) return false;
                        out_.top_k_valid = is_uint && v <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
                        out_.top_k = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "top_p") {
                    out_.has_top_p = true;
                    out_.top_p_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        double v = 1.0;
                        bool ok = false;
                        if (!parse_number_double(v, ok)) return false;
                        out_.top_p_valid = ok && v > 0.0 && v <= 1.0;
                        out_.top_p = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "repetition_penalty") {
                    out_.has_repetition_penalty = true;
                    out_.repetition_penalty_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        double v = 1.0;
                        bool ok = false;
                        if (!parse_number_double(v, ok)) return false;
                        out_.repetition_penalty_valid = ok && v > 0.0;
                        out_.repetition_penalty = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "seed") {
                    out_.has_seed = true;
                    out_.seed_valid = false;
                    if (pos_ < s_.size() && (s_[pos_] == '-' || is_digit(s_[pos_]))) {
                        bool is_uint = false;
                        std::uint64_t v = 0;
                        if (!parse_number(&is_uint, &v)) return false;
                        out_.seed_valid = is_uint;
                        out_.seed = v;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else if (key == "stop") {
                    out_.has_stop = true;
                    out_.stop_valid = false;
                    out_.stop_sequences.clear();
                    if (pos_ < s_.size() && s_[pos_] == '"') {
                        std::string item;
                        if (!parse_string(&item)) return false;
                        if (!item.empty() && item.size() <= 256) {
                            out_.stop_sequences.push_back(std::move(item));
                            out_.stop_valid = true;
                        }
                    } else if (pos_ < s_.size() && s_[pos_] == '[') {
                        ++pos_;
                        skip_ws();
                        bool all_ok = true;
                        if (pos_ < s_.size() && s_[pos_] == ']') {
                            ++pos_;
                        } else {
                            for (;;) {
                                skip_ws();
                                if (pos_ < s_.size() && s_[pos_] == '"') {
                                    std::string item;
                                    if (!parse_string(&item)) return false;
                                    if (item.empty() || item.size() > 256 || out_.stop_sequences.size() >= 16) {
                                        all_ok = false;
                                    } else {
                                        out_.stop_sequences.push_back(std::move(item));
                                    }
                                } else {
                                    all_ok = false;
                                    if (!parse_value(2)) return false;
                                }
                                skip_ws();
                                if (pos_ >= s_.size()) return fail("unterminated stop array");
                                if (s_[pos_] == ',') {
                                    ++pos_;
                                    continue;
                                }
                                if (s_[pos_] == ']') {
                                    ++pos_;
                                    break;
                                }
                                return fail("expected ',' or ']' in stop array");
                            }
                        }
                        out_.stop_valid = all_ok;
                    } else {
                        if (!parse_value(1)) return false;
                    }
                } else {
                    if (!parse_value(1)) return false;
                }
                skip_ws();
                if (pos_ >= s_.size()) return fail("unterminated object");
                if (s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (s_[pos_] == '}') {
                    ++pos_;
                    break;
                }
                return fail("expected ',' or '}'");
            }
        }
        skip_ws();
        if (pos_ != s_.size()) return fail("trailing characters after JSON value");
        return true;
    }

private:
    CompletionRequestJson& out_;
};

}  // namespace

CompletionRequestJson parse_completion_json(std::string_view body, std::size_t max_depth) {
    CompletionRequestJson out;
    CompletionParser p(body, max_depth, out);
    out.valid = p.parse_top_object();
    out.too_deep = p.too_deep();
    out.error = p.error();
    return out;
}

bool json_is_valid(std::string_view body, std::size_t max_depth) {
    JsonParser p(body, max_depth);
    return p.parse_document();
}

}  // namespace infer
