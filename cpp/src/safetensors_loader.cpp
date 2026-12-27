#include "infer/model_loader.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace infer {

namespace {

inline bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

class SafetensorsJsonParser {
public:
    SafetensorsJsonParser(std::string_view src, const SafetensorsLimits& limits) noexcept
        : src_(src), limits_(limits) {}

    bool parse_root(std::unordered_map<std::string, std::string>& metadata,
                    std::vector<SafetensorsTensorInfo>& tensors,
                    std::unordered_map<std::string, std::size_t>& tensor_index,
                    std::string& err) {
        skip_ws();
        if (!consume('{')) {
            err = "safetensors header must be a JSON object";
            return false;
        }
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            skip_ws();
            if (pos_ != src_.size()) {
                err = "trailing data in safetensors JSON header";
                return false;
            }
            return true;
        }

        bool seen_metadata = false;
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) {
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' after key in safetensors header";
                return false;
            }
            skip_ws();

            if (key == "__metadata__") {
                if (seen_metadata) {
                    err = "duplicate __metadata__ key in safetensors header";
                    return false;
                }
                seen_metadata = true;
                if (!parse_metadata_object(metadata, err)) {
                    return false;
                }
            } else {
                if (key.empty()) {
                    err = "empty tensor name in safetensors header";
                    return false;
                }
                if (tensors.size() >= limits_.max_tensors) {
                    err = "safetensors tensor count exceeds limit";
                    return false;
                }
                if (tensor_index.find(key) != tensor_index.end()) {
                    err = "duplicate tensor name in safetensors header";
                    return false;
                }
                SafetensorsTensorInfo info;
                info.name = key;
                if (!parse_tensor_object(info, err)) {
                    return false;
                }
                tensor_index.emplace(info.name, tensors.size());
                tensors.push_back(std::move(info));
            }

            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                break;
            }
            err = "expected ',' or '}' in safetensors header object";
            return false;
        }

        skip_ws();
        if (pos_ != src_.size()) {
            err = "trailing data after safetensors JSON header";
            return false;
        }
        return true;
    }

private:
    char peek() const noexcept { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }

    bool consume(char ch) noexcept {
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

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

    bool parse_hex4(std::uint32_t& out) noexcept {
        if (src_.size() - pos_ < 4) {
            return false;
        }
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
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
    }

    bool parse_string(std::string& out, std::string& err) {
        if (!consume('"')) {
            err = "expected JSON string";
            return false;
        }
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(src_[pos_++]);
            if (uc == '"') {
                return true;
            }
            if (uc < 0x20U) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (uc == '\\') {
                if (pos_ >= src_.size()) {
                    err = "unterminated escape in JSON string";
                    return false;
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            err = "invalid \\u escape in JSON string";
                            return false;
                        }
                        if (cp >= 0xD800U && cp <= 0xDBFFU) {
                            if (src_.size() - pos_ < 2 || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                                err = "lone high surrogate in JSON string";
                                return false;
                            }
                            pos_ += 2;
                            std::uint32_t low = 0;
                            if (!parse_hex4(low) || low < 0xDC00U || low > 0xDFFFU) {
                                err = "invalid low surrogate in JSON string";
                                return false;
                            }
                            cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                        } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                            err = "lone low surrogate in JSON string";
                            return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid escape character in JSON string";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_uint64(std::uint64_t& out, std::string& err) {
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            err = "expected unsigned integer in JSON";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                err = "leading zero in JSON integer";
                return false;
            }
            if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) {
                err = "floating-point number where integer required";
                return false;
            }
            out = 0;
            return true;
        }
        std::uint64_t val = 0;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const std::uint64_t digit = static_cast<std::uint64_t>(src_[pos_++] - '0');
            if (val > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
                err = "uint64 overflow in safetensors JSON";
                return false;
            }
            val = val * 10ULL + digit;
        }
        if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) {
            err = "floating-point number where integer required in safetensors JSON";
            return false;
        }
        out = val;
        return true;
    }

    bool parse_metadata_object(std::unordered_map<std::string, std::string>& meta, std::string& err) {
        if (!consume('{')) {
            err = "__metadata__ must be a JSON object";
            return false;
        }
        skip_ws();
        if (consume('}')) {
            return true;
        }
        while (true) {
            skip_ws();
            std::string k;
            if (!parse_string(k, err)) {
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' in __metadata__";
                return false;
            }
            skip_ws();
            std::string v;
            if (!parse_string(v, err)) {
                err = "__metadata__ values must be strings";
                return false;
            }
            if (!meta.emplace(std::move(k), std::move(v)).second) {
                err = "duplicate key in __metadata__";
                return false;
            }
            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                return true;
            }
            err = "expected ',' or '}' in __metadata__";
            return false;
        }
    }

    static bool parse_dtype(std::string_view s, SafetensorsDtype& out) noexcept {
        if (s == "BOOL")    { out = SafetensorsDtype::BOOL; return true; }
        if (s == "U8")      { out = SafetensorsDtype::U8; return true; }
        if (s == "I8")      { out = SafetensorsDtype::I8; return true; }
        if (s == "F8_E5M2") { out = SafetensorsDtype::F8_E5M2; return true; }
        if (s == "F8_E4M3") { out = SafetensorsDtype::F8_E4M3; return true; }
        if (s == "I16")     { out = SafetensorsDtype::I16; return true; }
        if (s == "U16")     { out = SafetensorsDtype::U16; return true; }
        if (s == "F16")     { out = SafetensorsDtype::F16; return true; }
        if (s == "BF16")    { out = SafetensorsDtype::BF16; return true; }
        if (s == "I32")     { out = SafetensorsDtype::I32; return true; }
        if (s == "U32")     { out = SafetensorsDtype::U32; return true; }
        if (s == "F32")     { out = SafetensorsDtype::F32; return true; }
        if (s == "I64")     { out = SafetensorsDtype::I64; return true; }
        if (s == "U64")     { out = SafetensorsDtype::U64; return true; }
        if (s == "F64")     { out = SafetensorsDtype::F64; return true; }
        return false;
    }

    bool parse_tensor_object(SafetensorsTensorInfo& info, std::string& err) {
        if (!consume('{')) {
            err = "tensor entry must be a JSON object";
            return false;
        }
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;

        skip_ws();
        if (consume('}')) {
            err = "empty tensor object in safetensors header";
            return false;
        }
        while (true) {
            skip_ws();
            std::string field;
            if (!parse_string(field, err)) {
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' in tensor object";
                return false;
            }
            skip_ws();

            if (field == "dtype") {
                if (has_dtype) { err = "duplicate dtype field"; return false; }
                std::string dt_str;
                if (!parse_string(dt_str, err)) return false;
                if (!parse_dtype(dt_str, info.dtype)) {
                    err = "unknown safetensors dtype: " + dt_str;
                    return false;
                }
                has_dtype = true;
            } else if (field == "shape") {
                if (has_shape) { err = "duplicate shape field"; return false; }
                if (!consume('[')) { err = "shape must be a JSON array"; return false; }
                skip_ws();
                if (!consume(']')) {
                    while (true) {
                        skip_ws();
                        if (info.shape.size() >= limits_.max_dims) {
                            err = "tensor rank exceeds max_dims";
                            return false;
                        }
                        std::uint64_t dim = 0;
                        if (!parse_uint64(dim, err)) return false;
                        info.shape.push_back(dim);
                        skip_ws();
                        if (consume(',')) continue;
                        if (consume(']')) break;
                        err = "expected ',' or ']' in shape";
                        return false;
                    }
                }
                has_shape = true;
            } else if (field == "data_offsets") {
                if (has_offsets) { err = "duplicate data_offsets field"; return false; }
                if (!consume('[')) { err = "data_offsets must be a 2-element JSON array"; return false; }
                skip_ws();
                if (!parse_uint64(info.data_begin, err)) return false;
                skip_ws();
                if (!consume(',')) { err = "data_offsets requires 2 elements"; return false; }
                skip_ws();
                if (!parse_uint64(info.data_end, err)) return false;
                skip_ws();
                if (!consume(']')) { err = "data_offsets must have exactly 2 elements"; return false; }
                has_offsets = true;
            } else {
                err = "unexpected field in safetensors tensor object: " + field;
                return false;
            }

            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                break;
            }
            err = "expected ',' or '}' in tensor object";
            return false;
        }

        if (!has_dtype || !has_shape || !has_offsets) {
            err = "tensor object missing required dtype/shape/data_offsets";
            return false;
        }
        return true;
    }

    std::string_view src_;
    SafetensorsLimits limits_;
    std::size_t pos_ = 0;
};

}  // namespace

std::size_t safetensors_dtype_size(SafetensorsDtype dt) noexcept {
    switch (dt) {
        case SafetensorsDtype::BOOL:
        case SafetensorsDtype::U8:
        case SafetensorsDtype::I8:
        case SafetensorsDtype::F8_E5M2:
        case SafetensorsDtype::F8_E4M3: return 1;
        case SafetensorsDtype::I16:
        case SafetensorsDtype::U16:
        case SafetensorsDtype::F16:
        case SafetensorsDtype::BF16:    return 2;
        case SafetensorsDtype::I32:
        case SafetensorsDtype::U32:
        case SafetensorsDtype::F32:     return 4;
        case SafetensorsDtype::I64:
        case SafetensorsDtype::U64:
        case SafetensorsDtype::F64:     return 8;
    }
    return 0;
}

bool SafetensorsFile::open(const std::string& path,
                           SafetensorsFile& out,
                           std::string& err,
                           const SafetensorsLimits& limits) {
    MmapFile mf;
    if (!MmapFile::open(path, mf, err)) {
        return false;
    }
    SafetensorsFile parsed;
    if (!parse(mf.bytes(), parsed, err, limits)) {
        return false;
    }
    parsed.mmap_ = std::move(mf);
    parsed.view_ = parsed.mmap_.bytes();
    out = std::move(parsed);
    return true;
}

bool SafetensorsFile::parse(std::span<const std::uint8_t> buf,
                            SafetensorsFile& out,
                            std::string& err,
                            const SafetensorsLimits& limits) {
    out = SafetensorsFile{};
    out.view_ = buf;

    if (buf.size() < 8) {
        err = "safetensors file too small for 8-byte header length";
        return false;
    }

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, buf.data(), sizeof(header_len));
    if (header_len == 0) {
        err = "safetensors header length cannot be 0";
        return false;
    }
    if (header_len > limits.max_header_bytes) {
        err = "safetensors header length exceeds limit";
        return false;
    }
    if (header_len > buf.size() - 8ULL) {
        err = "safetensors header length exceeds file size";
        return false;
    }
    out.header_size_ = header_len;

    const std::string_view json_sv(reinterpret_cast<const char*>(buf.data() + 8),
                                   static_cast<std::size_t>(header_len));
    SafetensorsJsonParser parser(json_sv, limits);
    if (!parser.parse_root(out.metadata_, out.tensors_, out.tensor_index_, err)) {
        return false;
    }

    const std::uint64_t data_base = 8ULL + header_len;
    const std::uint64_t data_avail = static_cast<std::uint64_t>(buf.size()) - data_base;

    struct Interval {
        std::uint64_t begin;
        std::uint64_t end;
    };
    std::vector<Interval> intervals;
    intervals.reserve(out.tensors_.size());

    for (auto& t : out.tensors_) {
        std::uint64_t elems = 1;
        for (std::uint64_t d : t.shape) {
            if (!checked_mul_u64(elems, d, elems)) {
                err = "safetensors tensor element count overflow";
                return false;
            }
        }
        const std::uint64_t elem_bytes = static_cast<std::uint64_t>(safetensors_dtype_size(t.dtype));
        std::uint64_t expected_bytes = 0;
        if (!checked_mul_u64(elems, elem_bytes, expected_bytes)) {
            err = "safetensors tensor byte size overflow";
            return false;
        }
        if (t.data_begin > t.data_end) {
            err = "safetensors tensor data_offsets begin > end";
            return false;
        }
        if (t.data_end - t.data_begin != expected_bytes) {
            err = "safetensors tensor data_offsets size mismatch with shape * dtype";
            return false;
        }
        if (elem_bytes > 1 && (t.data_begin % elem_bytes) != 0) {
            err = "safetensors tensor data_begin misaligned for dtype";
            return false;
        }
        if (t.data_end > data_avail) {
            err = "safetensors tensor data extends past end of file";
            return false;
        }
        t.num_elements = elems;
        if (t.data_begin < t.data_end) {
            intervals.push_back({t.data_begin, t.data_end});
        }
    }

    std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    for (std::size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].begin < intervals[i - 1].end) {
            err = "overlapping safetensors tensors detected";
            return false;
        }
    }

    return true;
}

const SafetensorsTensorInfo* SafetensorsFile::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

std::span<const std::uint8_t> SafetensorsFile::tensor_data(std::string_view name) const noexcept {
    const auto* t = find_tensor(name);
    if (!t) {
        return {};
    }
    const std::size_t abs_begin = static_cast<std::size_t>(tensor_data_offset() + t->data_begin);
    const std::size_t sz = static_cast<std::size_t>(t->byte_size());
    if (abs_begin > view_.size() || sz > view_.size() - abs_begin) {
        return {};
    }
    return view_.subspan(abs_begin, sz);
}

}  // namespace infer
