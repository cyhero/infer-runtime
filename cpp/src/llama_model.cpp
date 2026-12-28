#include "infer/llama_model.hpp"
#include "infer/op_profile.hpp"
#include "infer/model_loader.hpp"

#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

namespace infer {

namespace {

inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    std::uint32_t exp = (h >> 10) & 0x1FU;
    std::uint32_t mant = h & 0x03FFU;
    std::uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFU;
            u = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

bool extract_json_number(const std::string& src, const std::string& key, double& out) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = src.find(pat);
    if (pos == std::string::npos) return false;
    pos = src.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) {
        ++pos;
    }
    if (pos >= src.size()) return false;
    char* endptr = nullptr;
    const double val = std::strtod(src.c_str() + pos, &endptr);
    if (endptr == src.c_str() + pos) return false;
    out = val;
    return true;
}

bool extract_json_bool_field(const std::string& src, const std::string& key, bool& out) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = src.find(pat);
    if (pos == std::string::npos) return false;
    pos = src.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) {
        ++pos;
    }
    if (src.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (src.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool extract_json_str_field(const std::string& src, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = src.find(pat);
    if (pos == std::string::npos) return false;
    pos = src.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = src.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    ++pos;
    std::size_t end = src.find('"', pos);
    if (end == std::string::npos) return false;
    out = src.substr(pos, end - pos);
    return true;
}


// Strict structural validation of a JSON document (RFC 8259 grammar), used to
// reject malformed config.json files before field extraction. Bounds nesting.
class JsonSyntaxChecker {
public:
    explicit JsonSyntaxChecker(const std::string& src) : s_(src) {}
    bool check(std::string& err) {
        skip_ws();
        if (!value(err, 0)) return false;
        skip_ws();
        if (pos_ != s_.size()) { err = "trailing characters after JSON document"; return false; }
        return true;
    }
private:
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    bool literal(const char* lit) {
        const std::size_t n = std::strlen(lit);
        if (s_.compare(pos_, n, lit) == 0) { pos_ += n; return true; }
        return false;
    }
    bool string_(std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected JSON string"; return false; }
        ++pos_;
        while (pos_ < s_.size()) {
            const auto c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) { err = "unescaped control character in JSON string"; return false; }
            if (c == '\\') {
                if (pos_ >= s_.size()) break;
                const char e = s_[pos_++];
                if (e == 'u') {
                    for (int k = 0; k < 4; ++k) {
                        if (pos_ >= s_.size() || !std::isxdigit(static_cast<unsigned char>(s_[pos_]))) {
                            err = "invalid \\u escape in JSON string";
                            return false;
                        }
                        ++pos_;
                    }
                } else if (std::strchr("\"\\/bfnrt", e) == nullptr || e == '\0') {
                    err = "invalid escape in JSON string";
                    return false;
                }
            }
        }
        err = "unterminated JSON string";
        return false;
    }
    bool number(std::string& err) {
        const std::size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) { err = "invalid JSON number"; return false; }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) { err = "invalid JSON number"; return false; }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) { err = "invalid JSON number"; return false; }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        (void)start;
        return true;
    }
    bool value(std::string& err, int depth) {
        if (depth > 128) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected end of JSON"; return false; }
        const char c = s_[pos_];
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                if (!string_(err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':' in JSON object"; return false; }
                ++pos_;
                if (!value(err, depth + 1)) return false;
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                err = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                if (!value(err, depth + 1)) return false;
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                err = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == '"') return string_(err);
        if (c == 't') { if (literal("true")) return true; err = "invalid JSON literal"; return false; }
        if (c == 'f') { if (literal("false")) return true; err = "invalid JSON literal"; return false; }
        if (c == 'n') { if (literal("null")) return true; err = "invalid JSON literal"; return false; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return number(err);
        err = "unexpected character in JSON";
        return false;
    }
    const std::string& s_;
    std::size_t pos_ = 0;
};

bool check_tensor_shape(const SafetensorsFile& sf,
                        const std::string& name,
                        const std::vector<std::uint64_t>& expected,
                        std::string& err) {
    const SafetensorsTensorInfo* info = sf.find_tensor(name);
    if (!info) {
        err = "missing tensor in safetensors: " + name;
        return false;
    }
    if (info->shape != expected) {
        auto fmt = [](const std::vector<std::uint64_t>& v) {
            std::string o = "[";
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (i) o += ", ";
                o += std::to_string(v[i]);
            }
            return o + "]";
        };
        err = "tensor shape mismatch for " + name + ": got " + fmt(info->shape) + ", expected " + fmt(expected);
        return false;
    }
    return true;
}

// Reads an integer config field. Returns 0 = absent, 1 = ok, -1 = present but invalid.
int extract_config_int(const std::string& src, const std::string& key, double& out) {
    if (!extract_json_number(src, key, out)) {
        // Distinguish absent from present-but-non-numeric (e.g. string / null / true).
        const std::string pat = "\"" + key + "\"";
        return src.find(pat) == std::string::npos ? 0 : -1;
    }
    if (!std::isfinite(out) || out != std::floor(out)) return -1;
    return 1;
}

bool load_tensor_f32(const SafetensorsFile& sf,
                     const std::string& name,
                     std::size_t expected_elems,
                     std::vector<float>& out,
                     std::string& err) {
    const SafetensorsTensorInfo* info = sf.find_tensor(name);
    if (!info) {
        err = "missing tensor in safetensors: " + name;
        return false;
    }
    if (info->num_elements != expected_elems) {
        err = "tensor shape mismatch for " + name + ": got " +
              std::to_string(info->num_elements) + ", expected " +
              std::to_string(expected_elems);
        return false;
    }
    const auto bytes = sf.tensor_data(name);
    out.resize(expected_elems);
    if (info->dtype == SafetensorsDtype::F32) {
        std::memcpy(out.data(), bytes.data(), expected_elems * sizeof(float));
        return true;
    }
    if (info->dtype == SafetensorsDtype::BF16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0; i < expected_elems; ++i) {
            out[i] = bf16_to_f32(src[i]);
        }
        return true;
    }
    if (info->dtype == SafetensorsDtype::F16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0; i < expected_elems; ++i) {
            out[i] = fp16_to_f32(src[i]);
        }
        return true;
    }
    err = "unsupported tensor dtype for " + name;
    return false;
}

void rms_norm_row(const float* x, const float* weight, float* out, std::size_t d, float eps) noexcept {
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(d) + static_cast<double>(eps)));
    for (std::size_t i = 0; i < d; ++i) {
        out[i] = x[i] * inv * weight[i];
    }
}

}  // namespace

struct LlamaModel::WorkerPool {
    explicit WorkerPool(std::size_t num_threads) : num_threads_(std::max<std::size_t>(1, num_threads)) {
        if (num_threads_ <= 1) return;
        workers_.reserve(num_threads_ - 1);
        for (std::size_t t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    // Runs fn(tid, active_threads) on up to num_threads_ threads (including caller as tid 0).
    template <typename Fn>
    void parallel_run(std::size_t max_tasks, Fn&& fn) {
        const std::size_t active = std::min(num_threads_, max_tasks);
        if (active <= 1) {
            fn(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = [&](std::size_t tid) { fn(tid, active); };
            active_workers_ = active - 1;
            remaining_ = active - 1;
            ++generation_;
        }
        cv_start_.notify_all();
        fn(0, active);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return remaining_ == 0; });
    }

private:
    void worker_loop(std::size_t tid) {
        std::uint64_t seen_gen = 0;
        while (true) {
            std::function<void(std::size_t)> fn;
            bool should_run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_gen] { return generation_ != seen_gen; });
                seen_gen = generation_;
                if (stop_) return;
                if (tid <= active_workers_) {
                    fn = task_fn_;
                    should_run = true;
                }
            }
            if (should_run) {
                fn(tid);
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::size_t num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::uint64_t generation_ = 0;
    std::size_t active_workers_ = 0;
    std::size_t remaining_ = 0;
    bool stop_ = false;
    std::function<void(std::size_t)> task_fn_;
};

LlamaModel::LlamaModel() = default;
LlamaModel::~LlamaModel() = default;

bool LlamaModel::load_from_dir(const std::string& model_dir,
                               ModelQuantMode quant_mode,
                               std::size_t num_threads,
                               std::string& err) {
    loaded_ = false;
    quant_mode_ = quant_mode;
    num_threads_ = std::max<std::size_t>(1, num_threads);

    // 1. Parse config.json
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path, std::ios::binary);
    if (!ifs) {
        err = "cannot open model config: " + cfg_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string cfg_json = oss.str();

    {
        std::string jerr;
        JsonSyntaxChecker checker(cfg_json);
        std::size_t first = cfg_json.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || cfg_json[first] != '{') {
            err = "config.json root must be a JSON object";
            return false;
        }
        if (!checker.check(jerr)) {
            err = "config.json is not valid JSON: " + jerr;
            return false;
        }
    }

    double dval = 0.0;
    auto require_int = [&](const char* key, double lo, double hi, std::size_t& dst) -> bool {
        const int rc = extract_config_int(cfg_json, key, dval);
        if (rc == 0) {
            err = std::string("config.json missing ") + key;
            return false;
        }
        if (rc < 0 || dval < lo || dval > hi) {
            err = std::string("config.json invalid ") + key + " (expected integer in range)";
            return false;
        }
        dst = static_cast<std::size_t>(dval);
        return true;
    };
    auto optional_int = [&](const char* key, double lo, double hi, std::size_t& dst, bool& present) -> bool {
        present = false;
        const std::string pat = std::string("\"") + key + "\"";
        if (cfg_json.find(pat) == std::string::npos) return true;
        const int rc = extract_config_int(cfg_json, key, dval);
        if (rc < 0 || dval < lo || dval > hi) {
            err = std::string("config.json invalid ") + key + " (expected integer in range)";
            return false;
        }
        dst = static_cast<std::size_t>(dval);
        present = true;
        return true;
    };
    // Upper bounds keep malformed configs from triggering enormous allocations.
    constexpr double kMaxVocab = 4.0 * 1024 * 1024;
    constexpr double kMaxHidden = 65536;
    constexpr double kMaxLayers = 1024;
    constexpr double kMaxPositions = 1 << 20;
    if (!require_int("vocab_size", 1, kMaxVocab, cfg_.vocab_size)) return false;
    if (!require_int("hidden_size", 1, kMaxHidden, cfg_.hidden_size)) return false;
    if (!require_int("intermediate_size", 1, kMaxHidden * 16, cfg_.intermediate_size)) return false;
    if (!require_int("num_hidden_layers", 1, kMaxLayers, cfg_.num_hidden_layers)) return false;
    if (!require_int("num_attention_heads", 1, 4096, cfg_.num_attention_heads)) return false;
    bool present = false;
    if (!optional_int("num_key_value_heads", 1, 4096, cfg_.num_key_value_heads, present)) return false;
    if (!present) {
        cfg_.num_key_value_heads = cfg_.num_attention_heads;
    }
    if (!optional_int("head_dim", 1, kMaxHidden, cfg_.head_dim, present)) return false;
    if (!present) {
        if (cfg_.hidden_size % cfg_.num_attention_heads != 0) {
            err = "hidden_size must be divisible by num_attention_heads when head_dim is absent";
            return false;
        }
        cfg_.head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
    }
    if (!optional_int("max_position_embeddings", 1, kMaxPositions, cfg_.max_position_embeddings, present)) return false;
    if (extract_json_number(cfg_json, "rms_norm_eps", dval) && std::isfinite(dval) && dval > 0) {
        cfg_.rms_norm_eps = static_cast<float>(dval);
    }
    if (extract_json_number(cfg_json, "rope_theta", dval) && std::isfinite(dval) && dval > 0) {
        cfg_.rope_theta = static_cast<float>(dval);
    }
    bool bval = true;
    if (extract_json_bool_field(cfg_json, "tie_word_embeddings", bval)) {
        cfg_.tie_word_embeddings = bval;
    }
    auto token_id_field = [&](const char* key, std::int32_t& dst) -> bool {
        if (cfg_json.find(std::string("\"") + key + "\"") == std::string::npos) return true;
        const int rc = extract_config_int(cfg_json, key, dval);
        if (rc < 0 || dval < 0 || dval >= static_cast<double>(cfg_.vocab_size)) {
            err = std::string("config.json invalid ") + key + " (expected integer in [0, vocab_size))";
            return false;
        }
        dst = static_cast<std::int32_t>(dval);
        return true;
    };
    if (!token_id_field("bos_token_id", cfg_.bos_token_id)) return false;
    if (!token_id_field("eos_token_id", cfg_.eos_token_id)) return false;
    extract_json_str_field(cfg_json, "model_type", cfg_.model_type);

    if ((cfg_.head_dim % 2) != 0) {
        err = "head_dim must be even for RoPE";
        return false;
    }

    if (cfg_.num_attention_heads % cfg_.num_key_value_heads != 0) {
        err = "num_attention_heads must be a multiple of num_key_value_heads";
        return false;
    }
    if (quant_mode_ == ModelQuantMode::Q8_0 &&
        ((cfg_.hidden_size % kQ8GroupSize) != 0 || (cfg_.intermediate_size % kQ8GroupSize) != 0)) {
        err = "Q8_0 mode requires hidden_size and intermediate_size to be multiples of 32";
        return false;
    }

    // 2. Open model.safetensors via zero-copy mmap SafetensorsFile
    SafetensorsFile sf;
    const std::string st_path = model_dir + "/model.safetensors";
    if (!SafetensorsFile::open(st_path, sf, err)) {
        return false;
    }

    const std::size_t D = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const std::size_t V = cfg_.vocab_size;
    const std::size_t Q_D = cfg_.num_attention_heads * cfg_.head_dim;
    const std::size_t KV_D = cfg_.num_key_value_heads * cfg_.head_dim;

    // Exact dimension checks (not just element counts): a transposed
    // [in, out] weight has the same number of elements as [out, in] but would
    // be interpreted with the wrong layout.
    if (!check_tensor_shape(sf, "model.embed_tokens.weight", {V, D}, err) ||
        !check_tensor_shape(sf, "model.norm.weight", {D}, err)) {
        return false;
    }
    if (sf.find_tensor("lm_head.weight") != nullptr &&
        !check_tensor_shape(sf, "lm_head.weight", {V, D}, err)) {
        return false;
    }
    for (std::size_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        if (!check_tensor_shape(sf, p + "input_layernorm.weight", {D}, err) ||
            !check_tensor_shape(sf, p + "post_attention_layernorm.weight", {D}, err) ||
            !check_tensor_shape(sf, p + "self_attn.q_proj.weight", {Q_D, D}, err) ||
            !check_tensor_shape(sf, p + "self_attn.k_proj.weight", {KV_D, D}, err) ||
            !check_tensor_shape(sf, p + "self_attn.v_proj.weight", {KV_D, D}, err) ||
            !check_tensor_shape(sf, p + "self_attn.o_proj.weight", {D, Q_D}, err) ||
            !check_tensor_shape(sf, p + "mlp.gate_proj.weight", {I, D}, err) ||
            !check_tensor_shape(sf, p + "mlp.up_proj.weight", {I, D}, err) ||
            !check_tensor_shape(sf, p + "mlp.down_proj.weight", {D, I}, err)) {
            return false;
        }
    }
    if (quant_mode_ == ModelQuantMode::Q8_0 &&
        ((Q_D % kQ8GroupSize) != 0 || (KV_D % kQ8GroupSize) != 0)) {
        err = "Q8_0 mode requires attention projection input dims to be multiples of 32";
        return false;
    }

    auto load_linear = [&](const std::string& name, std::size_t out_dim, std::size_t in_dim,
                           LinearWeight& dst) -> bool {
        dst.out_dim = out_dim;
        dst.in_dim = in_dim;
        std::vector<float> tmp;
        if (!load_tensor_f32(sf, name, out_dim * in_dim, tmp, err)) {
            return false;
        }
        if (quant_mode_ == ModelQuantMode::Q8_0) {
            dst.q8.resize((out_dim * in_dim) / kQ8GroupSize);
            quantize_q8_0(tmp.data(), dst.q8.data(), tmp.size());
            dst.f32.clear();
        } else {
            dst.f32 = std::move(tmp);
            dst.q8.clear();
        }
        return true;
    };

    if (!load_tensor_f32(sf, "model.embed_tokens.weight", V * D, embed_tokens_, err)) {
        return false;
    }
    if (!load_tensor_f32(sf, "model.norm.weight", D, final_norm_, err)) {
        return false;
    }

    if (sf.find_tensor("lm_head.weight") != nullptr) {
        if (!load_linear("lm_head.weight", V, D, lm_head_)) {
            return false;
        }
    } else if (cfg_.tie_word_embeddings) {
        lm_head_.out_dim = V;
        lm_head_.in_dim = D;
        if (quant_mode_ == ModelQuantMode::Q8_0) {
            lm_head_.q8.resize((V * D) / kQ8GroupSize);
            quantize_q8_0(embed_tokens_.data(), lm_head_.q8.data(), embed_tokens_.size());
            lm_head_.f32.clear();
        } else {
            lm_head_.f32 = embed_tokens_;
            lm_head_.q8.clear();
        }
    } else {
        err = "missing lm_head.weight and tie_word_embeddings is false";
        return false;
    }

    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    for (std::size_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        if (!load_tensor_f32(sf, p + "input_layernorm.weight", D, lw.input_layernorm, err) ||
            !load_tensor_f32(sf, p + "post_attention_layernorm.weight", D, lw.post_attention_layernorm, err) ||
            !load_linear(p + "self_attn.q_proj.weight", Q_D, D, lw.q_proj) ||
            !load_linear(p + "self_attn.k_proj.weight", KV_D, D, lw.k_proj) ||
            !load_linear(p + "self_attn.v_proj.weight", KV_D, D, lw.v_proj) ||
            !load_linear(p + "self_attn.o_proj.weight", D, Q_D, lw.o_proj) ||
            !load_linear(p + "mlp.gate_proj.weight", I, D, lw.gate_proj) ||
            !load_linear(p + "mlp.up_proj.weight", I, D, lw.up_proj) ||
            !load_linear(p + "mlp.down_proj.weight", D, I, lw.down_proj)) {
            return false;
        }
    }

    // 3. Precompute RoPE cos/sin table
    // Cover the full configured context (bounded by kMaxPositions at parse time).
    // Previously capped at 4096, which silently clamped RoPE for positions
    // 4096..8191 of SmolLM2 (max_position_embeddings = 8192).
    rope_max_pos_ = cfg_.max_position_embeddings;
    const std::size_t half = cfg_.head_dim / 2;
    rope_cos_.resize(rope_max_pos_ * half);
    rope_sin_.resize(rope_max_pos_ * half);
    std::vector<double> inv_freq(half);
    for (std::size_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                     static_cast<double>(2 * i) / static_cast<double>(cfg_.head_dim));
    }
    for (std::size_t pos = 0; pos < rope_max_pos_; ++pos) {
        for (std::size_t i = 0; i < half; ++i) {
            const double angle = static_cast<double>(pos) * inv_freq[i];
            rope_cos_[pos * half + i] = static_cast<float>(std::cos(angle));
            rope_sin_[pos * half + i] = static_cast<float>(std::sin(angle));
        }
    }

    pool_ = std::make_unique<WorkerPool>(num_threads_);
    loaded_ = true;
    return true;
}

void LlamaModel::linear_forward(const float* x,
                                const LinearWeight& w,
                                float* y,
                                std::size_t batch_tokens) const {
    const std::size_t M = batch_tokens;
    const std::size_t N = w.out_dim;
    const std::size_t K = w.in_dim;

    if (num_threads_ <= 1 || !pool_ || (M * N * K < 65536)) {
        if (quant_mode_ == ModelQuantMode::Q8_0) {
            gemm_q8_0(x, w.q8.data(), y, M, N, K);
        } else {
            gemm_f32(x, w.f32.data(), y, M, N, K);
        }
        return;
    }

    // Split output rows N across all threads for both M == 1 and M > 1 so that
    // every thread reads only 1/nt of weight matrix W and reuses each weight row
    // across all M batch tokens via register-blocked GEMM.
    pool_->parallel_run(N, [&](std::size_t tid, std::size_t nt) {
        const std::size_t n0 = (N * tid) / nt;
        const std::size_t n1 = (N * (tid + 1)) / nt;
        if (n0 >= n1) return;
        const std::size_t cn = n1 - n0;
        if (M == 1) {
            if (quant_mode_ == ModelQuantMode::Q8_0) {
                const std::size_t blocks_per_row = K / kQ8GroupSize;
                gemm_q8_0(x, w.q8.data() + n0 * blocks_per_row, y + n0, 1, cn, K);
            } else {
                gemm_f32(x, w.f32.data() + n0 * K, y + n0, 1, cn, K);
            }
        } else if (quant_mode_ == ModelQuantMode::Q8_0) {
            // Write the thread's column slice straight into y (row stride N): no
            // per-call temporary allocation and no strided copy.
            const std::size_t blocks_per_row = K / kQ8GroupSize;
            gemm_q8_0(x, w.q8.data() + n0 * blocks_per_row, y + n0, M, cn, K, N);
        } else {
            gemm_f32(x, w.f32.data() + n0 * K, y + n0, M, cn, K, N);
        }
    });
}

void LlamaModel::apply_rope(float* vec, std::size_t num_heads, std::size_t pos) const noexcept {
    const std::size_t hd = cfg_.head_dim;
    const std::size_t half = hd / 2;
    const std::size_t p = (pos < rope_max_pos_) ? pos : (rope_max_pos_ - 1);
    const float* cos_row = rope_cos_.data() + p * half;
    const float* sin_row = rope_sin_.data() + p * half;

    for (std::size_t h = 0; h < num_heads; ++h) {
        float* head = vec + h * hd;
        for (std::size_t i = 0; i < half; ++i) {
            const float x0 = head[i];
            const float x1 = head[i + half];
            const float c = cos_row[i];
            const float s = sin_row[i];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

void LlamaModel::forward_batch(PagedKVCache& kv,
                               std::uint64_t seq_id,
                               const std::int32_t* tokens,
                               std::size_t num_tokens,
                               std::size_t start_pos,
                               bool write_kv,
                               float* out_last_logits,
                               float* out_all_logits) const {
    if (!loaded_ || num_tokens == 0) {
        return;
    }

    const std::size_t S = num_tokens;
    const std::size_t D = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const std::size_t V = cfg_.vocab_size;
    const std::size_t H = cfg_.num_attention_heads;
    const std::size_t KV_H = cfg_.num_key_value_heads;
    const std::size_t HD = cfg_.head_dim;
    const std::size_t Q_D = H * HD;
    const std::size_t KV_D = KV_H * HD;
    const std::size_t gqa_ratio = H / KV_H;

    op_profile::Lap prof((S == 1 ? op_profile::Phase::DecodeSingle : op_profile::Phase::Prefill), op_profile::Op::ScratchAlloc);
    // Gather token embeddings into X[S, D].
    std::vector<float> x(S * D);
    for (std::size_t s = 0; s < S; ++s) {
        const std::size_t tid =
            (tokens[s] >= 0 && static_cast<std::size_t>(tokens[s]) < V)
                ? static_cast<std::size_t>(tokens[s])
                : 0;
        std::memcpy(x.data() + s * D, embed_tokens_.data() + tid * D, D * sizeof(float));
    }

    std::vector<float> xnorm(S * D);
    std::vector<float> q(S * Q_D);
    std::vector<float> k(S * KV_D);
    std::vector<float> v(S * KV_D);
    std::vector<float> attn_out(S * Q_D);
    std::vector<float> o_proj_out(S * D);
    std::vector<float> gate(S * I);
    std::vector<float> up(S * I);
    std::vector<float> down(S * D);

    for (std::size_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];

    prof.mark(op_profile::Op::AttnNorm);
        // 1. Pre-attention RMSNorm
        for (std::size_t s = 0; s < S; ++s) {
            rms_norm_row(x.data() + s * D, lw.input_layernorm.data(), xnorm.data() + s * D, D, cfg_.rms_norm_eps);
        }

    prof.mark(op_profile::Op::QkvProj);
        // 2. Batched Q, K, V projections
        linear_forward(xnorm.data(), lw.q_proj, q.data(), S);
        linear_forward(xnorm.data(), lw.k_proj, k.data(), S);
        linear_forward(xnorm.data(), lw.v_proj, v.data(), S);

    prof.mark(op_profile::Op::RopeKvWrite);
        // 3. RoPE + KV write
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t pos = start_pos + s;
            apply_rope(q.data() + s * Q_D, H, pos);
            apply_rope(k.data() + s * KV_D, KV_H, pos);
            if (write_kv) {
                for (std::size_t kvh = 0; kvh < KV_H; ++kvh) {
                    kv.write_kv(seq_id, pos, l, kvh,
                                k.data() + s * KV_D + kvh * HD,
                                v.data() + s * KV_D + kvh * HD);
                }
            }
        }

    prof.mark(op_profile::Op::Attention);
        // 4. GQA Paged Scaled Dot-Product Attention (parallel across S * H query heads,
        //    same decomposition as forward_decode_batch; each (token, head) writes a
        //    disjoint output slice and only reads KV, so results are bit-identical).
        const std::size_t total_heads = S * H;
        auto attn_range = [&](std::size_t t0, std::size_t t1) {
            for (std::size_t idx = t0; idx < t1; ++idx) {
                const std::size_t s = idx / H;
                const std::size_t h = idx % H;
                const std::size_t kvh = h / gqa_ratio;
                paged_attention_f32(q.data() + s * Q_D + h * HD,
                                    kv, seq_id, l, kvh,
                                    attn_out.data() + s * Q_D + h * HD,
                                    start_pos + s + 1);
            }
        };
        if (num_threads_ > 1 && pool_ && total_heads >= 4) {
            pool_->parallel_run(total_heads, [&](std::size_t tid, std::size_t nt) {
                attn_range((total_heads * tid) / nt, (total_heads * (tid + 1)) / nt);
            });
        } else {
            attn_range(0, total_heads);
        }

    prof.mark(op_profile::Op::OProj);
        // 5. Output projection + residual
        linear_forward(attn_out.data(), lw.o_proj, o_proj_out.data(), S);
        for (std::size_t i = 0; i < S * D; ++i) {
            x[i] += o_proj_out[i];
        }

    prof.mark(op_profile::Op::FfnNorm);
        // 6. Post-attention RMSNorm
        for (std::size_t s = 0; s < S; ++s) {
            rms_norm_row(x.data() + s * D, lw.post_attention_layernorm.data(), xnorm.data() + s * D, D, cfg_.rms_norm_eps);
        }

    prof.mark(op_profile::Op::GateUpProj);
        // 7. Batched SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x))
        linear_forward(xnorm.data(), lw.gate_proj, gate.data(), S);
        linear_forward(xnorm.data(), lw.up_proj, up.data(), S);
    prof.mark(op_profile::Op::SwiGlu);
        // SwiGLU is elementwise; split the S * I elements across threads (each index is
        // computed by exactly one thread with the same expression, so bit-identical).
        auto swiglu_range = [&](std::size_t i0, std::size_t i1) {
            for (std::size_t i = i0; i < i1; ++i) {
                const float g = gate[i];
                const float silu = g / (1.0f + std::exp(-g));
                gate[i] = silu * up[i];
            }
        };
        const std::size_t swiglu_n = S * I;
        if (num_threads_ > 1 && pool_ && swiglu_n >= 4096) {
            pool_->parallel_run(num_threads_, [&](std::size_t tid, std::size_t nt) {
                swiglu_range((swiglu_n * tid) / nt, (swiglu_n * (tid + 1)) / nt);
            });
        } else {
            swiglu_range(0, swiglu_n);
        }
    prof.mark(op_profile::Op::DownProj);
        linear_forward(gate.data(), lw.down_proj, down.data(), S);
        for (std::size_t i = 0; i < S * D; ++i) {
            x[i] += down[i];
        }
    }

    prof.mark(op_profile::Op::FinalNorm);
    // 8. Final RMSNorm + LM Head
    if (out_all_logits != nullptr) {
        for (std::size_t s = 0; s < S; ++s) {
            rms_norm_row(x.data() + s * D, final_norm_.data(), xnorm.data() + s * D, D, cfg_.rms_norm_eps);
        }
    prof.mark(op_profile::Op::LmHead);
        linear_forward(xnorm.data(), lm_head_, out_all_logits, S);
        if (out_last_logits != nullptr) {
            std::memcpy(out_last_logits, out_all_logits + (S - 1) * V, V * sizeof(float));
        }
    } else if (out_last_logits != nullptr) {
        rms_norm_row(x.data() + (S - 1) * D, final_norm_.data(), xnorm.data(), D, cfg_.rms_norm_eps);
    prof.mark(op_profile::Op::LmHead);
        linear_forward(xnorm.data(), lm_head_, out_last_logits, 1);
    }
}


void LlamaModel::forward_decode_batch(PagedKVCache& kv,
                                      const std::vector<DecodeSlot>& slots,
                                      float* out_logits) const {
    if (!loaded_ || slots.empty() || !out_logits) {
        return;
    }

    const std::size_t B = slots.size();
    const std::size_t D = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const std::size_t V = cfg_.vocab_size;
    const std::size_t H = cfg_.num_attention_heads;
    const std::size_t KV_H = cfg_.num_key_value_heads;
    const std::size_t HD = cfg_.head_dim;
    const std::size_t Q_D = H * HD;
    const std::size_t KV_D = KV_H * HD;
    const std::size_t gqa_ratio = H / KV_H;

    op_profile::Lap prof(op_profile::Phase::DecodeBatch, op_profile::Op::ScratchAlloc);
    // Gather token embeddings into X[B, D].
    std::vector<float> x(B * D);
    for (std::size_t b = 0; b < B; ++b) {
        const std::int32_t tok = slots[b].token;
        const std::size_t tid =
            (tok >= 0 && static_cast<std::size_t>(tok) < V)
                ? static_cast<std::size_t>(tok)
                : 0;
        std::memcpy(x.data() + b * D, embed_tokens_.data() + tid * D, D * sizeof(float));
    }

    std::vector<float> xnorm(B * D);
    std::vector<float> q(B * Q_D);
    std::vector<float> k(B * KV_D);
    std::vector<float> v(B * KV_D);
    std::vector<float> attn_out(B * Q_D);
    std::vector<float> o_proj_out(B * D);
    std::vector<float> gate(B * I);
    std::vector<float> up(B * I);
    std::vector<float> down(B * D);

    for (std::size_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];

    prof.mark(op_profile::Op::AttnNorm);
        // 1. Pre-attention RMSNorm
        for (std::size_t b = 0; b < B; ++b) {
            rms_norm_row(x.data() + b * D, lw.input_layernorm.data(), xnorm.data() + b * D, D, cfg_.rms_norm_eps);
        }

    prof.mark(op_profile::Op::QkvProj);
        // 2. Fused cross-sequence Q, K, V projections (shared weight reads across all B sequences)
        linear_forward(xnorm.data(), lw.q_proj, q.data(), B);
        linear_forward(xnorm.data(), lw.k_proj, k.data(), B);
        linear_forward(xnorm.data(), lw.v_proj, v.data(), B);

    prof.mark(op_profile::Op::RopeKvWrite);
        // 3. Per-sequence RoPE + KV write
        for (std::size_t b = 0; b < B; ++b) {
            const auto& slot = slots[b];
            apply_rope(q.data() + b * Q_D, H, slot.pos);
            apply_rope(k.data() + b * KV_D, KV_H, slot.pos);
            if (slot.write_kv) {
                for (std::size_t kvh = 0; kvh < KV_H; ++kvh) {
                    kv.write_kv(slot.seq_id, slot.pos, l, kvh,
                                k.data() + b * KV_D + kvh * HD,
                                v.data() + b * KV_D + kvh * HD);
                }
            }
        }

    prof.mark(op_profile::Op::Attention);
        // 4. Per-sequence GQA Paged Scaled Dot-Product Attention (parallel across B * H)
        const std::size_t total_heads = B * H;
        if (num_threads_ > 1 && pool_ && total_heads >= 4) {
            pool_->parallel_run(total_heads, [&](std::size_t tid, std::size_t nt) {
                const std::size_t t0 = (total_heads * tid) / nt;
                const std::size_t t1 = (total_heads * (tid + 1)) / nt;
                for (std::size_t idx = t0; idx < t1; ++idx) {
                    const std::size_t b = idx / H;
                    const std::size_t h = idx % H;
                    const std::size_t kvh = h / gqa_ratio;
                    paged_attention_f32(q.data() + b * Q_D + h * HD,
                                        kv, slots[b].seq_id, l, kvh,
                                        attn_out.data() + b * Q_D + h * HD,
                                        slots[b].pos + 1);
                }
            });
        } else {
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t h = 0; h < H; ++h) {
                    const std::size_t kvh = h / gqa_ratio;
                    paged_attention_f32(q.data() + b * Q_D + h * HD,
                                        kv, slots[b].seq_id, l, kvh,
                                        attn_out.data() + b * Q_D + h * HD,
                                        slots[b].pos + 1);
                }
            }
        }

    prof.mark(op_profile::Op::OProj);
        // 5. Fused cross-sequence output projection + residual
        linear_forward(attn_out.data(), lw.o_proj, o_proj_out.data(), B);
        for (std::size_t i = 0; i < B * D; ++i) {
            x[i] += o_proj_out[i];
        }

    prof.mark(op_profile::Op::FfnNorm);
        // 6. Post-attention RMSNorm
        for (std::size_t b = 0; b < B; ++b) {
            rms_norm_row(x.data() + b * D, lw.post_attention_layernorm.data(), xnorm.data() + b * D, D, cfg_.rms_norm_eps);
        }

    prof.mark(op_profile::Op::GateUpProj);
        // 7. Fused cross-sequence SwiGLU MLP
        linear_forward(xnorm.data(), lw.gate_proj, gate.data(), B);
        linear_forward(xnorm.data(), lw.up_proj, up.data(), B);
    prof.mark(op_profile::Op::SwiGlu);
        // SwiGLU is elementwise; split the B * I elements across threads (each index is
        // computed by exactly one thread with the same expression, so bit-identical).
        auto swiglu_range = [&](std::size_t i0, std::size_t i1) {
            for (std::size_t i = i0; i < i1; ++i) {
                const float g = gate[i];
                const float silu = g / (1.0f + std::exp(-g));
                gate[i] = silu * up[i];
            }
        };
        const std::size_t swiglu_n = B * I;
        if (num_threads_ > 1 && pool_ && swiglu_n >= 4096) {
            pool_->parallel_run(num_threads_, [&](std::size_t tid, std::size_t nt) {
                swiglu_range((swiglu_n * tid) / nt, (swiglu_n * (tid + 1)) / nt);
            });
        } else {
            swiglu_range(0, swiglu_n);
        }
    prof.mark(op_profile::Op::DownProj);
        linear_forward(gate.data(), lw.down_proj, down.data(), B);
        for (std::size_t i = 0; i < B * D; ++i) {
            x[i] += down[i];
        }
    }

    prof.mark(op_profile::Op::FinalNorm);
    // 8. Final RMSNorm + Fused cross-sequence LM Head
    for (std::size_t b = 0; b < B; ++b) {
        rms_norm_row(x.data() + b * D, final_norm_.data(), xnorm.data() + b * D, D, cfg_.rms_norm_eps);
    }
    prof.mark(op_profile::Op::LmHead);
    linear_forward(xnorm.data(), lm_head_, out_logits, B);
}

std::int32_t LlamaModel::argmax(const float* logits, std::size_t vocab_size) noexcept {
    if (!logits || vocab_size == 0) return 0;
    std::size_t best_id = 0;
    float best_val = logits[0];
    for (std::size_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return static_cast<std::int32_t>(best_id);
}

}  // namespace infer
