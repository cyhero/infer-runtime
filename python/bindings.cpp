
#include "infer/kv_cache.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"
#include "infer/sampling.hpp"
#include "infer/tokenizer.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

// In-process handle to a real (SmolLM2 / Llama-architecture) model served by the
// continuous-batching scheduler: load, tokenize/decode, and generate with
// sampling parameters.
class PyRealModel {
public:
    PyRealModel(const std::string& model_dir, const std::string& quant, std::size_t threads,
                std::size_t kv_blocks) {
        if (model_dir.empty()) {
            throw std::invalid_argument("model_dir must be a non-empty path");
        }
        infer::SchedulerConfig cfg;
        cfg.model_dir = model_dir;
        if (quant == "f32") {
            cfg.quant_mode = infer::ModelQuantMode::F32;
        } else if (quant == "q8_0") {
            cfg.quant_mode = infer::ModelQuantMode::Q8_0;
        } else {
            throw std::invalid_argument("quant must be 'f32' or 'q8_0'");
        }
        cfg.model_threads = std::max<std::size_t>(1, threads);
        if (kv_blocks == 0) {
            throw std::invalid_argument("kv_blocks must be > 0");
        }
        cfg.kv_config.num_blocks = kv_blocks;
        sched_ = std::make_unique<infer::ContinuousScheduler>(cfg);
        if (!sched_->has_real_model()) {
            const std::string err = sched_->model_load_error();
            throw std::runtime_error(err.empty() ? "failed to load model" : err);
        }
        sched_->start();
    }

    ~PyRealModel() {
        if (sched_) sched_->stop();
    }

    PyRealModel(const PyRealModel&) = delete;
    PyRealModel& operator=(const PyRealModel&) = delete;

    std::vector<std::int32_t> tokenize(const std::string& text) const {
        return sched_->tokenizer()->encode(text);
    }

    std::string decode(const std::vector<std::int32_t>& ids) const {
        return sched_->tokenizer()->decode(ids);
    }

    py::dict generate(const std::string& prompt, std::size_t max_new_tokens, double temperature,
                      std::int64_t top_k, double top_p, double repetition_penalty,
                      py::object seed, std::vector<std::string> stop) {
        infer::SamplingParams sp;
        sp.temperature = static_cast<float>(temperature);
        if (top_k < std::numeric_limits<std::int32_t>::min() || top_k > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("top_k out of range");
        }
        sp.top_k = static_cast<std::int32_t>(top_k);
        sp.top_p = static_cast<float>(top_p);
        sp.repetition_penalty = static_cast<float>(repetition_penalty);
        if (!seed.is_none()) {
            const auto v = seed.cast<std::int64_t>();
            if (v < 0) throw std::invalid_argument("seed must be a non-negative integer");
            sp.has_seed = true;
            sp.seed = static_cast<std::uint64_t>(v);
        }
        sp.stop_sequences = std::move(stop);
        std::string err;
        if (!infer::validate_sampling_params(sp, err)) {
            throw std::invalid_argument(err);
        }
        if (max_new_tokens == 0) {
            throw std::invalid_argument("max_new_tokens must be > 0");
        }
        infer::InferenceResult res;
        {
            py::gil_scoped_release release;
            res = sched_->infer_sync(prompt, max_new_tokens, sp);
        }
        if (!res.ok) {
            throw std::runtime_error(res.error);
        }
        py::dict d;
        d["text"] = res.text;
        d["output_tokens"] = res.output_tokens;
        d["prompt_tokens"] = res.prompt_tokens;
        d["cached_prompt_tokens"] = res.cached_prompt_tokens;
        d["ttft_us"] = res.ttft_us;
        d["total_latency_us"] = res.total_latency_us;
        return d;
    }

    py::dict config() const {
        const auto& c = sched_->model()->config();
        py::dict d;
        d["vocab_size"] = c.vocab_size;
        d["hidden_size"] = c.hidden_size;
        d["num_hidden_layers"] = c.num_hidden_layers;
        d["num_attention_heads"] = c.num_attention_heads;
        d["num_key_value_heads"] = c.num_key_value_heads;
        d["head_dim"] = c.head_dim;
        d["max_position_embeddings"] = c.max_position_embeddings;
        d["context_limit"] = sched_->model()->context_limit();
        d["quant"] = sched_->model()->quant_mode_name();
        return d;
    }

private:
    std::unique_ptr<infer::ContinuousScheduler> sched_;
};

}  // namespace

PYBIND11_MODULE(infer_runtime, m) {
    m.doc() = "infer-runtime: C++20 AI Inference Engine (Paged KV-Cache, Continuous Batching, Q8_0 AVX2 Kernels)";

    m.def("active_simd_isa", &infer::active_simd_isa, "Return active SIMD ISA compiled into the engine");

    py::class_<infer::KVCacheConfig>(m, "KVCacheConfig")
        .def(py::init<>())
        .def_readwrite("num_blocks", &infer::KVCacheConfig::num_blocks)
        .def_readwrite("block_size_tokens", &infer::KVCacheConfig::block_size_tokens)
        .def_readwrite("num_layers", &infer::KVCacheConfig::num_layers)
        .def_readwrite("num_kv_heads", &infer::KVCacheConfig::num_kv_heads)
        .def_readwrite("head_dim", &infer::KVCacheConfig::head_dim)
        .def_readwrite("enable_prefix_caching", &infer::KVCacheConfig::enable_prefix_caching);

    py::class_<infer::KVCacheStats>(m, "KVCacheStats")
        .def_readonly("total_blocks", &infer::KVCacheStats::total_blocks)
        .def_readonly("active_blocks", &infer::KVCacheStats::active_blocks)
        .def_readonly("cached_evictable_blocks", &infer::KVCacheStats::cached_evictable_blocks)
        .def_readonly("free_blocks", &infer::KVCacheStats::free_blocks)
        .def_readonly("active_sequences", &infer::KVCacheStats::active_sequences)
        .def_readonly("prefix_hit_blocks", &infer::KVCacheStats::prefix_hit_blocks)
        .def_readonly("prefix_miss_blocks", &infer::KVCacheStats::prefix_miss_blocks)
        .def_readonly("cow_copies", &infer::KVCacheStats::cow_copies)
        .def_readonly("lru_evictions", &infer::KVCacheStats::lru_evictions);

    py::class_<infer::PagedKVCache>(m, "PagedKVCache")
        .def(py::init<const infer::KVCacheConfig&>())
        .def("allocate_sequence", &infer::PagedKVCache::allocate_sequence)
        .def("append_token", &infer::PagedKVCache::append_token)
        .def("fork_sequence", &infer::PagedKVCache::fork_sequence)
        .def("free_sequence", &infer::PagedKVCache::free_sequence)
        .def("available_blocks", &infer::PagedKVCache::available_blocks)
        .def("stats", &infer::PagedKVCache::stats);

    py::class_<infer::SchedulerConfig>(m, "SchedulerConfig")
        .def(py::init<>())
        .def_readwrite("max_batch_size", &infer::SchedulerConfig::max_batch_size)
        .def_readwrite("max_tokens_per_step", &infer::SchedulerConfig::max_tokens_per_step)
        .def_readwrite("hidden_dim", &infer::SchedulerConfig::hidden_dim)
        .def_readwrite("vocab_size", &infer::SchedulerConfig::vocab_size)
        .def_readwrite("kv_config", &infer::SchedulerConfig::kv_config);

    py::class_<infer::InferenceResult>(m, "InferenceResult")
        .def_readonly("request_id", &infer::InferenceResult::request_id)
        .def_readonly("text", &infer::InferenceResult::text)
        .def_readonly("output_tokens", &infer::InferenceResult::output_tokens)
        .def_readonly("prompt_tokens", &infer::InferenceResult::prompt_tokens)
        .def_readonly("ttft_us", &infer::InferenceResult::ttft_us)
        .def_readonly("total_latency_us", &infer::InferenceResult::total_latency_us)
        .def_readonly("ok", &infer::InferenceResult::ok)
        .def_readonly("error", &infer::InferenceResult::error);

    py::class_<infer::ContinuousScheduler>(m, "ContinuousScheduler")
        .def(py::init<const infer::SchedulerConfig&>())
        .def("start", &infer::ContinuousScheduler::start)
        .def("stop", &infer::ContinuousScheduler::stop)
        .def("infer_sync", py::overload_cast<const std::string&, std::size_t>(&infer::ContinuousScheduler::infer_sync),
             py::arg("prompt"), py::arg("max_new_tokens") = 16,
             py::call_guard<py::gil_scoped_release>())
        .def("kv_stats", [](const infer::ContinuousScheduler& s) { return s.kv_cache().stats(); });

    py::class_<infer::QuantErrorMetrics>(m, "QuantErrorMetrics")
        .def_readonly("max_abs_error", &infer::QuantErrorMetrics::max_abs_error)
        .def_readonly("mean_abs_error", &infer::QuantErrorMetrics::mean_abs_error)
        .def_readonly("rmse", &infer::QuantErrorMetrics::rmse)
        .def_readonly("cosine_similarity", &infer::QuantErrorMetrics::cosine_similarity)
        .def_readonly("sqnr_db", &infer::QuantErrorMetrics::sqnr_db);

    m.def("quantize_q4_0_roundtrip", [](const std::vector<float>& x) {
        if (x.size() % infer::kQ4GroupSize != 0) {
            throw std::invalid_argument("Input length must be a multiple of 32");
        }
        std::vector<infer::BlockQ4_0> q(x.size() / infer::kQ4GroupSize);
        std::vector<float> out(x.size());
        infer::quantize_q4_0(x.data(), q.data(), x.size());
        infer::dequantize_q4_0(q.data(), out.data(), x.size());
        return py::make_tuple(out, infer::compute_quant_error(x.data(), out.data(), x.size()));
    }, "Quantize FP32 list to Q4_0 and dequantize back, returning (dequantized, QuantErrorMetrics)");

    m.def("quantize_q8_0_roundtrip", [](const std::vector<float>& x) {
        if (x.size() % infer::kQ8GroupSize != 0) {
            throw std::invalid_argument("Input length must be a multiple of 32");
        }
        std::vector<infer::BlockQ8_0> q(x.size() / infer::kQ8GroupSize);
        std::vector<float> out(x.size());
        infer::quantize_q8_0(x.data(), q.data(), x.size());
        infer::dequantize_q8_0(q.data(), out.data(), x.size());
        return py::make_tuple(out, infer::compute_quant_error(x.data(), out.data(), x.size()));
    }, "Quantize FP32 list to Q8_0 and dequantize back, returning (dequantized, QuantErrorMetrics)");

    m.def("gemm_q8_0", [](const std::vector<float>& A, const std::vector<float>& B,
                          std::size_t M, std::size_t N, std::size_t K) {
        if (A.size() != M * K || B.size() != N * K || (K % infer::kQ8GroupSize) != 0) {
            throw std::invalid_argument("Invalid matrix dimensions or K not multiple of 32");
        }
        std::vector<infer::BlockQ8_0> B_q8((N * K) / infer::kQ8GroupSize);
        infer::quantize_q8_0(B.data(), B_q8.data(), N * K);
        std::vector<float> C(M * N);
        infer::gemm_q8_0(A.data(), B_q8.data(), C.data(), M, N, K);
        return C;
    }, "Quantized Q8_0 GEMM: C[M,N] = A[M,K] @ quant(B[N,K])^T");

    m.def("gemm_f32", [](const std::vector<float>& A, const std::vector<float>& B,
                         std::size_t M, std::size_t N, std::size_t K) {
        if (A.size() != M * K || B.size() != N * K) {
            throw std::invalid_argument("Invalid matrix dimensions");
        }
        std::vector<float> C(M * N);
        infer::gemm_f32(A.data(), B.data(), C.data(), M, N, K);
        return C;
    }, "Tiled FP32 GEMM: C[M,N] = A[M,K] @ B[N,K]^T");

    py::class_<PyRealModel>(m, "RealModel")
        .def(py::init<const std::string&, const std::string&, std::size_t, std::size_t>(),
             py::arg("model_dir"), py::arg("quant") = "f32", py::arg("threads") = 4,
             py::arg("kv_blocks") = 256,
             "Load a real Hugging Face model directory (config.json, tokenizer.json, model.safetensors).")
        .def("tokenize", &PyRealModel::tokenize, py::arg("text"), "Encode text to token ids (no BOS added).")
        .def("decode", &PyRealModel::decode, py::arg("ids"), "Decode token ids to text.")
        .def("config", &PyRealModel::config, "Return model configuration as a dict.")
        .def("generate", &PyRealModel::generate, py::arg("prompt"), py::arg("max_new_tokens") = 16,
             py::arg("temperature") = 0.0, py::arg("top_k") = 0, py::arg("top_p") = 1.0,
             py::arg("repetition_penalty") = 1.0, py::arg("seed") = py::none(),
             py::arg("stop") = std::vector<std::string>{},
             "Generate a completion. Returns dict with text, output_tokens, prompt_tokens, cached_prompt_tokens, ttft_us, total_latency_us.");
}
