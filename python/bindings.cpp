#include "infer/kv_cache.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <vector>

namespace py = pybind11;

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
}
