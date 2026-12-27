#include "infer/model_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_ml_failures = 0;

#define ML_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";      \
            ++g_ml_failures;                                                                \
        }                                                                                   \
    } while (0)

template <typename T>
void push_le(std::vector<std::uint8_t>& buf, T v) {
    const std::size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

void push_gguf_str(std::vector<std::uint8_t>& buf, const std::string& s) {
    push_le<std::uint64_t>(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

std::vector<std::uint8_t> build_valid_gguf(std::uint32_t version = 3,
                                           std::uint64_t t1_offset_override = UINT64_MAX) {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_le<std::uint32_t>(buf, version);
    push_le<std::uint64_t>(buf, 2);  // 2 tensors
    push_le<std::uint64_t>(buf, 3);  // 3 metadata KVs

    // KV 0: general.architecture = "llama"
    push_gguf_str(buf, "general.architecture");
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgufValueType::String));
    push_gguf_str(buf, "llama");

    // KV 1: general.alignment = 32
    push_gguf_str(buf, "general.alignment");
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgufValueType::Uint32));
    push_le<std::uint32_t>(buf, 32);

    // KV 2: scores = array<f32>{0.5f, -1.25f}
    push_gguf_str(buf, "scores");
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgufValueType::Array));
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgufValueType::Float32));
    push_le<std::uint64_t>(buf, 2);
    push_le<float>(buf, 0.5f);
    push_le<float>(buf, -1.25f);

    // Tensor 0: w0, F32 [8, 2] = 16 floats = 64 bytes at offset 0
    push_gguf_str(buf, "w0");
    push_le<std::uint32_t>(buf, 2);
    push_le<std::uint64_t>(buf, 8);
    push_le<std::uint64_t>(buf, 2);
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgmlType::F32));
    push_le<std::uint64_t>(buf, 0);

    // Tensor 1: w1, Q8_0 [32] = 1 block = 34 bytes at offset 64 (or override)
    const std::uint64_t t1_off = (t1_offset_override == UINT64_MAX) ? 64ULL : t1_offset_override;
    push_gguf_str(buf, "w1");
    push_le<std::uint32_t>(buf, 1);
    push_le<std::uint64_t>(buf, 32);
    push_le<std::uint32_t>(buf, static_cast<std::uint32_t>(infer::GgmlType::Q8_0));
    push_le<std::uint64_t>(buf, t1_off);

    // Pad header to 32-byte alignment
    while ((buf.size() % 32) != 0) buf.push_back(0);

    // Append tensor data: 64 bytes for w0 + 34 bytes for w1
    for (int i = 0; i < 16; ++i) {
        push_le<float>(buf, static_cast<float>(i) * 0.5f);
    }
    for (std::uint8_t i = 0; i < 34; ++i) {
        buf.push_back(static_cast<std::uint8_t>(0xA0U + i));
    }
    return buf;
}

std::vector<std::uint8_t> build_safetensors_raw(const std::string& json_hdr,
                                                const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> buf;
    push_le<std::uint64_t>(buf, json_hdr.size());
    buf.insert(buf.end(), json_hdr.begin(), json_hdr.end());
    buf.insert(buf.end(), payload.begin(), payload.end());
    return buf;
}

void test_gguf_valid_and_mmap() {
    auto bytes_v3 = build_valid_gguf(3);
    const std::string tmp_path = "/tmp/infer_test_" + std::to_string(::getpid()) + ".gguf";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes_v3.data()),
                  static_cast<std::streamsize>(bytes_v3.size()));
    }

    infer::GgufFile f;
    std::string err;
    ML_CHECK(infer::GgufFile::open(tmp_path, f, err));
    ML_CHECK(f.version() == 3);
    ML_CHECK(f.alignment() == 32);
    ML_CHECK(f.tensors().size() == 2);
    ML_CHECK(f.metadata().size() == 3);

    auto arch_it = f.metadata().find("general.architecture");
    ML_CHECK(arch_it != f.metadata().end());
    if (arch_it != f.metadata().end()) {
        ML_CHECK(std::get<std::string>(arch_it->second.value) == "llama");
    }

    auto w0 = f.tensor_data("w0");
    ML_CHECK(w0.size() == 64);
    float val3 = 0.0f;
    std::memcpy(&val3, w0.data() + 3 * sizeof(float), sizeof(float));
    ML_CHECK(std::fabs(val3 - 1.5f) < 1e-6f);

    auto w1 = f.tensor_data("w1");
    ML_CHECK(w1.size() == 34);
    ML_CHECK(w1[0] == 0xA0U && w1[33] == static_cast<std::uint8_t>(0xA0U + 33));

    // Also test v2
    auto bytes_v2 = build_valid_gguf(2);
    infer::GgufFile f2;
    ML_CHECK(infer::GgufFile::parse(bytes_v2, f2, err));
    ML_CHECK(f2.version() == 2);

    std::remove(tmp_path.c_str());

    // Directory (non-regular file) must be rejected.
    infer::GgufFile fdir;
    ML_CHECK(!infer::GgufFile::open("/tmp", fdir, err));
    std::cout << "[PASS] test_gguf_valid_and_mmap\n";
}

void test_gguf_malformed_and_adversarial() {
    std::string err;
    infer::GgufFile f;

    // 1. Truncated header
    std::vector<std::uint8_t> tiny = {'G', 'G', 'U', 'F', 3, 0};
    ML_CHECK(!infer::GgufFile::parse(tiny, f, err));

    // 2. Bad magic
    auto bad_magic = build_valid_gguf(3);
    bad_magic[0] = 'X';
    ML_CHECK(!infer::GgufFile::parse(bad_magic, f, err));

    // 3. Unsupported version (v1 and v99)
    auto bad_ver = build_valid_gguf(1);
    ML_CHECK(!infer::GgufFile::parse(bad_ver, f, err));
    auto bad_ver99 = build_valid_gguf(99);
    ML_CHECK(!infer::GgufFile::parse(bad_ver99, f, err));

    // 4. Huge tensor_count
    auto huge_tc = build_valid_gguf(3);
    std::uint64_t huge = 0xFFFFFFFFFFFFULL;
    std::memcpy(huge_tc.data() + 8, &huge, sizeof(huge));
    ML_CHECK(!infer::GgufFile::parse(huge_tc, f, err));

    // 5. Huge metadata_kv_count
    auto huge_kv = build_valid_gguf(3);
    std::memcpy(huge_kv.data() + 16, &huge, sizeof(huge));
    ML_CHECK(!infer::GgufFile::parse(huge_kv, f, err));

    // 6. Misaligned tensor offset (w1 at offset 65 instead of 64)
    auto misaligned = build_valid_gguf(3, 65);
    ML_CHECK(!infer::GgufFile::parse(misaligned, f, err));

    // 7. Overlapping tensors (w1 at offset 32 overlaps w0 [0, 64))
    auto overlapping = build_valid_gguf(3, 32);
    ML_CHECK(!infer::GgufFile::parse(overlapping, f, err));

    // 8. Truncated payload (remove last byte)
    auto trunc_payload = build_valid_gguf(3);
    trunc_payload.pop_back();
    ML_CHECK(!infer::GgufFile::parse(trunc_payload, f, err));

    // 9. Dimension multiplication overflow
    {
        std::vector<std::uint8_t> ov;
        ov.insert(ov.end(), {'G', 'G', 'U', 'F'});
        push_le<std::uint32_t>(ov, 3);
        push_le<std::uint64_t>(ov, 1);
        push_le<std::uint64_t>(ov, 0);
        push_gguf_str(ov, "ov");
        push_le<std::uint32_t>(ov, 2);
        push_le<std::uint64_t>(ov, 1ULL << 40);
        push_le<std::uint64_t>(ov, 1ULL << 40);
        push_le<std::uint32_t>(ov, 0);
        push_le<std::uint64_t>(ov, 0);
        while (ov.size() % 32 != 0) ov.push_back(0);
        ML_CHECK(!infer::GgufFile::parse(ov, f, err));
    }

    std::cout << "[PASS] test_gguf_malformed_and_adversarial\n";
}

void test_safetensors_valid_and_adversarial() {
    std::string err;
    std::vector<std::uint8_t> payload(32, 0);
    for (int i = 0; i < 4; ++i) {
        float v = static_cast<float>(i + 1) * 2.5f;
        std::memcpy(payload.data() + i * 4, &v, 4);
    }
    for (int i = 0; i < 8; ++i) {
        std::int16_t v = static_cast<std::int16_t>(i - 4);
        std::memcpy(payload.data() + 16 + i * 2, &v, 2);
    }

    const std::string valid_hdr =
        R"({"__metadata__":{"format":"pt","ver":"1"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"I16","shape":[8],"data_offsets":[16,32]}})";
    auto raw = build_safetensors_raw(valid_hdr, payload);

    const std::string tmp_path = "/tmp/infer_test_" + std::to_string(::getpid()) + ".safetensors";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(raw.data()),
                  static_cast<std::streamsize>(raw.size()));
    }

    infer::SafetensorsFile sf;
    ML_CHECK(infer::SafetensorsFile::open(tmp_path, sf, err));
    ML_CHECK(sf.tensors().size() == 2);
    ML_CHECK(sf.metadata().at("format") == "pt");
    auto w = sf.tensor_data("w");
    ML_CHECK(w.size() == 16);
    float f2 = 0.0f;
    std::memcpy(&f2, w.data() + 8, 4);
    ML_CHECK(std::fabs(f2 - 7.5f) < 1e-6f);
    std::remove(tmp_path.c_str());

    // Adversarial cases:
    infer::SafetensorsFile bad;
    // 1. Truncated header length
    ML_CHECK(!infer::SafetensorsFile::parse(std::vector<std::uint8_t>{1, 2, 3}, bad, err));

    // 2. Huge header length
    {
        std::vector<std::uint8_t> h(16, 0);
        std::uint64_t huge = 0xFFFFFFFFFFFFFF00ULL;
        std::memcpy(h.data(), &huge, 8);
        ML_CHECK(!infer::SafetensorsFile::parse(h, bad, err));
    }

    // 3. Overlapping tensors
    {
        const std::string ov_hdr =
            R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(ov_hdr, payload), bad, err));
    }

    // 4. Misaligned F32 offset (begin=2, not divisible by 4)
    {
        const std::string mis_hdr =
            R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[2,18]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(mis_hdr, payload), bad, err));
    }

    // 5. Shape * dtype mismatch with data_offsets
    {
        const std::string mismatch_hdr =
            R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,16]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(mismatch_hdr, payload), bad, err));
    }

    // 6. Shape overflow
    {
        const std::string ov_shape =
            R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,16]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(ov_shape, payload), bad, err));
    }

    // 7. Duplicate tensor name
    {
        const std::string dup_hdr =
            R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(dup_hdr, payload), bad, err));
    }

    // 8. Truncated tensor data
    {
        const std::string oob_hdr =
            R"({"a":{"dtype":"F32","shape":[16],"data_offsets":[0,64]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(oob_hdr, payload), bad, err));
    }

    // 9. Unknown dtype
    {
        const std::string bad_dt =
            R"({"a":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}})";
        ML_CHECK(!infer::SafetensorsFile::parse(build_safetensors_raw(bad_dt, payload), bad, err));
    }

    std::cout << "[PASS] test_safetensors_valid_and_adversarial\n";
}

}  // namespace

int run_model_loader_tests();

int run_model_loader_tests() {
    g_ml_failures = 0;
    test_gguf_valid_and_mmap();
    test_gguf_malformed_and_adversarial();
    test_safetensors_valid_and_adversarial();
    return g_ml_failures;
}
