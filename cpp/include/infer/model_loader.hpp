#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace infer {

// Read-only POSIX mmap RAII wrapper for zero-copy model weight loading.
// Rejects non-regular files (directories, FIFOs, devices).
class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile();

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    // Maps a regular file read-only into memory. On failure returns false and sets err.
    static bool open(const std::string& path, MmapFile& out, std::string& err);

    [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
        return {data_, size_};
    }
    [[nodiscard]] bool is_open() const noexcept { return opened_; }

    void close() noexcept;

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    int fd_ = -1;
    bool opened_ = false;
};

// ============================================================================
// GGUF v2 / v3 zero-copy metadata & tensor reader
// ============================================================================

enum class GgufValueType : std::uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    BF16 = 30,
};

struct GgufMetadataValue {
    GgufValueType type = GgufValueType::Uint32;
    using Variant = std::variant<std::uint64_t,
                                 std::int64_t,
                                 double,
                                 bool,
                                 std::string,
                                 std::vector<GgufMetadataValue>>;
    Variant value{std::uint64_t{0}};
};

struct GgufTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::uint64_t offset = 0;      // Relative to tensor_data_offset
    std::uint64_t byte_size = 0;   // Exact validated byte size
    std::uint64_t num_elements = 0;
};

struct GgufLimits {
    std::uint64_t max_tensors = 1'000'000;
    std::uint64_t max_metadata_kv = 1'000'000;
    std::uint64_t max_string_bytes = 1024 * 1024;
    std::uint64_t max_array_elements = 10'000'000;
    std::uint32_t max_array_depth = 8;
    std::uint32_t max_alignment = 65536;
};

class GgufFile {
public:
    GgufFile() = default;

    // Zero-copy open via POSIX mmap.
    static bool open(const std::string& path,
                     GgufFile& out,
                     std::string& err,
                     const GgufLimits& limits = {});

    // Zero-copy parse directly over a caller-owned byte buffer (used by mmap & fuzzers).
    static bool parse(std::span<const std::uint8_t> buf,
                      GgufFile& out,
                      std::string& err,
                      const GgufLimits& limits = {});

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint32_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] std::uint64_t tensor_data_offset() const noexcept { return tensor_data_offset_; }
    [[nodiscard]] const std::unordered_map<std::string, GgufMetadataValue>& metadata() const noexcept {
        return metadata_;
    }
    [[nodiscard]] const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }

    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;
    // Returns a zero-copy span directly into the mapped file (or backing buffer).
    [[nodiscard]] std::span<const std::uint8_t> tensor_data(std::string_view name) const noexcept;

private:
    MmapFile mmap_;
    std::span<const std::uint8_t> view_;
    std::uint32_t version_ = 0;
    std::uint32_t alignment_ = 32;
    std::uint64_t tensor_data_offset_ = 0;
    std::unordered_map<std::string, GgufMetadataValue> metadata_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

// ============================================================================
// Safetensors zero-copy metadata & tensor reader
// ============================================================================

enum class SafetensorsDtype {
    BOOL,
    U8,
    I8,
    F8_E5M2,
    F8_E4M3,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
};

struct SafetensorsTensorInfo {
    std::string name;
    SafetensorsDtype dtype = SafetensorsDtype::F32;
    std::vector<std::uint64_t> shape;
    std::uint64_t data_begin = 0;  // Relative to tensor_data_offset
    std::uint64_t data_end = 0;
    std::uint64_t num_elements = 0;
    [[nodiscard]] std::uint64_t byte_size() const noexcept { return data_end - data_begin; }
};

struct SafetensorsLimits {
    std::uint64_t max_header_bytes = 100ULL * 1024ULL * 1024ULL;
    std::size_t max_tensors = 1'000'000;
    std::size_t max_dims = 8;
    std::size_t max_json_depth = 16;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;

    // Zero-copy open via POSIX mmap.
    static bool open(const std::string& path,
                     SafetensorsFile& out,
                     std::string& err,
                     const SafetensorsLimits& limits = {});

    // Zero-copy parse directly over a caller-owned byte buffer (used by mmap & fuzzers).
    static bool parse(std::span<const std::uint8_t> buf,
                      SafetensorsFile& out,
                      std::string& err,
                      const SafetensorsLimits& limits = {});

    [[nodiscard]] std::uint64_t header_size() const noexcept { return header_size_; }
    [[nodiscard]] std::uint64_t tensor_data_offset() const noexcept { return 8ULL + header_size_; }
    [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept {
        return metadata_;
    }
    [[nodiscard]] const std::vector<SafetensorsTensorInfo>& tensors() const noexcept {
        return tensors_;
    }

    [[nodiscard]] const SafetensorsTensorInfo* find_tensor(std::string_view name) const noexcept;
    // Returns a zero-copy span directly into the mapped file (or backing buffer).
    [[nodiscard]] std::span<const std::uint8_t> tensor_data(std::string_view name) const noexcept;

private:
    MmapFile mmap_;
    std::span<const std::uint8_t> view_;
    std::uint64_t header_size_ = 0;
    std::unordered_map<std::string, std::string> metadata_;
    std::vector<SafetensorsTensorInfo> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

// Utility helpers for dtype byte sizes.
[[nodiscard]] std::size_t safetensors_dtype_size(SafetensorsDtype dt) noexcept;

}  // namespace infer
