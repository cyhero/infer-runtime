#include "infer/model_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>

namespace infer {

namespace {

inline bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_align_up_u64(std::uint64_t value,
                                 std::uint64_t alignment,
                                 std::uint64_t& out) noexcept {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return false;
    }
    const std::uint64_t rem = value & (alignment - 1);
    if (rem == 0) {
        out = value;
        return true;
    }
    return checked_add_u64(value, alignment - rem, out);
}

class ByteReader {
public:
    explicit ByteReader(std::span<const std::uint8_t> buf) noexcept : buf_(buf) {}

    [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return buf_.size() - pos_; }

    bool read_bytes(void* dst, std::size_t n) noexcept {
        if (n > remaining()) {
            return false;
        }
        if (n > 0) {
            std::memcpy(dst, buf_.data() + pos_, n);
            pos_ += n;
        }
        return true;
    }

    template <typename T>
    bool read_le(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > remaining()) {
            return false;
        }
        std::memcpy(&out, buf_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    bool read_gguf_string(std::string& out, std::uint64_t max_bytes, std::string& err) {
        std::uint64_t len = 0;
        if (!read_le(len)) {
            err = "truncated GGUF string length";
            return false;
        }
        if (len > max_bytes) {
            err = "GGUF string length exceeds limit";
            return false;
        }
        if (len > remaining()) {
            err = "truncated GGUF string payload";
            return false;
        }
        out.assign(reinterpret_cast<const char*>(buf_.data() + pos_), static_cast<std::size_t>(len));
        pos_ += static_cast<std::size_t>(len);
        return true;
    }

private:
    std::span<const std::uint8_t> buf_;
    std::size_t pos_ = 0;
};

struct GgmlTypeTraits {
    std::uint64_t block_size = 0;
    std::uint64_t type_size = 0;
};

bool ggml_type_traits(GgmlType t, GgmlTypeTraits& out) noexcept {
    switch (t) {
        case GgmlType::F32:  out = {1, 4}; return true;
        case GgmlType::F16:  out = {1, 2}; return true;
        case GgmlType::BF16: out = {1, 2}; return true;
        case GgmlType::F64:  out = {1, 8}; return true;
        case GgmlType::I8:   out = {1, 1}; return true;
        case GgmlType::I16:  out = {1, 2}; return true;
        case GgmlType::I32:  out = {1, 4}; return true;
        case GgmlType::I64:  out = {1, 8}; return true;
        case GgmlType::Q4_0: out = {32, 18}; return true;
        case GgmlType::Q4_1: out = {32, 20}; return true;
        case GgmlType::Q5_0: out = {32, 22}; return true;
        case GgmlType::Q5_1: out = {32, 24}; return true;
        case GgmlType::Q8_0: out = {32, 34}; return true;
        case GgmlType::Q8_1: out = {32, 36}; return true;
        case GgmlType::Q2_K: out = {256, 84}; return true;
        case GgmlType::Q3_K: out = {256, 110}; return true;
        case GgmlType::Q4_K: out = {256, 144}; return true;
        case GgmlType::Q5_K: out = {256, 176}; return true;
        case GgmlType::Q6_K: out = {256, 210}; return true;
        case GgmlType::Q8_K: out = {256, 292}; return true;
    }
    return false;
}

std::size_t gguf_min_value_bytes(GgufValueType vt) noexcept {
    switch (vt) {
        case GgufValueType::Uint8:
        case GgufValueType::Int8:
        case GgufValueType::Bool:    return 1;
        case GgufValueType::Uint16:
        case GgufValueType::Int16:   return 2;
        case GgufValueType::Uint32:
        case GgufValueType::Int32:
        case GgufValueType::Float32: return 4;
        case GgufValueType::Uint64:
        case GgufValueType::Int64:
        case GgufValueType::Float64:
        case GgufValueType::String:  return 8;
        case GgufValueType::Array:   return 12;
    }
    return 0;
}

bool parse_gguf_value(ByteReader& r,
                      GgufValueType vt,
                      GgufMetadataValue& out,
                      const GgufLimits& limits,
                      std::uint32_t depth,
                      std::string& err) {
    out.type = vt;
    switch (vt) {
        case GgufValueType::Uint8: {
            std::uint8_t v = 0;
            if (!r.read_le(v)) { err = "truncated uint8"; return false; }
            out.value = static_cast<std::uint64_t>(v);
            return true;
        }
        case GgufValueType::Int8: {
            std::int8_t v = 0;
            if (!r.read_le(v)) { err = "truncated int8"; return false; }
            out.value = static_cast<std::int64_t>(v);
            return true;
        }
        case GgufValueType::Uint16: {
            std::uint16_t v = 0;
            if (!r.read_le(v)) { err = "truncated uint16"; return false; }
            out.value = static_cast<std::uint64_t>(v);
            return true;
        }
        case GgufValueType::Int16: {
            std::int16_t v = 0;
            if (!r.read_le(v)) { err = "truncated int16"; return false; }
            out.value = static_cast<std::int64_t>(v);
            return true;
        }
        case GgufValueType::Uint32: {
            std::uint32_t v = 0;
            if (!r.read_le(v)) { err = "truncated uint32"; return false; }
            out.value = static_cast<std::uint64_t>(v);
            return true;
        }
        case GgufValueType::Int32: {
            std::int32_t v = 0;
            if (!r.read_le(v)) { err = "truncated int32"; return false; }
            out.value = static_cast<std::int64_t>(v);
            return true;
        }
        case GgufValueType::Float32: {
            float v = 0.0f;
            if (!r.read_le(v)) { err = "truncated float32"; return false; }
            out.value = static_cast<double>(v);
            return true;
        }
        case GgufValueType::Bool: {
            std::uint8_t v = 0;
            if (!r.read_le(v)) { err = "truncated bool"; return false; }
            if (v > 1) { err = "invalid GGUF bool value"; return false; }
            out.value = (v != 0);
            return true;
        }
        case GgufValueType::String: {
            std::string s;
            if (!r.read_gguf_string(s, limits.max_string_bytes, err)) {
                return false;
            }
            out.value = std::move(s);
            return true;
        }
        case GgufValueType::Uint64: {
            std::uint64_t v = 0;
            if (!r.read_le(v)) { err = "truncated uint64"; return false; }
            out.value = v;
            return true;
        }
        case GgufValueType::Int64: {
            std::int64_t v = 0;
            if (!r.read_le(v)) { err = "truncated int64"; return false; }
            out.value = v;
            return true;
        }
        case GgufValueType::Float64: {
            double v = 0.0;
            if (!r.read_le(v)) { err = "truncated float64"; return false; }
            out.value = v;
            return true;
        }
        case GgufValueType::Array: {
            if (depth >= limits.max_array_depth) {
                err = "GGUF array nesting exceeds max depth";
                return false;
            }
            std::uint32_t elem_type_raw = 0;
            std::uint64_t count = 0;
            if (!r.read_le(elem_type_raw) || !r.read_le(count)) {
                err = "truncated GGUF array header";
                return false;
            }
            const auto elem_type = static_cast<GgufValueType>(elem_type_raw);
            const std::size_t min_elem = gguf_min_value_bytes(elem_type);
            if (min_elem == 0) {
                err = "unknown GGUF array element type";
                return false;
            }
            if (count > limits.max_array_elements) {
                err = "GGUF array element count exceeds limit";
                return false;
            }
            if (count > r.remaining() / min_elem) {
                err = "GGUF array element count exceeds remaining bytes";
                return false;
            }
            std::vector<GgufMetadataValue> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                GgufMetadataValue elem;
                if (!parse_gguf_value(r, elem_type, elem, limits, depth + 1, err)) {
                    return false;
                }
                arr.push_back(std::move(elem));
            }
            out.value = std::move(arr);
            return true;
        }
    }
    err = "unknown GGUF metadata value type";
    return false;
}

}  // namespace

// ============================================================================
// MmapFile
// ============================================================================

MmapFile::~MmapFile() {
    close();
}

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(other.data_), size_(other.size_), fd_(other.fd_), opened_(other.opened_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
    other.opened_ = false;
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        fd_ = other.fd_;
        opened_ = other.opened_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.fd_ = -1;
        other.opened_ = false;
    }
    return *this;
}

void MmapFile::close() noexcept {
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<std::uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    data_ = nullptr;
    size_ = 0;
    fd_ = -1;
    opened_ = false;
}

bool MmapFile::open(const std::string& path, MmapFile& out, std::string& err) {
    out.close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        err = "failed to open file: " + std::string(std::strerror(errno));
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = "fstat failed: " + std::string(std::strerror(errno));
        ::close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "refusing to mmap non-regular file";
        ::close(fd);
        return false;
    }
    if (st.st_size < 0) {
        err = "negative file size";
        ::close(fd);
        return false;
    }
    const auto sz = static_cast<std::size_t>(st.st_size);
    if (sz == 0) {
        out.fd_ = fd;
        out.data_ = nullptr;
        out.size_ = 0;
        out.opened_ = true;
        return true;
    }
    void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        err = "mmap failed: " + std::string(std::strerror(errno));
        ::close(fd);
        return false;
    }
    out.fd_ = fd;
    out.data_ = static_cast<const std::uint8_t*>(mapped);
    out.size_ = sz;
    out.opened_ = true;
    return true;
}

// ============================================================================
// GgufFile
// ============================================================================

bool GgufFile::open(const std::string& path,
                    GgufFile& out,
                    std::string& err,
                    const GgufLimits& limits) {
    MmapFile mf;
    if (!MmapFile::open(path, mf, err)) {
        return false;
    }
    GgufFile parsed;
    if (!parse(mf.bytes(), parsed, err, limits)) {
        return false;
    }
    parsed.mmap_ = std::move(mf);
    parsed.view_ = parsed.mmap_.bytes();
    out = std::move(parsed);
    return true;
}

bool GgufFile::parse(std::span<const std::uint8_t> buf,
                     GgufFile& out,
                     std::string& err,
                     const GgufLimits& limits) {
    out = GgufFile{};
    out.view_ = buf;

    if (buf.size() < 24) {
        err = "GGUF file too small for header";
        return false;
    }
    ByteReader r(buf);

    std::uint8_t magic[4]{};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "invalid GGUF magic";
        return false;
    }

    std::uint32_t version = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
    if (!r.read_le(version) || !r.read_le(tensor_count) || !r.read_le(kv_count)) {
        err = "truncated GGUF header";
        return false;
    }
    if (version != 2 && version != 3) {
        err = "unsupported GGUF version (only v2 and v3 supported)";
        return false;
    }
    if (tensor_count > limits.max_tensors) {
        err = "GGUF tensor_count exceeds limit";
        return false;
    }
    if (kv_count > limits.max_metadata_kv) {
        err = "GGUF metadata_kv_count exceeds limit";
        return false;
    }
    if (kv_count > r.remaining() / 13ULL) {
        err = "GGUF metadata_kv_count exceeds remaining file bytes";
        return false;
    }
    if (tensor_count > r.remaining() / 32ULL) {
        err = "GGUF tensor_count exceeds remaining file bytes";
        return false;
    }

    out.version_ = version;
    out.metadata_.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(kv_count, 4096)));

    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!r.read_gguf_string(key, limits.max_string_bytes, err)) {
            return false;
        }
        if (key.empty()) {
            err = "empty GGUF metadata key";
            return false;
        }
        std::uint32_t vtype_raw = 0;
        if (!r.read_le(vtype_raw)) {
            err = "truncated GGUF metadata value type";
            return false;
        }
        GgufMetadataValue val;
        if (!parse_gguf_value(r, static_cast<GgufValueType>(vtype_raw), val, limits, 0, err)) {
            return false;
        }
        if (!out.metadata_.emplace(std::move(key), std::move(val)).second) {
            err = "duplicate GGUF metadata key";
            return false;
        }
    }

    out.alignment_ = 32;
    if (auto it = out.metadata_.find("general.alignment"); it != out.metadata_.end()) {
        std::uint64_t align_val = 0;
        if (const auto* u = std::get_if<std::uint64_t>(&it->second.value)) {
            align_val = *u;
        } else if (const auto* s = std::get_if<std::int64_t>(&it->second.value); s && *s > 0) {
            align_val = static_cast<std::uint64_t>(*s);
        } else {
            err = "invalid general.alignment metadata type";
            return false;
        }
        if (align_val == 0 || align_val > limits.max_alignment ||
            (align_val & (align_val - 1)) != 0) {
            err = "general.alignment must be a power of 2 within limits";
            return false;
        }
        out.alignment_ = static_cast<std::uint32_t>(align_val);
    }

    out.tensors_.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(tensor_count, 4096)));
    out.tensor_index_.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(tensor_count, 4096)));

    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo info;
        if (!r.read_gguf_string(info.name, 4096, err)) {
            return false;
        }
        if (info.name.empty()) {
            err = "empty GGUF tensor name";
            return false;
        }
        if (out.tensor_index_.find(info.name) != out.tensor_index_.end()) {
            err = "duplicate GGUF tensor name";
            return false;
        }
        std::uint32_t n_dims = 0;
        if (!r.read_le(n_dims)) {
            err = "truncated GGUF tensor n_dims";
            return false;
        }
        if (n_dims == 0 || n_dims > 4) {
            err = "GGUF tensor n_dims out of range [1, 4]";
            return false;
        }
        info.dims.resize(n_dims);
        std::uint64_t num_elements = 1;
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!r.read_le(dim)) {
                err = "truncated GGUF tensor dim";
                return false;
            }
            if (dim == 0) {
                err = "GGUF tensor dimension must be >= 1";
                return false;
            }
            if (!checked_mul_u64(num_elements, dim, num_elements)) {
                err = "GGUF tensor element count overflow";
                return false;
            }
            info.dims[d] = dim;
        }

        std::uint32_t type_raw = 0;
        std::uint64_t offset = 0;
        if (!r.read_le(type_raw) || !r.read_le(offset)) {
            err = "truncated GGUF tensor type/offset";
            return false;
        }
        info.type = static_cast<GgmlType>(type_raw);
        GgmlTypeTraits traits{};
        if (!ggml_type_traits(info.type, traits)) {
            err = "unknown GGML tensor type";
            return false;
        }
        if ((info.dims[0] % traits.block_size) != 0) {
            err = "GGUF quantized tensor inner dimension not divisible by block_size";
            return false;
        }
        const std::uint64_t num_blocks = num_elements / traits.block_size;
        std::uint64_t byte_size = 0;
        if (!checked_mul_u64(num_blocks, traits.type_size, byte_size)) {
            err = "GGUF tensor byte size overflow";
            return false;
        }
        if ((offset % out.alignment_) != 0) {
            err = "GGUF tensor offset not aligned to general.alignment";
            return false;
        }

        info.offset = offset;
        info.byte_size = byte_size;
        info.num_elements = num_elements;
        out.tensor_index_.emplace(info.name, out.tensors_.size());
        out.tensors_.push_back(std::move(info));
    }

    std::uint64_t data_offset = 0;
    if (!checked_align_up_u64(static_cast<std::uint64_t>(r.pos()), out.alignment_, data_offset)) {
        err = "GGUF tensor_data_offset overflow";
        return false;
    }
    if (data_offset > buf.size()) {
        err = "GGUF tensor_data_offset beyond end of file";
        return false;
    }
    out.tensor_data_offset_ = data_offset;

    struct Interval {
        std::uint64_t begin;
        std::uint64_t end;
    };
    std::vector<Interval> intervals;
    intervals.reserve(out.tensors_.size());

    for (const auto& t : out.tensors_) {
        std::uint64_t abs_begin = 0;
        std::uint64_t abs_end = 0;
        if (!checked_add_u64(out.tensor_data_offset_, t.offset, abs_begin) ||
            !checked_add_u64(abs_begin, t.byte_size, abs_end)) {
            err = "GGUF tensor offset + size overflow";
            return false;
        }
        if (abs_end > buf.size()) {
            err = "GGUF tensor data extends past end of file";
            return false;
        }
        intervals.push_back({abs_begin, abs_end});
    }

    std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    for (std::size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].begin < intervals[i - 1].end) {
            err = "overlapping GGUF tensors detected";
            return false;
        }
    }

    return true;
}

const GgufTensorInfo* GgufFile::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

std::span<const std::uint8_t> GgufFile::tensor_data(std::string_view name) const noexcept {
    const auto* t = find_tensor(name);
    if (!t) {
        return {};
    }
    const std::size_t abs_begin = static_cast<std::size_t>(tensor_data_offset_ + t->offset);
    const std::size_t sz = static_cast<std::size_t>(t->byte_size);
    if (abs_begin > view_.size() || sz > view_.size() - abs_begin) {
        return {};
    }
    return view_.subspan(abs_begin, sz);
}

}  // namespace infer
