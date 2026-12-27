// libFuzzer harness for the zero-copy GGUF v2/v3 metadata & tensor parser.
#include "infer/model_loader.hpp"

#include <cstdint>
#include <span>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > 2 * 1024 * 1024) return 0;
    infer::GgufFile f;
    std::string err;
    infer::GgufLimits lim;
    lim.max_tensors = 4096;
    lim.max_metadata_kv = 4096;
    lim.max_array_elements = 4096;
    if (infer::GgufFile::parse({data, size}, f, err, lim)) {
        for (const auto& t : f.tensors()) {
            auto span = f.tensor_data(t.name);
            if (span.size() != t.byte_size) __builtin_trap();
            if (!span.empty()) {
                volatile std::uint8_t b = span.front() ^ span.back();
                (void)b;
            }
        }
    }
    return 0;
}
