// libFuzzer harness for strict JSON validation and /v1/completions field extraction.
#include "infer/http_parser.hpp"
#include <cstdint>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > 2 * 1024 * 1024) return 0;
    std::string_view body(reinterpret_cast<const char*>(data), size);
    auto r = infer::parse_completion_json(body);
    (void)infer::json_is_valid(body);
    (void)infer::parse_completion_json(body, 8);
    if (r.valid && r.has_prompt && r.prompt.size() > size) __builtin_trap();
    return 0;
}
