// libFuzzer harness for the HTTP/1.x request parser (and chunked decoder).
#include "infer/http_parser.hpp"
#include <cstdint>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > 2 * 1024 * 1024) return 0;
    std::string_view buf(reinterpret_cast<const char*>(data), size);
    infer::HttpParseLimits lim;
    // Exercise small limits too so the 413/431 paths are hit often.
    if (size > 0 && (data[0] & 1)) {
        lim.max_header_bytes = 256;
        lim.max_body_bytes = 1024;
        lim.max_header_count = 8;
    }
    std::size_t off = 0;
    for (int i = 0; i < 16 && off <= buf.size(); ++i) {
        auto r = infer::parse_http_request(buf.substr(off), lim);
        if (r.status != infer::HttpParseStatus::Complete) break;
        if (r.consumed == 0 || r.consumed > buf.size() - off) __builtin_trap();  // must make progress
        if (r.body.size() > lim.max_body_bytes) __builtin_trap();
        off += r.consumed;
    }
    return 0;
}
