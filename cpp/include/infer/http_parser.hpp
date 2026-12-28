#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infer {

struct HttpParseLimits {
    std::size_t max_header_bytes = 16 * 1024;       // request line + headers -> 431
    std::size_t max_body_bytes = 1024 * 1024;       // decoded body -> 413
    std::size_t max_header_count = 100;
};

enum class HttpParseStatus { Incomplete, Complete, Error };

struct HttpParsedRequest {
    HttpParseStatus status = HttpParseStatus::Incomplete;
    int error_status = 0;            // 400, 413, 431, 501, 505 when Error
    const char* error_reason = "";
    const char* error_message = "";
    std::string method;
    std::string target;
    std::string version;
    std::string header_block;        // raw bytes before the terminating CRLFCRLF
    std::string body;                // decoded body (chunked bodies are de-chunked)
    bool keep_alive = true;
    bool chunked = false;
    std::size_t consumed = 0;        // bytes of the input that form this request
};

// Incremental, allocation-bounded HTTP/1.x request parser. `buf` holds all bytes
// received so far for the connection (possibly a partial or pipelined stream).
// Never reads outside `buf`; never buffers more than the configured limits.
HttpParsedRequest parse_http_request(std::string_view buf, const HttpParseLimits& limits = {});

// Strict JSON validation + extraction of the /v1/completions fields.
struct CompletionRequestJson {
    bool valid = false;          // syntactically valid JSON object within limits
    bool too_deep = false;       // nesting exceeded max_depth
    std::string error;
    bool has_prompt = false;
    bool prompt_is_string = false;  // false when "prompt" is present but not a JSON string
    std::string prompt;
    bool has_max_tokens = false;
    bool max_tokens_valid = false;  // non-negative integer literal
    std::uint64_t max_tokens = 0;   // saturated at UINT64_MAX
    bool has_stream = false;
    bool stream = false;
    bool has_temperature = false;
    bool temperature_valid = false;
    double temperature = 0.0;
    bool has_top_k = false;
    bool top_k_valid = false;
    std::uint64_t top_k = 0;
    bool has_top_p = false;
    bool top_p_valid = false;
    double top_p = 1.0;
    bool has_repetition_penalty = false;
    bool repetition_penalty_valid = false;
    double repetition_penalty = 1.0;
    bool has_stop = false;
    bool stop_valid = false;
    std::vector<std::string> stop_sequences;
    bool has_seed = false;
    bool seed_valid = false;
    std::uint64_t seed = 0;
};

CompletionRequestJson parse_completion_json(std::string_view body, std::size_t max_depth = 64);

// Validates that `body` is exactly one well-formed JSON value (depth bounded).
bool json_is_valid(std::string_view body, std::size_t max_depth = 64);

}  // namespace infer
