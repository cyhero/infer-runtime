#include "infer/http_parser.hpp"

#include <limits>

namespace infer {

namespace {

HttpParsedRequest make_error(int status, const char* reason, const char* msg) {
    HttpParsedRequest r;
    r.status = HttpParseStatus::Error;
    r.error_status = status;
    r.error_reason = reason;
    r.error_message = msg;
    r.keep_alive = false;
    return r;
}

bool is_tchar(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*': case '+':
        case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

std::string_view trim_ows(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
        if (x != y) return false;
    }
    return true;
}

bool icontains_token(std::string_view list, std::string_view token) {
    // comma separated list, case-insensitive token match
    std::size_t pos = 0;
    while (pos <= list.size()) {
        std::size_t comma = list.find(',', pos);
        if (comma == std::string_view::npos) comma = list.size();
        if (iequals(trim_ows(list.substr(pos, comma - pos)), token)) return true;
        pos = comma + 1;
    }
    return false;
}

// Finds CRLF starting at `from`. Returns npos if not found.
std::size_t find_crlf(std::string_view s, std::size_t from) {
    return s.find("\r\n", from);
}

}  // namespace

HttpParsedRequest parse_http_request(std::string_view buf, const HttpParseLimits& limits) {
    HttpParsedRequest out;

    // Tolerate (and skip) stray CRLFs before a request line (RFC 9112 2.2).
    std::size_t lead = 0;
    while (buf.size() - lead >= 2 && buf[lead] == '\r' && buf[lead + 1] == '\n') lead += 2;
    if (lead > 0) {
        buf.remove_prefix(lead);
    }

    const std::size_t hdr_end = buf.find("\r\n\r\n");
    if (hdr_end == std::string_view::npos) {
        if (buf.size() > limits.max_header_bytes) {
            return make_error(431, "Request Header Fields Too Large", "request headers exceed limit");
        }
        // Bare LF header terminators are not accepted, but do not hang forever on them:
        // they are simply treated as part of the header bytes and bounded by the limit.
        return out;
    }
    if (hdr_end + 4 > limits.max_header_bytes) {
        return make_error(431, "Request Header Fields Too Large", "request headers exceed limit");
    }

    const std::string_view head = buf.substr(0, hdr_end);
    // Reject bare CR / LF / NUL / control chars inside the header block.
    for (std::size_t i = 0; i < head.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(head[i]);
        if (c == '\r') {
            if (i + 1 >= head.size() || head[i + 1] != '\n') {
                return make_error(400, "Bad Request", "bare CR in headers");
            }
            ++i;
            continue;
        }
        if (c == '\n') {
            return make_error(400, "Bad Request", "bare LF in headers");
        }
        if ((c < 0x20 && c != '\t') || c == 0x7f) {
            return make_error(400, "Bad Request", "control character in headers");
        }
    }

    const std::size_t line_end = head.find("\r\n");
    const std::string_view req_line = (line_end == std::string_view::npos) ? head : head.substr(0, line_end);

    // Request line: METHOD SP target SP HTTP/1.x  (single spaces, no leading/trailing)
    const std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        return make_error(400, "Bad Request", "malformed request line");
    }
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 == sp1 + 1) {
        return make_error(400, "Bad Request", "malformed request line");
    }
    const std::string_view method = req_line.substr(0, sp1);
    const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view version = req_line.substr(sp2 + 1);
    for (unsigned char c : method) {
        if (!is_tchar(c)) return make_error(400, "Bad Request", "invalid method");
    }
    for (unsigned char c : target) {
        if (c <= 0x20 || c == 0x7f) return make_error(400, "Bad Request", "invalid request target");
    }
    if (version.find(' ') != std::string_view::npos) {
        return make_error(400, "Bad Request", "malformed request line");
    }
    if (version != "HTTP/1.1" && version != "HTTP/1.0") {
        if (version.size() >= 5 && version.substr(0, 5) == "HTTP/") {
            return make_error(505, "HTTP Version Not Supported", "unsupported HTTP version");
        }
        return make_error(400, "Bad Request", "malformed HTTP version");
    }

    bool keep_alive = (version == "HTTP/1.1");
    bool have_cl = false;
    std::uint64_t content_length = 0;
    bool have_te = false;
    bool te_chunked = false;
    bool conn_close = false;
    std::size_t header_count = 0;

    std::size_t pos = (line_end == std::string_view::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        std::size_t eol = find_crlf(head, pos);
        if (eol == std::string_view::npos) eol = head.size();
        const std::string_view line = head.substr(pos, eol - pos);
        pos = eol + 2;
        if (line.empty()) {
            return make_error(400, "Bad Request", "empty header line");
        }
        if (line.front() == ' ' || line.front() == '\t') {
            return make_error(400, "Bad Request", "obsolete line folding");
        }
        if (++header_count > limits.max_header_count) {
            return make_error(431, "Request Header Fields Too Large", "too many header fields");
        }
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            return make_error(400, "Bad Request", "malformed header field");
        }
        const std::string_view name = line.substr(0, colon);
        for (unsigned char c : name) {
            if (!is_tchar(c)) return make_error(400, "Bad Request", "invalid header field name");
        }
        const std::string_view value = trim_ows(line.substr(colon + 1));

        if (iequals(name, "content-length")) {
            if (value.empty()) {
                return make_error(400, "Bad Request", "empty Content-Length");
            }
            // A list of identical values is allowed; anything else is rejected.
            std::uint64_t parsed = 0;
            std::size_t p = 0;
            bool first = true;
            while (p <= value.size()) {
                std::size_t comma = value.find(',', p);
                if (comma == std::string_view::npos) comma = value.size();
                const std::string_view part = trim_ows(value.substr(p, comma - p));
                if (part.empty()) {
                    return make_error(400, "Bad Request", "invalid Content-Length");
                }
                std::uint64_t v = 0;
                for (unsigned char c : part) {
                    if (c < '0' || c > '9') {
                        return make_error(400, "Bad Request", "invalid Content-Length");
                    }
                    const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
                    if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
                        return make_error(400, "Bad Request", "Content-Length overflow");
                    }
                    v = v * 10 + d;
                }
                if (!first && v != parsed) {
                    return make_error(400, "Bad Request", "conflicting Content-Length values");
                }
                parsed = v;
                first = false;
                p = comma + 1;
            }
            if (have_cl && parsed != content_length) {
                return make_error(400, "Bad Request", "conflicting Content-Length values");
            }
            have_cl = true;
            content_length = parsed;
        } else if (iequals(name, "transfer-encoding")) {
            have_te = true;
            // Only a single "chunked" coding is supported.
            if (!iequals(value, "chunked")) {
                return make_error(501, "Not Implemented", "unsupported Transfer-Encoding");
            }
            if (te_chunked) {
                return make_error(400, "Bad Request", "duplicate Transfer-Encoding");
            }
            te_chunked = true;
        } else if (iequals(name, "connection")) {
            if (icontains_token(value, "close")) {
                conn_close = true;
                keep_alive = false;
            } else if (icontains_token(value, "keep-alive")) {
                keep_alive = true;
            }
        }
    }
    (void)conn_close;
    if (have_te && have_cl) {
        return make_error(400, "Bad Request", "both Content-Length and Transfer-Encoding present");
    }
    if (te_chunked && version == "HTTP/1.0") {
        return make_error(400, "Bad Request", "chunked Transfer-Encoding not allowed in HTTP/1.0");
    }

    const std::size_t body_start = hdr_end + 4;
    std::size_t consumed = 0;
    std::string body;

    if (te_chunked) {
        std::size_t p = body_start;
        for (;;) {
            const std::size_t eol = buf.find("\r\n", p);
            if (eol == std::string_view::npos) {
                if (buf.size() - p > 1024) {
                    return make_error(400, "Bad Request", "chunk size line too long");
                }
                if (buf.size() - body_start > limits.max_body_bytes + 64 * 1024) {
                    return make_error(413, "Payload Too Large", "chunked body exceeds limit");
                }
                return out;
            }
            std::string_view size_line = buf.substr(p, eol - p);
            const std::size_t semi = size_line.find(';');
            if (semi != std::string_view::npos) size_line = size_line.substr(0, semi);
            size_line = trim_ows(size_line);
            if (size_line.empty() || size_line.size() > 16) {
                return make_error(400, "Bad Request", "invalid chunk size");
            }
            std::uint64_t chunk_size = 0;
            for (unsigned char c : size_line) {
                std::uint64_t d;
                if (c >= '0' && c <= '9') d = static_cast<std::uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f') d = static_cast<std::uint64_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') d = static_cast<std::uint64_t>(c - 'A' + 10);
                else return make_error(400, "Bad Request", "invalid chunk size");
                if (chunk_size > (std::numeric_limits<std::uint64_t>::max() >> 4)) {
                    return make_error(400, "Bad Request", "chunk size overflow");
                }
                chunk_size = (chunk_size << 4) | d;
            }
            p = eol + 2;
            if (chunk_size == 0) {
                // Trailers: read until empty line.
                for (;;) {
                    if (p + 2 <= buf.size() && buf[p] == '\r' && buf[p + 1] == '\n') {
                        p += 2;
                        consumed = p;
                        break;
                    }
                    const std::size_t te = buf.find("\r\n", p);
                    if (te == std::string_view::npos) {
                        if (buf.size() - body_start > limits.max_body_bytes + 64 * 1024) {
                            return make_error(431, "Request Header Fields Too Large", "trailers exceed limit");
                        }
                        return out;
                    }
                    const std::string_view trailer = buf.substr(p, te - p);
                    if (trailer.empty() || trailer.find(':') == std::string_view::npos) {
                        return make_error(400, "Bad Request", "malformed trailer");
                    }
                    p = te + 2;
                    if (p - body_start > limits.max_body_bytes + 64 * 1024) {
                        return make_error(431, "Request Header Fields Too Large", "trailers exceed limit");
                    }
                }
                break;
            }
            if (chunk_size > limits.max_body_bytes || body.size() + chunk_size > limits.max_body_bytes) {
                return make_error(413, "Payload Too Large", "request body exceeds limit");
            }
            if (buf.size() - p < chunk_size + 2) {
                return out;  // need more data
            }
            if (buf[p + chunk_size] != '\r' || buf[p + chunk_size + 1] != '\n') {
                return make_error(400, "Bad Request", "chunk data not terminated by CRLF");
            }
            body.append(buf.substr(p, static_cast<std::size_t>(chunk_size)));
            p += static_cast<std::size_t>(chunk_size) + 2;
        }
    } else {
        if (content_length > limits.max_body_bytes) {
            return make_error(413, "Payload Too Large", "request body exceeds limit");
        }
        const std::size_t need = body_start + static_cast<std::size_t>(content_length);
        if (buf.size() < need) {
            return out;
        }
        body.assign(buf.substr(body_start, static_cast<std::size_t>(content_length)));
        consumed = need;
    }

    out.status = HttpParseStatus::Complete;
    out.method.assign(method);
    out.target.assign(target);
    out.version.assign(version);
    out.header_block.assign(head);
    out.body = std::move(body);
    out.keep_alive = keep_alive;
    out.chunked = te_chunked;
    out.consumed = consumed + lead;
    return out;
}

}  // namespace infer
