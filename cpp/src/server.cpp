#include "infer/server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <algorithm>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/epoll.h>
#include <sys/eventfd.h>
#endif

namespace infer {

namespace {

bool set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) {
        return false;
    }
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string extract_json_string(const std::string& body, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    auto pos = body.find(needle);
    if (pos == std::string::npos) {
        return "";
    }
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return "";
    }
    pos = body.find('"', pos + 1);
    if (pos == std::string::npos) {
        return "";
    }
    std::string val;
    for (std::size_t i = pos + 1; i < body.size(); ++i) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            val.push_back(body[++i]);
        } else if (body[i] == '"') {
            break;
        } else {
            val.push_back(body[i]);
        }
    }
    return val;
}

std::size_t extract_json_uint(const std::string& body,
                              const std::string& key,
                              std::size_t default_val) {
    const std::string needle = "\"" + key + "\"";
    auto pos = body.find(needle);
    if (pos == std::string::npos) {
        return default_val;
    }
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return default_val;
    }
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) {
        ++pos;
    }
    std::size_t val = 0;
    bool found = false;
    while (pos < body.size() && body[pos] >= '0' && body[pos] <= '9') {
        val = val * 10 + static_cast<std::size_t>(body[pos] - '0');
        found = true;
        ++pos;
    }
    return found ? val : default_val;
}

bool extract_json_bool(const std::string& body, const std::string& key, bool default_val) {
    const std::string needle = "\"" + key + "\"";
    auto pos = body.find(needle);
    if (pos == std::string::npos) {
        return default_val;
    }
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return default_val;
    }
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) {
        ++pos;
    }
    if (body.compare(pos, 4, "true") == 0) {
        return true;
    }
    if (body.compare(pos, 5, "false") == 0) {
        return false;
    }
    return default_val;
}

#if defined(__linux__)
class EpollBackend final : public EventLoopBackend {
public:
    EpollBackend() : epfd_(::epoll_create1(EPOLL_CLOEXEC)) {}
    ~EpollBackend() override {
        if (epfd_ >= 0) {
            ::close(epfd_);
        }
    }

    const char* name() const noexcept override { return "epoll"; }

    bool add_fd(int fd, std::uint32_t events) override {
        epoll_event ev{};
        ev.data.fd = fd;
        ev.events = events;
        return ::epoll_ctl(epfd_, EPOLL_CTL_ADD, fd, &ev) == 0;
    }

    bool mod_fd(int fd, std::uint32_t events) override {
        epoll_event ev{};
        ev.data.fd = fd;
        ev.events = events;
        return ::epoll_ctl(epfd_, EPOLL_CTL_MOD, fd, &ev) == 0;
    }

    bool del_fd(int fd) override {
        return ::epoll_ctl(epfd_, EPOLL_CTL_DEL, fd, nullptr) == 0;
    }

    int wait(std::vector<Event>& out, int timeout_ms) override {
        epoll_event raw[128];
        const int n = ::epoll_wait(epfd_, raw, 128, timeout_ms);
        out.clear();
        if (n <= 0) {
            return n;
        }
        out.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            Event e;
            e.fd = raw[i].data.fd;
            e.readable = (raw[i].events & EPOLLIN) != 0;
            e.writable = (raw[i].events & EPOLLOUT) != 0;
            e.error = (raw[i].events & (EPOLLERR | EPOLLHUP)) != 0;
            out.push_back(e);
        }
        return n;
    }

    [[nodiscard]] bool valid() const noexcept { return epfd_ >= 0; }

private:
    int epfd_ = -1;
};
#endif

}  // namespace


bool InferenceServer::start() {
#if !defined(__linux__)
    return false;
#else
    // Writing to a socket whose peer has closed raises SIGPIPE; the io_uring
    // WRITE_FIXED path cannot pass MSG_NOSIGNAL, so ignore it process-wide.
    std::signal(SIGPIPE, SIG_IGN);
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd_ < 0) {
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
    if (!set_nonblocking(listen_fd_)) {
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        return false;
    }
    if (::listen(listen_fd_, 1024) < 0) {
        return false;
    }

    sockaddr_in actual{};
    socklen_t len = sizeof(actual);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&actual), &len) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    }

    if (!scheduler_.model_load_error().empty()) {
        std::cerr << "[infer_server] " << scheduler_.model_load_error() << "\n";
        return false;
    }

    wakeup_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wakeup_fd_ < 0) {
        return false;
    }

    if (cfg_.backend == BackendKind::IoUring) {
        if (start_uring()) {
            use_uring_ = true;
            start_time_ = std::chrono::steady_clock::now();
            scheduler_.start();
            running_.store(true, std::memory_order_release);
            return true;
        }
        // start_uring() records the failure reason in backend_detail_.
        std::cerr << "[infer_server] io_uring backend unavailable (" << backend_detail_
                  << "); falling back to epoll\n";
        backend_detail_ = "epoll (fallback: " + backend_detail_ + ")";
    } else {
        backend_detail_ = "epoll";
    }

    auto ep = std::make_unique<EpollBackend>();
    if (!ep->valid()) {
        return false;
    }
    backend_ = std::move(ep);
    if (!backend_->add_fd(listen_fd_, EPOLLIN) || !backend_->add_fd(wakeup_fd_, EPOLLIN)) {
        return false;
    }

    start_time_ = std::chrono::steady_clock::now();
    scheduler_.start();
    running_.store(true, std::memory_order_release);
    return true;
#endif
}

void InferenceServer::stop() {
    running_.store(false, std::memory_order_release);
    wakeup_loop();
    scheduler_.stop();
}

void InferenceServer::wakeup_loop() {
#if defined(__linux__)
    if (wakeup_fd_ >= 0) {
        const std::uint64_t one = 1;
        const auto ignored = ::write(wakeup_fd_, &one, sizeof(one));
        (void)ignored;
    }
#endif
}

void InferenceServer::serve_forever() {
#if defined(__linux__)
    if (use_uring_) {
        serve_uring();
        return;
    }
    std::vector<EventLoopBackend::Event> events;
    while (running_.load(std::memory_order_acquire)) {
        const int n = backend_->wait(events, 50);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        for (const auto& ev : events) {
            if (ev.fd == listen_fd_) {
                accept_connections();
            } else if (ev.fd == wakeup_fd_) {
                std::uint64_t cnt = 0;
                while (::read(wakeup_fd_, &cnt, sizeof(cnt)) > 0) {
                }
                drain_pending_writes();
            } else {
                if (ev.readable) {
                    handle_read(ev.fd);
                }
                if (conns_.find(ev.fd) != conns_.end() && ev.writable) {
                    handle_write(ev.fd);
                }
                if (conns_.find(ev.fd) != conns_.end() && ev.error) {
                    close_connection(ev.fd);
                }
            }
        }
        drain_pending_writes();
        check_timeouts();
    }
    std::vector<int> fds;
    fds.reserve(conns_.size());
    for (const auto& kv : conns_) {
        fds.push_back(kv.first);
    }
    for (int fd : fds) {
        close_connection(fd);
    }
#endif
}

void InferenceServer::accept_connections() {
#if defined(__linux__)
    for (;;) {
        sockaddr_in cli{};
        socklen_t len = sizeof(cli);
        const int cfd = ::accept4(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len,
                                  SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            break;
        }
        if (conns_.size() >= cfg_.max_connections) {
            ::close(cfd);
            continue;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        Connection c;
        c.fd = cfd;
        c.generation = next_conn_generation_++;
        c.last_activity = std::chrono::steady_clock::now();
        conns_.emplace(cfd, std::move(c));
        backend_->add_fd(cfd, EPOLLIN);
    }
#endif
}

void InferenceServer::close_connection(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
#if defined(__linux__)
    if (use_uring_) {
        uring_close_connection(fd);
        return;
    }
#endif
    if (it->second.in_flight && it->second.active_cancel) {
        // Client disconnected mid-generation: stop decoding at the next step.
        it->second.active_cancel->store(true, std::memory_order_relaxed);
    }
    backend_->del_fd(fd);
    ::close(fd);
    conns_.erase(it);
}

void InferenceServer::enqueue_write(int fd, std::uint64_t generation, std::string data, bool finish_request, bool close_after) {
    {
        std::lock_guard<std::mutex> lock(pending_mu_);
        pending_writes_.push_back(PendingWrite{fd, std::move(data), finish_request, close_after, generation});
    }
    wakeup_loop();
}

void InferenceServer::drain_pending_writes() {
#if defined(__linux__)
    std::vector<PendingWrite> batch;
    {
        std::lock_guard<std::mutex> lock(pending_mu_);
        if (pending_writes_.empty()) {
            return;
        }
        batch.swap(pending_writes_);
    }
    for (auto& pw : batch) {
        auto it = conns_.find(pw.fd);
        if (it == conns_.end()) {
            continue;
        }
        auto& conn = it->second;
        if (conn.generation != pw.generation) {
            // The original client disconnected and the fd number was reused by a
            // new connection; drop the stale completion instead of corrupting it.
            continue;
        }
        conn.write_buf += pw.payload;
        if (pw.finish_request) {
            conn.in_flight = false;
            conn.sse_started = false;
        }
        if (pw.close_after) {
            conn.close_after_write = true;
        }
        handle_write(pw.fd);
    }
#endif
}

void InferenceServer::handle_write(int fd) {
#if defined(__linux__)
    if (use_uring_) {
        uring_flush_writes(fd);
        return;
    }
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;
    while (conn.write_offset < conn.write_buf.size()) {
        const ssize_t n = ::send(fd,
                                 conn.write_buf.data() + conn.write_offset,
                                 conn.write_buf.size() - conn.write_offset,
                                 MSG_NOSIGNAL);
        if (n > 0) {
            conn.write_offset += static_cast<std::size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            backend_->mod_fd(fd, EPOLLIN | EPOLLOUT);
            return;
        } else {
            close_connection(fd);
            return;
        }
    }
    conn.write_buf.clear();
    conn.write_offset = 0;
    if (conn.close_after_write && !conn.in_flight) {
        close_connection(fd);
        return;
    }
    backend_->mod_fd(fd, EPOLLIN);
#endif
}

std::string InferenceServer::build_http_response(int status,
                                                 const char* reason,
                                                 const char* content_type,
                                                 const std::string& body,
                                                 bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
        << "X-Infer-Engine: infer-runtime/0.3.0\r\n\r\n"
        << body;
    return oss.str();
}

void InferenceServer::handle_read(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;

    const std::size_t buf_cap =
        cfg_.parse_limits.max_header_bytes + cfg_.parse_limits.max_body_bytes + 64 * 1024;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            const auto now = std::chrono::steady_clock::now();
            conn.last_activity = now;
            if (!conn.request_pending && !conn.in_flight) {
                conn.request_pending = true;
                conn.request_start = now;
            }
            conn.read_buf.append(buf, static_cast<std::size_t>(n));
            if (conn.read_buf.size() > buf_cap) {
                reject_request(fd, 413, "Payload Too Large", "request exceeds size limit");
                return;
            }
        } else if (n == 0) {
            close_connection(fd);
            return;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_connection(fd);
            return;
        }
    }

    process_read_buffer(fd);
}

void InferenceServer::reject_request(int fd, int status, const char* reason, const std::string& message) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;
    conn.read_buf.clear();
    conn.write_buf += build_http_response(status, reason, "application/json",
                                          "{\"error\":\"" + json_escape(message) + "\"}", false);
    conn.close_after_write = true;
    handle_write(fd);
}

void InferenceServer::check_timeouts() {
    if (conns_.empty()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    auto expired = [&](const Connection& c) {
        if (c.in_flight || c.close_after_write) {
            return false;  // response generation in progress; not the client's fault
        }
        auto ms_since = [&](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration_cast<std::chrono::milliseconds>(now - t).count();
        };
        if (cfg_.idle_timeout_ms > 0 &&
            ms_since(c.last_activity) >= static_cast<long long>(cfg_.idle_timeout_ms)) {
            return true;
        }
        if (c.request_pending) {
            if (cfg_.request_timeout_ms > 0 &&
                ms_since(c.request_start) >= static_cast<long long>(cfg_.request_timeout_ms)) {
                return true;
            }
            const bool headers_done = c.read_buf.find("\r\n\r\n") != std::string::npos;
            if (!headers_done && cfg_.header_timeout_ms > 0 &&
                ms_since(c.request_start) >= static_cast<long long>(cfg_.header_timeout_ms)) {
                return true;
            }
        }
        return false;
    };
    std::vector<int> victims;
    for (const auto& kv : conns_) {
        if (expired(kv.second)) {
            victims.push_back(kv.first);
        }
    }
    for (int fd : victims) {
        auto it = conns_.find(fd);
        if (it == conns_.end()) {
            continue;
        }
        auto& conn = it->second;
        if (conn.write_offset < conn.write_buf.size()) {
            close_connection(fd);  // peer is not reading; drop it
            continue;
        }
        // Best-effort 408, then close once flushed.
        conn.write_buf += build_http_response(408, "Request Timeout", "application/json",
                                              "{\"error\":\"request timeout\"}", false);
        conn.close_after_write = true;
        conn.read_buf.clear();
        handle_write(fd);
    }
}

void InferenceServer::process_read_buffer(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;
    if (conn.in_flight) {
        return;
    }

    while (!conn.in_flight) {
        if (conn.read_buf.empty()) {
            conn.request_pending = false;
            return;
        }
        if (!conn.request_pending) {
            conn.request_pending = true;
            conn.request_start = std::chrono::steady_clock::now();
        }
        HttpParsedRequest req = parse_http_request(conn.read_buf, cfg_.parse_limits);
        if (req.status == HttpParseStatus::Incomplete) {
            return;
        }
        if (req.status == HttpParseStatus::Error) {
            reject_request(fd, req.error_status, req.error_reason, req.error_message);
            return;
        }
        if (req.consumed > conn.read_buf.size()) {
            close_connection(fd);
            return;
        }
        conn.read_buf.erase(0, req.consumed);
        conn.keep_alive = req.keep_alive;
        conn.request_pending = !conn.read_buf.empty();
        conn.request_start = std::chrono::steady_clock::now();

        dispatch_http_request(conn, req.method, req.target, req.header_block, req.body);
        if (conns_.find(fd) == conns_.end()) {
            return;
        }
        if (conn.close_after_write) {
            return;
        }
    }
}

// Strict UTF-8 validation (rejects overlong encodings, UTF-16 surrogates,
// code points above U+10FFFF, stray continuation bytes and truncated sequences).
bool is_valid_utf8(const std::string& s) noexcept {
    std::size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        std::size_t len = 0;
        std::uint32_t cp = 0;
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
        else return false;
        if (i + len > s.size()) return false;
        for (std::size_t k = 1; k < len; ++k) {
            const auto cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000)) return false;
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

void InferenceServer::dispatch_http_request(Connection& conn,
                                            const std::string& method,
                                            const std::string& target,
                                            const std::string& headers,
                                            const std::string& body) {
    if (method == "GET" && target == "/healthz") {
        const auto kv_s = scheduler_.kv_cache().stats();
        const auto up_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"backend\":\"" << backend_name()
            << "\",\"simd\":\"" << active_simd_isa()
            << "\",\"uptime_ms\":" << up_ms
            << ",\"active_sequences\":" << scheduler_.active_sequences()
            << ",\"kv_blocks_used\":" << kv_s.active_blocks
            << ",\"kv_blocks_total\":" << kv_s.total_blocks
            << ",\"model\":\"" << (scheduler_.has_real_model()
                                      ? ("llama/" + scheduler_.model()->quant_mode_name())
                                      : std::string("synthetic"))
            << "\"}";
        conn.write_buf += build_http_response(200, "OK", "application/json", oss.str(), conn.keep_alive);
        conn.close_after_write = !conn.keep_alive;
        handle_write(conn.fd);
        return;
    }

    if (method == "GET" && target.rfind("/v1/metrics", 0) == 0) {
        const auto kv_s = scheduler_.kv_cache().stats();
        const bool want_json =
            (target.find("format=json") != std::string::npos) ||
            (headers.find("application/json") != std::string::npos);
        if (want_json) {
            const std::string payload = scheduler_.metrics().to_json(
                kv_s.active_blocks, kv_s.total_blocks, kv_s.prefix_hit_blocks,
                kv_s.prefix_miss_blocks, kv_s.cow_copies, scheduler_.active_sequences());
            conn.write_buf += build_http_response(200, "OK", "application/json", payload, conn.keep_alive);
        } else {
            const std::string payload = scheduler_.metrics().to_prometheus(
                kv_s.active_blocks, kv_s.total_blocks, kv_s.prefix_hit_blocks,
                kv_s.prefix_miss_blocks, kv_s.cow_copies, scheduler_.active_sequences());
            conn.write_buf += build_http_response(
                200, "OK", "text/plain; version=0.0.4", payload, conn.keep_alive);
        }
        conn.close_after_write = !conn.keep_alive;
        handle_write(conn.fd);
        return;
    }

    if (method == "POST" && target == "/v1/completions") {
        std::size_t max_tokens = 8;
        std::string prompt;
        bool stream = false;
        SamplingParams sampling{};
        if (!body.empty()) {
            const CompletionRequestJson parsed = parse_completion_json(body);
            if (!parsed.valid) {
                const int fd = conn.fd;
                conn.write_buf += build_http_response(
                    400, "Bad Request", "application/json",
                    parsed.too_deep ? "{\"error\":\"JSON nesting too deep\"}"
                                    : "{\"error\":\"invalid JSON body\"}",
                    false);
                conn.close_after_write = true;
                handle_write(fd);
                return;
            }
            if (parsed.has_max_tokens) {
                if (!parsed.max_tokens_valid) {
                    const int fd = conn.fd;
                    conn.write_buf += build_http_response(
                        400, "Bad Request", "application/json",
                        "{\"error\":\"max_tokens must be a non-negative integer\"}", false);
                    conn.close_after_write = true;
                    handle_write(fd);
                    return;
                }
                max_tokens = static_cast<std::size_t>(std::min<std::uint64_t>(parsed.max_tokens, 128));
                if (max_tokens == 0) {
                    max_tokens = 1;
                }
            }
            auto bad_param = [&](const char* msg) {
                const int fd = conn.fd;
                conn.write_buf += build_http_response(
                    400, "Bad Request", "application/json",
                    std::string("{\"error\":\"") + msg + "\"}", false);
                conn.close_after_write = true;
                handle_write(fd);
            };
            if (parsed.has_temperature) {
                if (!parsed.temperature_valid) { bad_param("temperature must be a finite number >= 0"); return; }
                sampling.temperature = static_cast<float>(parsed.temperature);
            }
            if (parsed.has_top_k) {
                if (!parsed.top_k_valid) { bad_param("top_k must be a non-negative integer"); return; }
                sampling.top_k = static_cast<std::int32_t>(parsed.top_k);
            }
            if (parsed.has_top_p) {
                if (!parsed.top_p_valid) { bad_param("top_p must be a finite number in (0, 1]"); return; }
                sampling.top_p = static_cast<float>(parsed.top_p);
            }
            if (parsed.has_repetition_penalty) {
                if (!parsed.repetition_penalty_valid) { bad_param("repetition_penalty must be a finite number > 0"); return; }
                sampling.repetition_penalty = static_cast<float>(parsed.repetition_penalty);
            }
            if (parsed.has_seed) {
                if (!parsed.seed_valid) { bad_param("seed must be a non-negative integer"); return; }
                sampling.has_seed = true;
                sampling.seed = parsed.seed;
            }
            if (parsed.has_stop) {
                if (!parsed.stop_valid) { bad_param("stop must be a non-empty string or array of up to 16 non-empty strings (<=256 bytes)"); return; }
                sampling.stop_sequences = parsed.stop_sequences;
            }
            std::string serr;
            if (!validate_sampling_params(sampling, serr)) {
                bad_param(serr.c_str());
                return;
            }
            if (parsed.has_prompt && !parsed.prompt_is_string) {
                bad_param("prompt must be a string");
                return;
            }
            if (!is_valid_utf8(parsed.prompt)) {
                bad_param("prompt must be valid UTF-8");
                return;
            }
            prompt = parsed.prompt;
            stream = parsed.stream;
        }
        (void)extract_json_uint;
        (void)extract_json_string;
        (void)extract_json_bool;

        auto req = std::make_shared<InferenceRequest>();
        auto rejected_inline = std::make_shared<std::atomic<bool>>(false);
        req->cancelled = std::make_shared<std::atomic<bool>>(false);
        conn.active_cancel = req->cancelled;
        req->prompt = prompt.empty() ? "infer runtime" : prompt;
        req->max_new_tokens = max_tokens;
        req->stream = stream;
        req->sampling = sampling;

        const int fd = conn.fd;
        const bool keep_alive = conn.keep_alive;
        const std::uint64_t generation = conn.generation;
        conn.in_flight = true;

        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            conn.write_buf += sse_hdr;
            conn.sse_started = true;
            handle_write(fd);

            // Streaming detokenization state. Text is held back while it could
            // still turn into a stop sequence (a partial prefix of a multi-token
            // stop string must not be streamed before the stop completes) and
            // while it ends in an incomplete UTF-8 sequence (byte-level BPE
            // tokens can split a multi-byte character).
            struct StreamState {
                std::string accum;    // full generated text so far
                std::size_t emitted = 0;  // bytes of accum already streamed
            };
            auto sst = std::make_shared<StreamState>();
            const bool real_model_stream = scheduler_.has_real_model();
            const std::vector<std::string> stop_seqs_stream = req->sampling.stop_sequences;
            req->on_token = [this, fd, generation, rejected_inline, sst, real_model_stream, stop_seqs_stream](
                                       std::int32_t tok,
                                       const std::string& text,
                                       bool is_final,
                                       const std::string& err) {
                if (!err.empty()) {
                    rejected_inline->store(true);
                    enqueue_write(fd, generation,
                                  "data: {\"error\":\"" + json_escape(err) + "\"}\n\ndata: [DONE]\n\n",
                                  true, true);
                    return;
                }
                if (!text.empty()) {
                    if (!real_model_stream && !sst->accum.empty()) {
                        sst->accum.push_back(' ');
                    }
                    sst->accum += text;
                }
                std::size_t visible_end = sst->accum.size();
                bool stopped = false;
                std::size_t trim_pos = 0;
                if (!stop_seqs_stream.empty() && find_stop_sequence(sst->accum, stop_seqs_stream, trim_pos)) {
                    stopped = true;
                    visible_end = std::min(trim_pos, sst->accum.size());
                } else if (!is_final) {
                    // Hold back the longest suffix that is a proper prefix of a stop sequence.
                    std::size_t hold = 0;
                    for (const auto& stop : stop_seqs_stream) {
                        const std::size_t max_k = std::min(stop.size() - 1, sst->accum.size());
                        for (std::size_t k = max_k; k > hold; --k) {
                            if (sst->accum.compare(sst->accum.size() - k, k, stop, 0, k) == 0) {
                                hold = k;
                                break;
                            }
                        }
                    }
                    visible_end -= hold;
                    // Hold back an incomplete trailing UTF-8 sequence.
                    if (real_model_stream) {
                        std::size_t i = visible_end;
                        std::size_t back = 0;
                        while (i > sst->emitted && back < 3 &&
                               (static_cast<unsigned char>(sst->accum[i - 1]) & 0xC0U) == 0x80U) {
                            --i;
                            ++back;
                        }
                        if (i > sst->emitted || (i == sst->emitted && back > 0) || i > 0) {
                            if (i > 0) {
                                const auto lead = static_cast<unsigned char>(sst->accum[i - 1]);
                                std::size_t need = 0;
                                if ((lead & 0xE0U) == 0xC0U) need = 2;
                                else if ((lead & 0xF0U) == 0xE0U) need = 3;
                                else if ((lead & 0xF8U) == 0xF0U) need = 4;
                                if (need > 0 && (visible_end - (i - 1)) < need) {
                                    visible_end = i - 1;
                                }
                            }
                        }
                    }
                }
                std::string out_text;
                if (visible_end > sst->emitted) {
                    out_text = sst->accum.substr(sst->emitted, visible_end - sst->emitted);
                    sst->emitted = visible_end;
                }
                if (is_final && real_model_stream && !stopped) {
                    // Whatever remains is flushed on the final event (already included
                    // because visible_end == size). Replace a dangling incomplete
                    // UTF-8 tail with U+FFFD so the stream stays valid UTF-8.
                }
                const bool finished = is_final || stopped;
                std::ostringstream ev;
                ev << "data: {\"token_id\":" << tok << ",\"text\":\"" << json_escape(out_text)
                   << "\",\"finished\":" << (finished ? "true" : "false") << "}\n\n";
                if (finished) {
                    ev << "data: [DONE]\n\n";
                }
                enqueue_write(fd, generation, ev.str(), finished, finished);
            };
        } else {
            auto text_acc = std::make_shared<std::string>();
            auto tok_cnt = std::make_shared<std::size_t>(0);
            const auto req_start = std::chrono::steady_clock::now();
            const std::size_t prompt_toks = scheduler_.tokenize(req->prompt).size();
            const bool real_model = scheduler_.has_real_model();
            const InferenceRequest* req_raw = req.get();

            req->on_token = [this, fd, generation, keep_alive, text_acc, tok_cnt, req_start, prompt_toks, real_model, req_raw, rejected_inline](
                                std::int32_t /*tok*/,
                                const std::string& text,
                                bool is_final,
                                const std::string& err) {
                if (!err.empty()) {
                    rejected_inline->store(true);
                    const bool client_error = err.rfind("prompt too long", 0) == 0 ||
                                              err.find("must be") != std::string::npos;
                    const std::string resp = build_http_response(
                        client_error ? 400 : 503, client_error ? "Bad Request" : "Service Unavailable", "application/json",
                        "{\"error\":\"" + json_escape(err) + "\"}", keep_alive);
                    enqueue_write(fd, generation, resp, true, !keep_alive);
                    return;
                }
                if (!text.empty()) {
                    if (!real_model && !text_acc->empty()) {
                        text_acc->push_back(' ');
                    }
                    *text_acc += text;
                }
                ++(*tok_cnt);
                if (is_final) {
                    std::size_t trim_pos = 0;
                    if (find_stop_sequence(*text_acc, req_raw->sampling.stop_sequences, trim_pos)) {
                        text_acc->resize(trim_pos);
                    }
                    const auto lat_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - req_start)
                                            .count();
                    std::ostringstream j;
                    j << "{\"object\":\"text_completion\",\"text\":\"" << json_escape(*text_acc)
                      << "\",\"usage\":{\"prompt_tokens\":" << prompt_toks
                      << ",\"cached_prompt_tokens\":" << req_raw->cached_prompt_tokens
                      << ",\"completion_tokens\":" << *tok_cnt
                      << "},\"latency_us\":" << lat_us << "}";
                    if (cfg_.log_json) {
                        std::cerr << "{\"ts_us\":" << lat_us << ",\"path\":\"/v1/completions\","
                                  << "\"status\":200,\"latency_ms\":" << (static_cast<double>(lat_us) / 1000.0)
                                  << ",\"tokens\":" << *tok_cnt << "}\n";
                    }
                    const std::string resp =
                        build_http_response(200, "OK", "application/json", j.str(), keep_alive);
                    enqueue_write(fd, generation, resp, true, !keep_alive);
                }
            };
        }

        if (!scheduler_.submit(req)) {
            if (rejected_inline->load()) {
                // The scheduler already answered through on_token (invalid or
                // unserviceable request); do not append a second response.
                return;
            }
            conn.in_flight = false;
            conn.write_buf += build_http_response(
                429, "Too Many Requests", "application/json",
                "{\"error\":\"scheduler ingress queue full\"}", keep_alive);
            conn.close_after_write = !keep_alive;
            handle_write(fd);
        }
        return;
    }

    conn.write_buf += build_http_response(
        404, "Not Found", "application/json", "{\"error\":\"not found\"}", conn.keep_alive);
    conn.close_after_write = !conn.keep_alive;
    handle_write(conn.fd);
}

}  // namespace infer
