#include "infer/server.hpp"

// io_uring completion-based serving backend (Phase 2).
//
// Unlike the readiness-based epoll loop (epoll_wait -> recv/send syscalls), this
// backend submits the I/O itself to the kernel through the submission queue and
// consumes completions from the completion queue:
//   * multishot accept (IORING_ACCEPT_MULTISHOT) on the listening socket,
//   * recv into registered buffers (IORING_OP_READ_FIXED) when buffer
//     registration succeeds, plain recv otherwise,
//   * send from registered buffers (IORING_OP_WRITE_FIXED) with a stable
//     per-connection staging copy, plain send otherwise,
//   * multishot poll on the eventfd used by scheduler threads to hand off
//     completed tokens (same cross-thread wakeup design as the epoll path).
// Optional IORING_SETUP_SQPOLL lets a kernel thread drain the SQ without
// io_uring_enter; if the kernel refuses it we retry without SQPOLL.
//
// The HTTP/1.1 + SSE parsing and dispatch are shared with the epoll path
// (process_read_buffer / dispatch_http_request), so both backends serve
// identical protocol semantics.

#if defined(__linux__)

#include <liburing.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

namespace infer {

namespace {

enum : std::uint32_t {
    kOpAccept = 1,
    kOpRecv = 2,
    kOpSend = 3,
    kOpWake = 4,
    kOpCancel = 5,
};

constexpr std::uint32_t kRegBufCount = 1024;
constexpr std::uint32_t kRegBufSize = 8192;
constexpr unsigned kQueueDepth = 4096;

std::uint64_t pack_ud(std::uint32_t op, int fd) noexcept {
    return (static_cast<std::uint64_t>(op) << 32) | static_cast<std::uint32_t>(fd);
}
std::uint32_t ud_op(std::uint64_t ud) noexcept { return static_cast<std::uint32_t>(ud >> 32); }
int ud_fd(std::uint64_t ud) noexcept { return static_cast<int>(static_cast<std::uint32_t>(ud & 0xffffffffu)); }

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

}  // namespace

struct InferenceServer::UringState {
    io_uring ring{};
    bool ring_ok = false;
    bool sqpoll = false;
    bool registered = false;
    bool multishot_accept = true;
    bool accept_armed = false;
    bool wake_armed = false;

    // Registered buffer pool (page-aligned), shared by recv and send.
    char* buf_mem = nullptr;
    std::vector<int> free_bufs;
    std::vector<iovec> iovecs;

};

IoUringProbe probe_io_uring() noexcept {
    IoUringProbe p;
    if (env_flag("INFER_DISABLE_IO_URING")) {
        p.error_code = ENOSYS;
        return p;
    }
    io_uring ring{};
    const int rc = io_uring_queue_init(2, &ring, 0);
    if (rc < 0) {
        p.error_code = -rc;
        return p;
    }
    io_uring_queue_exit(&ring);
    p.available = true;
    return p;
}

namespace {

char* buf_at(char* base, int idx) noexcept {
    return base + static_cast<std::size_t>(idx) * kRegBufSize;
}

}  // namespace

bool InferenceServer::start_uring() {
    auto st = std::make_unique<UringState>();

    if (env_flag("INFER_DISABLE_IO_URING")) {
        backend_detail_ = "io_uring disabled by INFER_DISABLE_IO_URING";
        return false;
    }

    io_uring_params params{};
    if (cfg_.sqpoll) {
        params.flags |= IORING_SETUP_SQPOLL;
        params.sq_thread_idle = 2000;
    }
    int rc = io_uring_queue_init_params(kQueueDepth, &st->ring, &params);
    if (rc < 0 && cfg_.sqpoll) {
        std::cerr << "[infer_server] SQPOLL setup failed (" << std::strerror(-rc)
                  << "); retrying io_uring without SQPOLL\n";
        io_uring_params plain{};
        rc = io_uring_queue_init_params(kQueueDepth, &st->ring, &plain);
        st->sqpoll = false;
    } else if (rc == 0) {
        st->sqpoll = cfg_.sqpoll;
    }
    if (rc < 0) {
        backend_detail_ = std::string("io_uring_setup failed: ") + std::strerror(-rc);
        return false;
    }
    st->ring_ok = true;

    // Registered buffers: saves the kernel's per-I/O buffer import/pinning.
    void* mem = nullptr;
    if (::posix_memalign(&mem, 4096, static_cast<std::size_t>(kRegBufCount) * kRegBufSize) == 0) {
        st->buf_mem = static_cast<char*>(mem);
        st->iovecs.resize(kRegBufCount);
        for (std::uint32_t i = 0; i < kRegBufCount; ++i) {
            st->iovecs[i].iov_base = buf_at(st->buf_mem, static_cast<int>(i));
            st->iovecs[i].iov_len = kRegBufSize;
        }
        if (io_uring_register_buffers(&st->ring, st->iovecs.data(), kRegBufCount) == 0) {
            st->registered = true;
            st->free_bufs.reserve(kRegBufCount);
            for (std::uint32_t i = kRegBufCount; i > 0; --i) {
                st->free_bufs.push_back(static_cast<int>(i - 1));
            }
        }
    }

    uring_ = std::move(st);
    uring_sqpoll_ = uring_->sqpoll;

    backend_detail_ = std::string("io_uring") + (uring_->sqpoll ? "+sqpoll" : "") +
                      (uring_->registered ? "+registered-buffers" : " (registered buffers unavailable)");
    return true;
}

void InferenceServer::uring_teardown() {
    if (!uring_) {
        return;
    }
    if (uring_->ring_ok) {
        if (uring_->registered) {
            io_uring_unregister_buffers(&uring_->ring);
        }
        io_uring_queue_exit(&uring_->ring);
    }
    if (uring_->buf_mem != nullptr) {
        std::free(uring_->buf_mem);
    }
    uring_.reset();
}

namespace {

// Obtain an SQE, submitting pending ones if the SQ is full.
io_uring_sqe* get_sqe(io_uring* ring) {
    io_uring_sqe* sqe = io_uring_get_sqe(ring);
    if (sqe == nullptr) {
        io_uring_submit(ring);
        sqe = io_uring_get_sqe(ring);
    }
    return sqe;
}

}  // namespace

// ---- helpers implemented as lambdas inside methods to access private state ----

void InferenceServer::uring_close_connection(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;
    if (conn.closing) {
        return;
    }
    conn.closing = true;
    if (conn.in_flight && conn.active_cancel) {
        // Client disconnected mid-generation: stop decoding at the next step.
        conn.active_cancel->store(true, std::memory_order_relaxed);
    }
    // shutdown() makes outstanding recv/send complete promptly; the fd itself is
    // closed only after all outstanding CQEs for it have been reaped so the fd
    // number cannot be reused while the kernel still holds operations on it.
    ::shutdown(fd, SHUT_RDWR);
    if (!conn.recv_armed && !conn.send_armed) {
        ::close(fd);
        conns_.erase(it);
    }
}

void InferenceServer::uring_flush_writes(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) {
        return;
    }
    auto& conn = it->second;
    if (conn.closing || conn.send_armed) {
        return;
    }
    UringState& st = *uring_;

    if (conn.write_offset >= conn.write_buf.size()) {
        conn.write_buf.clear();
        conn.write_offset = 0;
        if (conn.close_after_write && !conn.in_flight) {
            close_connection(fd);
            return;
        }
        if (conn.peer_closed && !conn.in_flight) {
            close_connection(fd);
        }
        return;
    }

    io_uring_sqe* sqe = get_sqe(&st.ring);
    if (sqe == nullptr) {
        close_connection(fd);
        return;
    }
    const std::size_t remaining = conn.write_buf.size() - conn.write_offset;
    const std::size_t len = std::min<std::size_t>(remaining, kRegBufSize);
    int idx = -1;
    char* dst = nullptr;
    if (st.registered && !st.free_bufs.empty()) {
        idx = st.free_bufs.back();
        st.free_bufs.pop_back();
        dst = buf_at(st.buf_mem, idx);
    } else {
        if (!conn.send_scratch) {
            conn.send_scratch.reset(new char[kRegBufSize]);
        }
        dst = conn.send_scratch.get();
    }
    // Copy into a stable staging buffer: write_buf may reallocate if the
    // scheduler thread's completions append more data while the send is in flight.
    std::memcpy(dst, conn.write_buf.data() + conn.write_offset, len);
    if (idx >= 0) {
        io_uring_prep_write_fixed(sqe, fd, dst, static_cast<unsigned>(len), 0, idx);
    } else {
        io_uring_prep_send(sqe, fd, dst, len, MSG_NOSIGNAL);
    }
    io_uring_sqe_set_data64(sqe, pack_ud(kOpSend, fd));
    conn.send_armed = true;
    conn.send_buf_idx = idx;
    conn.send_len = len;
}

namespace {

// placeholder to keep helpers grouped
}  // namespace

void InferenceServer::serve_uring() {
    UringState& st = *uring_;

    auto acquire_buf = [&](int& idx) -> char* {
        if (st.registered && !st.free_bufs.empty()) {
            idx = st.free_bufs.back();
            st.free_bufs.pop_back();
            return buf_at(st.buf_mem, idx);
        }
        idx = -1;
        return nullptr;
    };
    auto release_buf = [&](int idx) {
        if (idx >= 0) {
            st.free_bufs.push_back(idx);
        }
    };

    auto arm_accept = [&]() {
        io_uring_sqe* sqe = get_sqe(&st.ring);
        if (sqe == nullptr) {
            return;
        }
        if (st.multishot_accept) {
            io_uring_prep_multishot_accept(sqe, listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
        } else {
            io_uring_prep_accept(sqe, listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
        }
        io_uring_sqe_set_data64(sqe, pack_ud(kOpAccept, listen_fd_));
        st.accept_armed = true;
    };

    auto arm_wake = [&]() {
        io_uring_sqe* sqe = get_sqe(&st.ring);
        if (sqe == nullptr) {
            return;
        }
        io_uring_prep_poll_multishot(sqe, wakeup_fd_, POLLIN);
        io_uring_sqe_set_data64(sqe, pack_ud(kOpWake, wakeup_fd_));
        st.wake_armed = true;
    };

    auto arm_recv = [&](int fd) {
        auto it = conns_.find(fd);
        if (it == conns_.end()) {
            return;
        }
        auto& conn = it->second;
        if (conn.recv_armed || conn.closing || conn.peer_closed) {
            return;
        }
        io_uring_sqe* sqe = get_sqe(&st.ring);
        if (sqe == nullptr) {
            close_connection(fd);
            return;
        }
        int idx = -1;
        char* dst = acquire_buf(idx);
        if (dst == nullptr) {
            if (!conn.recv_scratch) {
                conn.recv_scratch.reset(new char[kRegBufSize]);
            }
            dst = conn.recv_scratch.get();
        }
        if (idx >= 0) {
            io_uring_prep_read_fixed(sqe, fd, dst, kRegBufSize, 0, idx);
        } else {
            io_uring_prep_recv(sqe, fd, dst, kRegBufSize, 0);
        }
        io_uring_sqe_set_data64(sqe, pack_ud(kOpRecv, fd));
        conn.recv_armed = true;
        conn.recv_buf_idx = idx;
    };

    auto setup_client = [&](int cfd) {
        if (conns_.size() >= cfg_.max_connections) {
            ::close(cfd);
            return;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        Connection c;
        c.fd = cfd;
        c.generation = next_conn_generation_++;
        c.last_activity = std::chrono::steady_clock::now();
        conns_.emplace(cfd, std::move(c));
        arm_recv(cfd);
    };

    auto finish_close_if_idle = [&](int fd) {
        auto it = conns_.find(fd);
        if (it == conns_.end()) {
            return;
        }
        if (it->second.closing && !it->second.recv_armed && !it->second.send_armed) {
            ::close(fd);
            conns_.erase(it);
        }
    };

    arm_accept();
    arm_wake();

    while (running_.load(std::memory_order_acquire)) {
        io_uring_submit(&st.ring);
        io_uring_cqe* cqe = nullptr;
        __kernel_timespec ts{};
        ts.tv_sec = 0;
        ts.tv_nsec = 50 * 1000 * 1000;
        const int wrc = io_uring_wait_cqe_timeout(&st.ring, &cqe, &ts);
        if (wrc < 0 && wrc != -ETIME && wrc != -EINTR) {
            break;
        }

        unsigned head = 0;
        unsigned seen = 0;
        io_uring_for_each_cqe(&st.ring, head, cqe) {
            ++seen;
            const std::uint64_t ud = io_uring_cqe_get_data64(cqe);
            const std::uint32_t op = ud_op(ud);
            const int fd = ud_fd(ud);
            const int res = cqe->res;
            const unsigned flags = cqe->flags;

            if (op == kOpAccept) {
                const bool more = (flags & IORING_CQE_F_MORE) != 0;
                if (!more) {
                    st.accept_armed = false;
                }
                if (res >= 0) {
                    setup_client(res);
                } else if (res == -EINVAL && st.multishot_accept) {
                    st.multishot_accept = false;
                }
                if (!st.accept_armed && running_.load(std::memory_order_acquire)) {
                    arm_accept();
                }
            } else if (op == kOpWake) {
                const bool more = (flags & IORING_CQE_F_MORE) != 0;
                if (!more) {
                    st.wake_armed = false;
                }
                std::uint64_t cnt = 0;
                while (::read(wakeup_fd_, &cnt, sizeof(cnt)) > 0) {
                }
                drain_pending_writes();
                if (!st.wake_armed) {
                    arm_wake();
                }
            } else if (op == kOpRecv) {
                auto it = conns_.find(fd);
                if (it == conns_.end()) {
                    continue;
                }
                auto& conn = it->second;
                conn.recv_armed = false;
                const int idx = conn.recv_buf_idx;
                const char* src = (idx >= 0) ? buf_at(st.buf_mem, idx)
                                             : conn.recv_scratch.get();
                if (conn.closing) {
                    release_buf(idx);
                    conn.recv_buf_idx = -1;
                    finish_close_if_idle(fd);
                    continue;
                }
                if (res > 0) {
                    {
                        const auto now = std::chrono::steady_clock::now();
                        conn.last_activity = now;
                        if (!conn.request_pending && !conn.in_flight) {
                            conn.request_pending = true;
                            conn.request_start = now;
                        }
                    }
                    conn.read_buf.append(src, static_cast<std::size_t>(res));
                    release_buf(idx);
                    conn.recv_buf_idx = -1;
                    const std::size_t buf_cap = cfg_.parse_limits.max_header_bytes +
                                               cfg_.parse_limits.max_body_bytes + 64 * 1024;
                    if (conn.read_buf.size() > buf_cap) {
                        reject_request(fd, 413, "Payload Too Large", "request exceeds size limit");
                        continue;
                    }
                    process_read_buffer(fd);
                    // process_read_buffer may have closed the connection.
                    if (conns_.find(fd) != conns_.end()) {
                        arm_recv(fd);
                    }
                } else if (res == -EINTR || res == -EAGAIN || res == -EWOULDBLOCK) {
                    release_buf(idx);
                    conn.recv_buf_idx = -1;
                    arm_recv(fd);
                } else {
                    // res == 0: peer closed. Negative: error.
                    release_buf(idx);
                    conn.recv_buf_idx = -1;
                    const bool pending_out = conn.write_offset < conn.write_buf.size() || conn.send_armed;
                    if (res == 0 && conn.in_flight) {
                        // Peer closed (or half-closed) while generation is in flight.
                        // The epoll backend closes the connection on recv()==0, which
                        // cancels the request; do the same here so a non-streaming
                        // request whose client disconnected does not keep decoding.
                        close_connection(fd);
                    } else if (res == 0 && pending_out) {
                        // Half-close with a finished response still draining.
                        conn.peer_closed = true;
                        if (!conn.in_flight && !pending_out) {
                            close_connection(fd);
                        }
                    } else {
                        close_connection(fd);
                    }
                }
            } else if (op == kOpSend) {
                auto it = conns_.find(fd);
                if (it == conns_.end()) {
                    continue;
                }
                auto& conn = it->second;
                conn.send_armed = false;
                release_buf(conn.send_buf_idx);
                conn.send_buf_idx = -1;
                if (conn.closing) {
                    finish_close_if_idle(fd);
                    continue;
                }
                if (res > 0) {
                    conn.write_offset += static_cast<std::size_t>(res);
                    uring_flush_writes(fd);
                } else if (res == -EINTR || res == -EAGAIN) {
                    uring_flush_writes(fd);
                } else {
                    close_connection(fd);
                }
            }
        }
        io_uring_cq_advance(&st.ring, seen);

        // Safety net: responses produced while handling CQEs are drained here too.
        drain_pending_writes();
        check_timeouts();
    }

    // Shutdown: close all connections and wait for outstanding completions so
    // registered buffers are not freed while the kernel still references them.
    {
        std::vector<int> fds;
        fds.reserve(conns_.size());
        for (const auto& kv : conns_) {
            fds.push_back(kv.first);
        }
        for (int fd : fds) {
            auto it = conns_.find(fd);
            if (it != conns_.end() && !it->second.closing) {
                it->second.closing = true;
                ::shutdown(fd, SHUT_RDWR);
            }
        }
    }
    ::shutdown(listen_fd_, SHUT_RDWR);
    for (int rounds = 0; rounds < 100; ++rounds) {
        bool any = false;
        for (const auto& kv : conns_) {
            if (kv.second.recv_armed || kv.second.send_armed) {
                any = true;
                break;
            }
        }
        io_uring_submit(&st.ring);
        if (!any && rounds > 0) {
            break;
        }
        io_uring_cqe* cqe = nullptr;
        __kernel_timespec ts{};
        ts.tv_nsec = 20 * 1000 * 1000;
        io_uring_wait_cqe_timeout(&st.ring, &cqe, &ts);
        unsigned head = 0;
        unsigned seen = 0;
        io_uring_for_each_cqe(&st.ring, head, cqe) {
            ++seen;
            const std::uint64_t ud = io_uring_cqe_get_data64(cqe);
            const std::uint32_t op = ud_op(ud);
            const int fd = ud_fd(ud);
            auto it = conns_.find(fd);
            if (it == conns_.end()) {
                continue;
            }
            if (op == kOpRecv) {
                it->second.recv_armed = false;
                release_buf(it->second.recv_buf_idx);
                it->second.recv_buf_idx = -1;
            } else if (op == kOpSend) {
                it->second.send_armed = false;
                release_buf(it->second.send_buf_idx);
                it->second.send_buf_idx = -1;
            }
        }
        io_uring_cq_advance(&st.ring, seen);
    }
    for (auto& kv : conns_) {
        ::close(kv.first);
    }
    conns_.clear();
}

}  // namespace infer

#else

namespace infer {
IoUringProbe probe_io_uring() noexcept { return IoUringProbe{false, 0}; }
}  // namespace infer

#endif

#if defined(__linux__)
namespace infer {
InferenceServer::InferenceServer(const ServerConfig& cfg)
    : cfg_(cfg), scheduler_(cfg.scheduler) {}

InferenceServer::~InferenceServer() {
    stop();
    uring_teardown();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wakeup_fd_ >= 0) {
        ::close(wakeup_fd_);
        wakeup_fd_ = -1;
    }
}
}  // namespace infer
#else
#include <unistd.h>
namespace infer {
InferenceServer::InferenceServer(const ServerConfig& cfg)
    : cfg_(cfg), scheduler_(cfg.scheduler) {}

InferenceServer::~InferenceServer() {
    stop();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
    }
    if (wakeup_fd_ >= 0) {
        ::close(wakeup_fd_);
    }
}
}  // namespace infer
#endif
