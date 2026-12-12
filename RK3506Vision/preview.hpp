#pragma once
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

// A local viewer may bind this abstract address. Nothing is bound or created
// by the recognition service. Each datagram contains exactly one JPEG.
class PreviewSender {
    static constexpr char name[] = "medicinecar-digit-preview-v1";
    static constexpr char fast_name[] = "medicinecar-digit-preview-fast-v1";
    static constexpr std::size_t limit = 256u * 1024u;
    int fd = -1;
    int fast_fd = -1;
    bool started = false;
    bool fast_probed = false;
    std::uint32_t last = 0;
    std::uint32_t fast_last_probe = 0;
    std::vector<unsigned char> encoded;

    static int open_sender() noexcept {
        const int s=::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (s>=0) {
            const int buffer=int(limit)+4096;
            ::setsockopt(s,SOL_SOCKET,SO_SNDBUF,&buffer,sizeof(buffer));
        }
        return s;
    }
    template <std::size_t N>
    static bool connect_name(int s, const char (&address)[N]) noexcept {
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        static_assert(N <= sizeof(addr.sun_path));
        std::memcpy(addr.sun_path + 1, address, N - 1);
        const auto len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + N);
        return ::connect(s,reinterpret_cast<const sockaddr*>(&addr),len)==0;
    }
    bool viewer_ready(std::uint32_t now) noexcept {
        if (started && std::uint32_t(now - last) < 167u) return false;
        started = true;
        last = now;
        if (fd < 0) fd=open_sender();
        // Recheck the name even if it resolved on the previous frame. The
        // viewer may have exited or restarted between two preview samples.
        return fd>=0 && connect_name(fd,name);
    }

    void send_one(const void* jpeg, std::size_t size) noexcept {
        if (size && size <= limit)
            (void)::send(fd, jpeg, size, MSG_DONTWAIT | MSG_NOSIGNAL);
    }
    void send_fast(std::uint32_t now, const void* jpeg, std::size_t size) noexcept {
        if (fast_fd<0) {
            if (fast_probed && std::uint32_t(now-fast_last_probe)<1000u) return;
            fast_probed=true;
            fast_last_probe=now;
            const int s=open_sender();
            if (s<0) return;
            if (!connect_name(s,fast_name)) { ::close(s); return; }
            fast_fd=s;
        }
        // The sink opts in by binding fast_name. A full receive queue drops
        // this preview frame immediately; capture and recognition keep running.
        if (::send(fast_fd,jpeg,size,MSG_DONTWAIT|MSG_NOSIGNAL)>=0) return;
        if (errno==EAGAIN || errno==EWOULDBLOCK || errno==ENOBUFS || errno==EINTR) return;
        ::close(fast_fd); fast_fd=-1; fast_last_probe=now;
    }

public:
    PreviewSender() = default;
    PreviewSender(const PreviewSender&) = delete;
    PreviewSender& operator=(const PreviewSender&) = delete;
    ~PreviewSender() { if (fd >= 0) ::close(fd); if (fast_fd>=0) ::close(fast_fd); }

    void mjpeg(std::uint32_t now, const void* jpeg, std::size_t size) noexcept {
        if (size && size <= limit) {
            if (viewer_ready(now)) send_one(jpeg,size);
            send_fast(now,jpeg,size);
        }
    }

    void yuyv(std::uint32_t now, const cv::Mat& raw) noexcept {
        if (!viewer_ready(now)) return;
        try {
            cv::Mat color;
            cv::cvtColor(raw, color, cv::COLOR_YUV2BGR_YUY2);
            if (cv::imencode(".jpg", color, encoded, {cv::IMWRITE_JPEG_QUALITY, 70}))
                send_one(encoded.data(), encoded.size());
        } catch (...) {
            // Allocation and codec errors drop this preview frame only.
        }
    }
};
