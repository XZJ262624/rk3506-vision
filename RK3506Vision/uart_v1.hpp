#pragma once
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

struct Observation {
    uint8_t version = 1;
    bool valid = false;
    uint16_t seq = 0;
    uint32_t frame_ms = 0;
    // V1 default. The V2 row encoder explicitly sets all six fields.
    std::array<int16_t, 6> data{-1, 0, 0, 0, 0, 0};
    const char* reason="NO_CARD"; // diagnostic only; encode() still writes 24 bytes
};

inline std::array<uint8_t, 24> encode(const Observation& obs) {
    std::array<uint8_t, 24> bytes{0xa5, 0x5a, obs.version, uint8_t(obs.valid)};
    auto put16 = [&](int offset, uint16_t value) {
        bytes[offset] = uint8_t(value);
        bytes[offset + 1] = uint8_t(value >> 8);
    };
    put16(4, obs.seq);
    put16(6, uint16_t(obs.frame_ms));
    put16(8, uint16_t(obs.frame_ms >> 16));
    for (size_t i=0; i<obs.data.size(); ++i) put16(10+2*i, obs.data[i]);
    uint16_t crc = 0xffff;
    for (size_t i = 2; i < 22; ++i) {
        crc ^= uint16_t(bytes[i]) << 8;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
    }
    put16(22, crc);
    return bytes;
}

// Caller holds the mailbox lock. Keep the newest state and, only when an
// empty update follows a confirmed row, one unsent original observation.
// A newer valid row supersedes both. Never repeat, renumber or redate a row.
class TxQueue {
    Observation latest{},saved{};
    uint32_t queued=0;
    bool pending=false,protected_row=false;
public:
    static constexpr uint32_t max_wait=50, max_age=250, protected_age=120;
    bool empty()const{return !pending;}
    template<class Drop> void reset(Drop drop){
        if(protected_row)drop(saved,"RESET");
        if(pending)drop(latest,"RESET");
        pending=protected_row=false;
    }
    template<class Drop> void submit(const Observation& obs,uint32_t now,Drop drop){
        if(obs.valid && protected_row){
            drop(saved,"REPLACED");
            protected_row=false;
        }
        if(pending){
            if(!obs.valid && latest.valid){
                saved=latest;
                protected_row=true;
            }else drop(latest,"REPLACED");
        }
        if(obs.valid)queued=now;
        latest=obs;
        pending=true;
    }
    template<class Drop> bool take(uint32_t now,Observation& out,bool& rescued,Drop drop){
        rescued=false;
        if(!pending)return false;
        if(protected_row){
            protected_row=false;
            if(now-queued<=max_wait && now-saved.frame_ms<=protected_age){
                out=saved;
                rescued=true;
                return true; // latest is still pending and will follow in order
            }
            drop(saved,"EXPIRED");
        }
        pending=false;
        // A full-frame search can itself take longer than a tracker update.
        if(latest.valid && (now-queued>max_wait || now-latest.frame_ms>max_age)){
            drop(latest,"EXPIRED");
            return false;
        }
        out=latest;
        return true;
    }
};

struct Mailbox {
    std::mutex mutex;
    std::condition_variable ready;
    TxQueue queue;
    unsigned long skipped = 0;
};

inline int open_uart(const char* path) {
    int fd = open(path, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    termios cfg{};
    if (tcgetattr(fd, &cfg) == 0) {
        cfmakeraw(&cfg);
        cfg.c_cflag &= ~(CSIZE | CSTOPB | PARENB | CRTSCTS);
        cfg.c_cflag |= CS8 | CLOCAL | CREAD;
        if (cfsetispeed(&cfg, B115200) == 0 && cfsetospeed(&cfg, B115200) == 0 &&
            tcsetattr(fd, TCSANOW, &cfg) == 0) return fd;
    }
    close(fd);
    return -1;
}

inline bool transmit(int fd, const Observation& obs) {
    auto bytes = encode(obs);
    for (size_t i = 0; i < bytes.size(); i += 8) {
        size_t written = 0;
        while (written < 8) {
            pollfd p{fd, POLLOUT, 0};
            int rc = poll(&p, 1, 250);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0 || !(p.revents & POLLOUT)) return false;
            ssize_t n = write(fd, bytes.data() + i + written, 8 - written);
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n <= 0) return false;
            written += size_t(n);
        }
        int rc;
        do { rc = tcdrain(fd); } while (rc < 0 && errno == EINTR);
        if (rc < 0) return false;
    }
    return true;
}
