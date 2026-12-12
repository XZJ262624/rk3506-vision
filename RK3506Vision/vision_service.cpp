#include "uart_v1.hpp"
#include "uart_row.hpp"
#include "printed_digits.hpp"
#include "row_preview.hpp"
#include "preview.hpp"
#include "row_pipeline.hpp"
#include "vision_trace.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iterator>
#include <linux/videodev2.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
static std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
static void on_signal(int) { stopping.store(true); }

static uint32_t now_ms() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint32_t(uint64_t(t.tv_sec) * 1000 + t.tv_nsec / 1000000);
}

struct TxStats {
    std::mutex mutex;
    uint32_t valid=0, invalid=0, rescued=0;
    std::array<int16_t,6> last{};
};

static VisionTrace journal;

static auto dropped(Mailbox& box){
    return [&box](const Observation& obs,const char* reason){
        ++box.skipped;
        journal.tx(obs,reason,now_ms());
    };
}
static void reset_packets(Mailbox& box){
    std::lock_guard<std::mutex> lock(box.mutex);
    box.queue.reset(dropped(box));
}
static void queue_packet(Mailbox& box,const Observation& obs){
    std::lock_guard<std::mutex> lock(box.mutex);
    box.queue.submit(obs,now_ms(),dropped(box));
    box.ready.notify_one();
}

static void uart_worker(const char* path, Mailbox& box, TxStats& tx) {
    int fd = -1;
    unsigned long sent = 0;
    while (!stopping) {
        if (fd < 0) {
            fd = open_uart(path);
            if (fd < 0) { std::this_thread::sleep_for(1s); continue; }
        }
        Observation obs;
        bool rescued=false;
        {
            std::unique_lock<std::mutex> lock(box.mutex);
            box.ready.wait_for(lock, 200ms, [&]{return !box.queue.empty() || stopping;});
            if (stopping || !box.queue.take(now_ms(),obs,rescued,dropped(box))) continue;
        }
        if (transmit(fd, obs)) {
            journal.tx(obs,"SENT",now_ms());
            ++sent;
            std::lock_guard<std::mutex> lock(tx.mutex);
            if (obs.valid) ++tx.valid; else ++tx.invalid;
            if(rescued)++tx.rescued;
            tx.last=obs.data;
        }
        else { journal.tx(obs,"WRITE_ERROR",now_ms());reset_packets(box);close(fd); fd = -1; }
    }
    if (fd >= 0) close(fd);
    std::lock_guard<std::mutex> lock(box.mutex);
    box.queue.reset(dropped(box));
    std::fprintf(stderr, "sent=%lu skipped=%lu\n", sent, box.skipped);
}

static void checked_ioctl(int fd, unsigned long op, void* value) {
    int rc;
    do { rc = ioctl(fd, op, value); } while (rc < 0 && errno == EINTR && !stopping);
    if (rc < 0) throw std::runtime_error(strerror(errno));
}

static size_t camera_jpeg_length(const unsigned char* data, size_t used) {
    if (used<4 || data[0]!=0xff || data[1]!=0xd8) return 0;
    // A USB buffer can include alignment padding or a duplicated final
    // eight-byte block after EOI. Send only the original JPEG to consumers.
    const size_t first=used>20 ? used-16 : 4;
    for (size_t end=first; end<=used; ++end)
        if (data[end-2]==0xff && data[end-1]==0xd9) return end;
    return 0;
}

struct Camera {
    int fd = -1;
    bool streaming = false;
    bool first_buffer = true;
    v4l2_format fmt{};
    std::vector<std::pair<void*,size_t>> mappings;
    ~Camera() {
        if (streaming) {
            auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            ioctl(fd, VIDIOC_STREAMOFF, &type);
        }
        for (auto mapping : mappings) munmap(mapping.first, mapping.second);
        if (fd >= 0) close(fd);
    }
    void start(const char* path) {
        // Match the successful v4l2-ctl sequence: release the configuration
        // file description before opening the stream. No USB reset is issued.
        {
            struct ConfigHandle {
                int value;
                ~ConfigHandle() { if (value>=0) close(value); }
            } config{open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC)};
            if (config.value<0) throw std::runtime_error(strerror(errno));
            v4l2_format request{};
            request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            request.fmt.pix.width = 640; request.fmt.pix.height = 480;
            request.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
            request.fmt.pix.field = V4L2_FIELD_ANY;
            checked_ioctl(config.value, VIDIOC_S_FMT, &request);
            v4l2_streamparm rate{};
            rate.type = request.type;
            rate.parm.capture.timeperframe = {1,120};
            checked_ioctl(config.value, VIDIOC_S_PARM, &rate);
        }
        fd = open(path,O_RDWR|O_NONBLOCK|O_CLOEXEC);
        if (fd<0) throw std::runtime_error(strerror(errno));
        fmt.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
        checked_ioctl(fd,VIDIOC_G_FMT,&fmt);
        if (fmt.fmt.pix.pixelformat!=V4L2_PIX_FMT_MJPEG ||
            fmt.fmt.pix.width!=640 || fmt.fmt.pix.height!=480)
            throw std::runtime_error("stream handle did not select 640x480 MJPG");
        v4l2_streamparm parm{};
        parm.type = fmt.type;
        checked_ioctl(fd, VIDIOC_G_PARM, &parm);
        const auto period = parm.parm.capture.timeperframe;
        const double fps = period.numerator ? double(period.denominator)/period.numerator : 0.0;
        if (fps < 119.5 || fps > 120.5) throw std::runtime_error("camera did not select 120 fps");
        std::fprintf(stderr, "camera=640x480_MJPG interval=%u/%u fps=%.3f\n",
                     period.numerator,period.denominator,fps);
        v4l2_requestbuffers req{};
        req.type = fmt.type; req.memory = V4L2_MEMORY_MMAP; req.count = 3;
        checked_ioctl(fd, VIDIOC_REQBUFS, &req);
        if (req.count < 2) throw std::runtime_error("too few camera buffers");
        mappings.reserve(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer b{};
            b.type = fmt.type; b.memory = req.memory; b.index = i;
            checked_ioctl(fd, VIDIOC_QUERYBUF, &b);
            void* addr = mmap(nullptr,b.length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,b.m.offset);
            if (addr == MAP_FAILED) throw std::runtime_error(strerror(errno));
            mappings.emplace_back(addr,b.length);
        }
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer b{};
            b.type = fmt.type; b.memory = V4L2_MEMORY_MMAP; b.index = i;
            checked_ioctl(fd, VIDIOC_QBUF, &b);
        }
        checked_ioctl(fd, VIDIOC_STREAMON, &fmt.type);
        streaming=true;
    }
    bool read(std::vector<uchar>& jpeg, uint32_t& sequence, uint32_t& stamp) {
        const uint32_t start = now_ms();
        v4l2_buffer b{};
        b.type = fmt.type; b.memory = V4L2_MEMORY_MMAP;
        for (;;) {
            if (stopping) return false;
            if (now_ms()-start >= (first_buffer ? 8000u : 1500u))
                throw std::runtime_error(first_buffer ? "camera first-buffer timeout" : "camera frame timeout");
            pollfd p{fd,POLLIN,0};
            int ready = poll(&p,1,100);
            if (!ready || (ready < 0 && errno==EINTR)) continue;
            if (ready < 0 || !(p.revents & POLLIN)) throw std::runtime_error("camera unavailable");
            if (ioctl(fd,VIDIOC_DQBUF,&b)==0) break;
            if (errno!=EINTR && errno!=EAGAIN) throw std::runtime_error(strerror(errno));
        }
        first_buffer=false;
        sequence = b.sequence;
        stamp = (b.timestamp.tv_sec || b.timestamp.tv_usec)
            ? uint32_t(uint64_t(b.timestamp.tv_sec)*1000 + b.timestamp.tv_usec/1000) : now_ms();
        auto mapping = mappings.at(b.index);
        jpeg.clear();
        if (!(b.flags & V4L2_BUF_FLAG_ERROR) && b.bytesused>=4 && b.bytesused<=mapping.second) {
            const auto* data=static_cast<const uchar*>(mapping.first);
            const size_t end=camera_jpeg_length(data,b.bytesused);
            if (end) jpeg.assign(data,data+end);
        }
        checked_ioctl(fd, VIDIOC_QBUF, &b);
        return true;
    }
};

struct Captured {
    std::vector<uchar> jpeg;
    uint32_t seq=0, stamp=0, epoch=0;
};

struct LatestFrame {
    Mailbox* uart=nullptr;
    Captured slot;
    std::mutex mutex;
    std::condition_variable ready;
    uint32_t epoch=0;
    bool pending=false;
    uint32_t issued=0;
    std::atomic<uint32_t> captured{0}, missed{0}, replaced{0}, bad{0}, processed{0}, errors{0};
    std::atomic<uint32_t> decoded{0},matched{0},four{0},confirmed{0};

    void publish(Captured& incoming, bool discontinuity) {
        std::lock_guard<std::mutex> lock(mutex);
        if (discontinuity || incoming.jpeg.empty()) {
            ++epoch;
            if(uart)reset_packets(*uart);
        }
        incoming.epoch=epoch;
        if (pending) {
            ++replaced;
            journal.frame(now_ms(),slot.seq,slot.stamp,"WAIT","OVERWRITTEN");
        }
        std::swap(slot,incoming); // swap vector ownership; no JPEG copy under the lock
        pending=true;
        ready.notify_one();
    }
    void disconnect() {
        std::lock_guard<std::mutex> lock(mutex);
        ++epoch; pending=false;
        if(uart)reset_packets(*uart);
    }
    bool take(Captured& frame,uint32_t* ticket=nullptr) {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait_for(lock,100ms,[&]{return pending || stopping;});
        if (!pending || stopping) return false;
        if(ticket)*ticket=issued++;
        std::swap(frame,slot); pending=false;
        return true;
    }
};

// Each decoder can hold one frame. Completion order may differ from capture
// order, so pass only the next ticket to the stateful matcher.
class DecodeQueue {
    LatestFrame& source;
    std::mutex lock;
    std::condition_variable wake;
    uint32_t next=0;
    struct Result { Captured output; cv::Mat image; bool full=false; };
    Result slots[4];
    std::thread primary,helper;
    void run(bool assist){
        if(!assist)RowPipeline::place_thread(2);
        Captured frame;
        while(!stopping){
            uint32_t ticket;
            if(!source.take(frame,&ticket))continue;
            cv::Mat gray;
            if(!frame.jpeg.empty()){
                try{gray=cv::imdecode(frame.jpeg,cv::IMREAD_GRAYSCALE);}
                catch(const std::exception&){gray.release();}
            }
            std::unique_lock<std::mutex> guard(lock);
            wake.wait(guard,[&]{return stopping || ticket-next<4;});
            if(stopping)return;
            auto& slot=slots[ticket%4];
            std::swap(slot.output,frame);slot.image=std::move(gray);slot.full=true;
            wake.notify_all();
        }
    }
public:
    explicit DecodeQueue(LatestFrame& input):source(input),
        primary(&DecodeQueue::run,this,false),helper(&DecodeQueue::run,this,true){}
    bool take(Captured& frame,cv::Mat& gray){
        std::unique_lock<std::mutex> guard(lock);
        auto& slot=slots[next%4];
        wake.wait_for(guard,100ms,[&]{return stopping||slot.full;});
        if(stopping||!slot.full)return false;
        std::swap(frame,slot.output);gray=std::move(slot.image);slot.full=false;++next;
        wake.notify_all();return true;
    }
    ~DecodeQueue(){
        stopping=true;
        {std::lock_guard<std::mutex> guard(lock);wake.notify_all();}
        source.ready.notify_all();
        primary.join();helper.join();
    }
};

static void capture_worker(const char* path, LatestFrame& shared) {
    Captured frame;
    PreviewSender preview;
    while (!stopping) {
        try {
            Camera camera;
            camera.start(path);
            uint32_t previous=0, previous_stamp=0;
            bool have_previous=false;
            while (!stopping && camera.read(frame.jpeg,frame.seq,frame.stamp)) {
                ++shared.captured;
                const uint32_t delta=frame.seq-previous;
                const bool gap=have_previous && delta!=1;
                const bool long_pause=have_previous && frame.stamp-previous_stamp>250;
                if (gap && delta>1 && delta<0x80000000U) shared.missed+=delta-1;
                previous=frame.seq;
                previous_stamp=frame.stamp;
                have_previous=true;
                if (frame.jpeg.empty()) ++shared.bad;
                else preview.mjpeg(now_ms(),frame.jpeg.data(),frame.jpeg.size());
                shared.publish(frame,long_pause);
            }
        } catch (const std::exception& e) {
            shared.disconnect(); // also suppress results still being decoded from this stream
            if (!stopping) {
                ++shared.errors;
                std::fprintf(stderr,"camera capture: %s\n",e.what());
                for (int i=0;i<10 && !stopping;++i) std::this_thread::sleep_for(100ms);
            }
        }
    }
    shared.ready.notify_all();
}

struct Stats {
    uint32_t age_sum=0,age_count=0,age_max=0;
    void latency(uint32_t age){
        age_sum+=age;++age_count;age_max=std::max(age_max,age);
    }
    uint32_t dec=0,matched=0,four=0,confirmed=0;
    uint32_t since=now_ms(), cap=0, miss=0, repl=0, bad=0, done=0, err=0, valid=0, invalid=0, rescued=0;
    void sample(const LatestFrame& frame, TxStats& tx, bool production,RowTracker::PairStats& pair) {
        const uint32_t now=now_ms(), interval=now-since;
        if (interval<5000) return;
        const uint32_t c=frame.captured, m=frame.missed, r=frame.replaced;
        const uint32_t b=frame.bad, p=frame.processed, e=frame.errors;
        uint32_t v,i,s;
        std::array<int16_t,6> last;
        {
            std::lock_guard<std::mutex> lock(tx.mutex);
            v=tx.valid; i=tx.invalid; s=tx.rescued; last=tx.last;
        }
        const uint32_t dc=frame.decoded,mc=frame.matched,fc=frame.four,cc=frame.confirmed;
        char line[640];
        std::snprintf(line,sizeof(line),"time_ms=%u interval_ms=%u capture_fps=%.2f processed_fps=%.2f "
                      "captured=%u processed=%u driver_dropped=%u overwritten=%u bad=%u camera_errors=%u "
                      "valid_sent=%u invalid_sent=%u uart_v=3 slots=%d%d%d%d mean_y=%d count=%d decoded_fps=%.2f matched_fps=%.2f four_fps=%.2f confirmed_fps=%.2f age_ms=%.1f max_age_ms=%u "
                      "pair_scale=%u pair_shift=%u pair_reject=%u pair_mix=%u pair_retry=%u tx_saved=%u\n",
                      now,interval,double(c-cap)*1000/interval,double(p-done)*1000/interval,
                      c-cap,p-done,m-miss,r-repl,b-bad,e-err,v-valid,i-invalid,
                      last[0],last[1],last[2],last[3],last[4],last[5],
                      (dc-dec)*1000./interval,(mc-matched)*1000./interval,(fc-four)*1000./interval,(cc-confirmed)*1000./interval,
                      double(age_sum)/std::max(1u,age_count),age_max,pair.scaled,pair.shifted,pair.rejected,
                      pair.mixed,pair.retried,s-rescued);
        rescued=s;
        pair={};
        age_sum=age_count=age_max=0;
        dec=dc;matched=mc;four=fc;confirmed=cc;
        std::fputs(line,stderr);
        journal.stats(now,line);
        if (production) {
            char tmp[]="/run/.digit-vision-stats-XXXXXX";
            const int fd=mkstemp(tmp);
            if (fd>=0) {
                const auto size=std::strlen(line);
                const bool written=write(fd,line,size)==ssize_t(size);
                const bool closed=close(fd)==0;
                if (!written || !closed || rename(tmp,"/run/digit-vision.stats")!=0) unlink(tmp);
            }
        }
        since=now; cap=c; miss=m; repl=r; bad=b; done=p; err=e; valid=v; invalid=i;
    }
};

#ifndef CAPTURE_LOAD_TEST
int main(int argc, char** argv) {
    // An explicit JPEG source is only used by bench tests, never by init.
    if (argc != 3 && argc != 5) return 2;
    std::vector<unsigned char> jpeg;
    if (argc == 5) {
        if (std::string(argv[3]) != "--test-jpeg") return 2;
        std::ifstream file(argv[4], std::ios::binary);
        jpeg.assign(std::istreambuf_iterator<char>(file), {});
        if (jpeg.empty()) return 2;
    }
    signal(SIGTERM,on_signal); signal(SIGINT,on_signal);
    cv::setNumThreads(1);
    const std::string executable(argv[0]);
    PrintedDigits digits(executable.substr(0,executable.find_last_of('/')+1) + "digit-templates.jpg");
    Mailbox box;
    TxStats tx;
    RowPreviewSender row_view(!jpeg.empty());
    RowConfirmation row_confirm;
    const bool production=jpeg.empty() && std::strcmp(argv[1],"/dev/video0")==0 && std::strcmp(argv[2],"/dev/ttyS1")==0;
    if(production)journal.start("/run/digit-vision.trace");
    else if(!jpeg.empty())journal.start("/tmp/digit-vision-test.trace");
    std::thread serial(uart_worker,argv[2],std::ref(box),std::ref(tx));
    RowLink link;
    if (!jpeg.empty()) {
        uint16_t seq=0;
        while (!stopping) {
            const uint32_t stamp=now_ms();
            try {
                const cv::Mat gray=cv::imdecode(jpeg,cv::IMREAD_GRAYSCALE);
                if (gray.empty()) { link.clear(); row_confirm.clear(); continue; }
                auto result=digits.analyze(gray);
                bool stable=row_confirm.observe(result.row,stamp);
                const auto id=seq++;
                auto divider=detect_red_divider(jpeg);
                auto obs=link.make(result.row,stamp,stable,divider);
                journal.frame(now_ms(),id,stamp,"SEARCH",obs.reason,(now_ms()-stamp)*1000,result.row,stable,divider,&obs);
                queue_packet(box,obs);
                row_view.send_frame(stamp,id,result.row,stable,jpeg,480,stamp,divider);
            } catch (const std::exception&) { link.clear(); row_confirm.clear(); if (!stopping) std::this_thread::sleep_for(1s); }
        }
    } else {
        LatestFrame shared;
        shared.uart=&box;
        RowPipeline pipeline(digits);
        std::thread capture(capture_worker,argv[1],std::ref(shared));
        DecodeQueue queue(shared);
        Captured frame;
        Stats stats;
        uint32_t epoch=0;
        uint32_t shown=0;
        uint32_t last_uart_frame=0;
        bool matching=false,confirm_pair=false;
        uint32_t last_preview=0;
        while (!stopping) {
            stats.sample(shared,tx,production,pipeline.pair_stats);
            cv::Mat gray;
            if (!queue.take(frame,gray)) continue;
            if (epoch!=frame.epoch) { link.clear(); row_confirm.clear(); epoch=frame.epoch;matching=confirm_pair=false;last_uart_frame=0; }
            RowPipeline::Scan scan;DigitRow row;bool hit=false;
            const auto begin=std::chrono::steady_clock::now();
            if(frame.jpeg.empty() || gray.cols!=640 || gray.rows!=480){
                if(!frame.jpeg.empty())++shared.bad;
                journal.frame(now_ms(),frame.seq,frame.stamp,"ERROR","BAD_FRAME");
                link.clear();row_confirm.clear();reset_packets(box);matching=confirm_pair=false;continue;
            }
            try {
                ++shared.decoded;
                hit=pipeline.process(gray,frame.jpeg,frame.seq,frame.stamp,epoch,row,scan);
            } catch (const std::exception&) {
                journal.frame(now_ms(),frame.seq,frame.stamp,"ERROR","BAD_FRAME");
                ++shared.bad;link.clear();row_confirm.clear();reset_packets(box);matching=confirm_pair=false;continue;
            }
            bool stable=false;
            bool fallback=!hit && !matching && !scan.gray.empty() && int32_t(scan.stamp-shown)>0;
            RedDivider divider;
            // The UART delivers about 25 rows/s. Decode colour only for a row
            // eligible for transmission; the independent tracker runs every frame.
            // Verify the very next real frame of a newly acquired pair.
            // Subsequent updates use the ordinary rate limit.
            const bool uart_due=fallback || (hit && (!matching || frame.stamp-last_uart_frame>=30 ||
                                              (confirm_pair && row.cards.size()==2)));
            confirm_pair=false;
            if(uart_due){
                try{divider=detect_red_divider(hit?frame.jpeg:scan.jpeg);}
                catch(const std::exception&){divider={};}
            }
            Observation obs;
            // Do not allow an observation from before a bad frame/restart to reach the UART.
            {
                std::lock_guard<std::mutex> lock(shared.mutex);
                if (shared.epoch!=frame.epoch) { link.clear(); row_confirm.clear(); continue; }
                if(!scan.gray.empty())++shared.processed;
                if(hit || fallback){
                    const auto& observed=hit?row:scan.analysis.row;
                    uint32_t stamp=hit?frame.stamp:scan.stamp;
                    stable=row_confirm.observe(observed,stamp);
                    if(uart_due){
                        last_uart_frame=stamp;
                        obs=link.make(observed,stamp,stable,divider);
                        confirm_pair=hit && !matching && observed.cards.size()==2 &&
                                     std::strcmp(obs.reason,"UNSTABLE")==0;
                        queue_packet(box,obs);
                    }
                }else if(matching){
                    obs=link.make({},frame.stamp,false,{});
                    obs.reason="TRACK_LOST";
                    queue_packet(box,obs);
                }
            }
            const auto now=now_ms();
            const auto cost=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-begin).count();
            const bool lost=matching && !hit;
            if(fallback){
                journal.frame(now,scan.seq,scan.stamp,"SEARCH",obs.reason,scan.search_us,
                              scan.analysis.row,stable,divider,&obs);
            }
            const bool submitted=(hit && uart_due) || lost;
            journal.frame(now,frame.seq,frame.stamp,hit?"TRACK":lost?"LOST":"WAIT",
                          submitted?obs.reason:hit?"NOT_DUE":"SEARCHING",cost,row,
                          hit && stable,hit?divider:RedDivider{},submitted?&obs:nullptr);
            stats.latency(now-frame.stamp);
            if(hit){
                ++shared.matched;if(row.cards.size()==4)++shared.four;
                if(stable)++shared.confirmed;
                if(!matching || now-shown>=45){
                    shown=now;
                }
                if(uart_due && (!matching || now-last_preview>=55)){
                    row_view.send_frame(now,frame.seq,row,stable,frame.jpeg,480,frame.stamp,divider);
                    last_preview=now;
                }
            }else if(matching){
                row_confirm.clear();
                row_view.send_frame(now,frame.seq,{},false,frame.jpeg,480,frame.stamp);shown=last_preview=now;
            }else if(fallback){
                row_view.send_frame(now,scan.seq,scan.analysis.row,stable,scan.jpeg,480,scan.stamp,divider);
                shown=scan.stamp;last_preview=now;
            }else if(now-last_preview>=85){
                row_view.send_frame(now,frame.seq,{},false,frame.jpeg,480,frame.stamp);
                last_preview=now;
            }
            matching=hit;
        }
        shared.ready.notify_all();
        capture.join();
    }
    box.ready.notify_all();
    serial.join();
}
#endif
