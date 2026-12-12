#pragma once
#include "printed_digits.hpp"
#include "red_divider.hpp"
#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

// A row is confirmed only on successive processed frames. Never hold a digit
// across loss, a rejected card, a camera discontinuity, or a long pause.
class RowConfirmation {
    DigitRow previous;
    uint32_t stamp=0;
    bool initialized=false;
public:
    void clear() { previous.cards.clear(); initialized=false; }
    bool observe(const DigitRow& row,uint32_t now) {
        bool eligible=!row.cards.empty() && row.cards.size()<=4 && !row.overflow && !row.ambiguous;
        for (const auto& c : row.cards) if (c.digit<0) eligible=false;
        bool good=eligible && initialized && now!=stamp && now-stamp<=250 && previous.cards.size()==row.cards.size();
        if (good) for (size_t i=0;i<row.cards.size();++i) {
            const auto& a=previous.cards[i]; const auto& b=row.cards[i];
            const int common=(a.box & b.box).area();
            if (a.digit!=b.digit || common*3 < std::max(a.box.area(),b.box.area())) { good=false; break; }
        }
        if (eligible) { previous=row; initialized=true; stamp=now; } else clear();
        return good;
    }
};

// Each optional local UNIX datagram includes raw JPEG bytes and boxes computed
// from those exact bytes. A slow or closed preview cannot block UART or V4L2.
class RowPreviewSender {
    int fd=-1;
    uint32_t last=0;
    bool tried=false;
    bool bench=false;
public:
    explicit RowPreviewSender(bool test_source=false):bench(test_source){}
    RowPreviewSender(const RowPreviewSender&)=delete;
    ~RowPreviewSender(){ if(fd>=0) close(fd); }
    void send_frame(uint32_t now,uint32_t seq,const DigitRow& row,bool confirmed,
                    const std::vector<uchar>& jpeg,int valid_height=480,uint32_t frame_ms=0,
                    const RedDivider& divider={}) noexcept {
        if (jpeg.empty() || jpeg.size()>256u*1024 || row.cards.size()>4) return;
        if(fd<0) {
            if(tried && now-last<500) return;
            tried=true; last=now;
            int s=socket(AF_UNIX,SOCK_DGRAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);
            if(s<0) return;
            const int buf=268288;
            setsockopt(s,SOL_SOCKET,SO_SNDBUF,&buf,sizeof(buf));
            const char* path=bench?"medicinecar-digit-row-test-v1":"medicinecar-digit-row-v1";
            const size_t len=std::strlen(path);
            sockaddr_un addr{}; addr.sun_family=AF_UNIX;
            std::memcpy(addr.sun_path+1,path,len);
            if(connect(s,reinterpret_cast<sockaddr*>(&addr),offsetof(sockaddr_un,sun_path)+1+len)<0) {
                close(s); return;
            }
            fd=s;
        }
        char json[640];
        int n=std::snprintf(json,sizeof(json),"{\"seq\":%u,\"stable\":%s,\"overflow\":%s,\"ambiguous\":%s,\"valid_height\":%d,\"cards\":[",
            seq,confirmed?"true":"false",row.overflow?"true":"false",row.ambiguous?"true":"false",valid_height);
        if(n<=0 || size_t(n)>=sizeof(json)) return;
        for(size_t i=0;i<row.cards.size();++i) {
            const auto& c=row.cards[i]; const auto& r=c.box;
            int m=std::snprintf(json+n,sizeof(json)-n,"%s[%d,%d,%d,%d,%d]",i?",":"",r.x,r.y,r.width,r.height,c.digit);
            if(m<=0 || size_t(m)>=sizeof(json)-n) return;
            n+=m;
        }
        char red[80];
        divider.json(red,sizeof(red));
        int tail=std::snprintf(json+n,sizeof(json)-n,"],\"frame_ms\":%u,\"divider\":%s}",frame_ms,red);
        if(tail<=0 || size_t(tail)>=sizeof(json)-n)return;
        n+=tail;
        uint32_t net=htonl(uint32_t(n));
        iovec vec[]={{&net,sizeof(net)},{json,size_t(n)},{const_cast<uchar*>(jpeg.data()),jpeg.size()}};
        msghdr msg{};msg.msg_iov=vec;msg.msg_iovlen=3;
        if(sendmsg(fd,&msg,MSG_DONTWAIT|MSG_NOSIGNAL)<0 && errno!=EAGAIN && errno!=EWOULDBLOCK &&
           errno!=ENOBUFS && errno!=EINTR) {close(fd);fd=-1;last=now;}
    }
};
