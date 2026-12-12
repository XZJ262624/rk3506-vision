#pragma once
#include "uart_row.hpp"
#include <sys/random.h>
#include <cstdio>
#include <cstring>

// Bounded tmpfs journal. A reader checks the slot number, then the published
// high-water mark. The recognition threads never wait for network or disk I/O.
class VisionTrace {
    static constexpr unsigned slots=16384, bytes=512;
    int fd=-1;
    uint32_t next=0;
    std::mutex lock;
    void publish(const char* line,int length){
        if(fd<0 || length<=0 || length>int(bytes)-5)return;
        std::lock_guard<std::mutex> guard(lock);
        const uint32_t index=next+1;
        char block[bytes];
        std::memcpy(block,&index,4);
        std::memcpy(block+4,line,length+1);
        const int size=length+5;
        if(pwrite(fd,block,size,16+(next%slots)*bytes)==size &&
           pwrite(fd,&index,4,12)==4)next=index;
    }
    static void values(char* buffer,size_t size,const Observation* obs){
        if(!obs){std::snprintf(buffer,size,"[]");return;}
        const auto& d=obs->data;
        std::snprintf(buffer,size,"[%d,%d,%d,%d,%d,%d]",d[0],d[1],d[2],d[3],d[4],d[5]);
    }
public:
    void start(const char* path){
        uint32_t header[4]={0x3154465a,0,0,0};
        if(getrandom(header+1,8,0)!=8)return;
        char tmp[128];
        std::snprintf(tmp,sizeof(tmp),"%s.XXXXXX",path);
        int file=mkstemp(tmp);
        if(file<0)return;
        if(write(file,header,sizeof(header))!=sizeof(header) || rename(tmp,path)!=0){
            close(file);unlink(tmp);return;
        }
        fd=file;
    }
    ~VisionTrace(){if(fd>=0)close(fd);}
    void tx(const Observation& obs,const char* status,uint32_t when){
        char line[bytes],data[50];
        values(data,sizeof(data),&obs);
        int n=std::snprintf(line,sizeof(line),
            R"({"kind":"tx","time_ms":%u,"uart_seq":%u,"frame_ms":%u,"valid":%d,"data":%s,"status":"%s"})",
            when,obs.seq,obs.frame_ms,obs.valid,data,status);
        publish(line,n);
    }
    void stats(uint32_t when,const char* stats_line){
        char line[bytes];
        int n=std::snprintf(line,sizeof(line),R"({"kind":"stats","time_ms":%u,"line":"%.*s"})",
                            when,int(std::strcspn(stats_line,"\n")),stats_line);
        publish(line,n);
    }
    void frame(uint32_t when,uint32_t id,uint32_t stamp,const char* mode,const char* reason,
               uint32_t cost=0,const DigitRow& row={},bool stable=false,
               const RedDivider& divider={},const Observation* obs=nullptr){
        if(fd<0)return;
        char line[bytes],data[50],red[80],cards[160]="";
        values(data,sizeof(data),obs);
        divider.json(red,sizeof(red));
        size_t used=0;
        for(const auto& c:row.cards){
            const auto& b=c.box;
            int n=std::snprintf(cards+used,sizeof(cards)-used,"%s[%d,%d,%d,%d,%d]",
                                used?",":"",b.x,b.y,b.width,b.height,c.digit);
            if(n<0 || size_t(n)>=sizeof(cards)-used)return;
            used+=n;
        }
        int n=std::snprintf(line,sizeof(line),
            R"({"kind":"frame","time_ms":%u,"frame_id":%u,"frame_ms":%u,"mode":"%s","stable":%d,"reason":"%s","cards":[%s],"divider":%s,"cost_us":%u,"uart_seq":%d,"data":%s,"valid":%d})",
            when,id,stamp,mode,stable,reason,cards,red,cost,obs?int(obs->seq):-1,data,obs && obs->valid);
        publish(line,n);
    }
};
