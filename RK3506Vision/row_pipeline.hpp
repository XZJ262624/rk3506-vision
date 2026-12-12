#pragma once
#include "fast_tracking.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

// The background search always examines a whole, independently decoded image.
// A single replaceable input prevents a backlog when the vehicle moves.
class RowPipeline {
public:
    // This RK3506 routes DWC2 interrupts to CPU1. Leave the capture thread
    // unrestricted and separate JPEG decoding from the full-image search.
    static void place_thread(unsigned core){
#ifdef __linux__
        cpu_set_t allowed;
        if(sched_getaffinity(0,sizeof(allowed),&allowed)!=0 || !CPU_ISSET(2,&allowed)
           || !CPU_ISSET(0,&allowed))return;
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(core,&mask);
        sched_setaffinity(0,sizeof(mask),&mask);
#endif
    }
    struct Scan {
        cv::Mat gray;
        std::vector<uchar> jpeg;
        uint32_t seq=0,stamp=0,epoch=0;
        uint32_t search_us=0;
        DigitAnalysis analysis;
    };
private:
    const PrintedDigits& digits;
    std::mutex lock;
    std::condition_variable wake;
    Scan pending,completed;
    bool done=false,busy=false;
    RowTracker tracker,alternate;
    uint32_t alternate_time=0;
    DigitRow last;
    DigitRow prior_search;
    uint32_t prior_time=0;
    bool needs_confirmation(const DigitRow& r,uint32_t stamp)const{
        if(r.cards.empty()||r.cards.size()>=4)return false;
        // A lost outer border leaves no internal gap. Require a second
        // independent scan before replacing a recent longer row.
        bool gap=stamp-reference_time<=600 && r.cards.size()<last.cards.size();
        for(size_t i=1;i<r.cards.size();++i){
            const auto& a=r.cards[i-1].box;const auto& b=r.cards[i].box;
            gap|=b.x-a.br().x>.75*(a.width+b.width)/2;
        }
        if(!gap)return false;
        if(stamp-prior_time>350||r.cards.size()!=prior_search.cards.size())return true;
        for(size_t i=0;i<r.cards.size();++i)
            if(r.cards[i].digit!=prior_search.cards[i].digit)return true;
        return false;
    }
    uint32_t reference_time=0,epoch=0;
    std::thread worker;
    void search(){
        place_thread(0);
        for(;;){
            Scan s;
            {
                std::unique_lock<std::mutex> guard(lock);
                wake.wait(guard,[&]{return done||!pending.gray.empty();});
                if(done)return;
                s=std::move(pending);
            }
            auto begin=std::chrono::steady_clock::now();
            try{s.analysis=digits.analyze(s.gray);}
            catch(const std::exception&){s.analysis={};}
            s.search_us=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-begin).count();
            std::lock_guard<std::mutex> guard(lock);
            completed=std::move(s);
            busy=false;
        }
    }
public:
    // Tracker attempts, including alternate and new templates on the same frame.
    RowTracker::PairStats pair_stats;
    explicit RowPipeline(const PrintedDigits& d):digits(d),worker(&RowPipeline::search,this){}
    ~RowPipeline(){
        {std::lock_guard<std::mutex> guard(lock);done=true;}
        wake.notify_one();worker.join();
    }
    bool process(const cv::Mat& gray,const std::vector<uchar>& jpeg,uint32_t seq,uint32_t stamp,
                 uint32_t generation,DigitRow& row,Scan& scan){
        if(epoch!=generation){epoch=generation;tracker={};alternate={};last={};prior_search={};}
        {
            std::lock_guard<std::mutex> guard(lock);
            if(!completed.gray.empty()){
                if(completed.epoch==generation && stamp-completed.stamp<=250)scan=std::move(completed);
                else completed={};
            }
            // Hand off only when a search can start. No repeated JPEG
            // copies while the previous full-frame search is in flight.
            if(!busy){
                pending.gray=gray; pending.jpeg=jpeg;
                pending.seq=seq;pending.stamp=stamp;pending.epoch=generation;
                busy=true;wake.notify_one();
            }
        }
        bool ok=stamp-reference_time<=600 && tracker.match(digits,gray,row,stamp,&pair_stats);
        // A new outline can be less accurate than the preceding one. Retry
        // the same fresh pixels with the previous geometry, never its result.
        if(!ok && stamp-alternate_time<=350 && alternate.match(digits,gray,row,stamp,&pair_stats)){
            std::swap(tracker,alternate);
            std::swap(reference_time,alternate_time);
            ok=true;
        }
        if(!scan.gray.empty()){
            auto& detected=scan.analysis.row;
            bool uncertain=needs_confirmation(detected,scan.stamp);
            prior_search=detected; prior_time=scan.stamp;
            // A partial scan can validate an existing lock, but cannot
            // supply missing labels. Every tracked glyph must still match.
            if(ok && !detected.overflow && !detected.ambiguous &&
               detected.cards.size()>=2 && detected.cards.size()<=row.cards.size()){
                size_t i=0,agreed=0;
                for(const auto& c:detected.cards){
                    while(i<row.cards.size()){
                        const auto& a=row.cards[i++];
                        if(a.digit==c.digit && digit_row::same_card(a.box,c.box)){
                            ++agreed;break;
                        }
                    }
                }
                if(agreed==detected.cards.size())reference_time=scan.stamp;
            }
            if(uncertain&&!detected.overflow&&!detected.ambiguous){
                detected.ambiguous=true;
                if(ok)last=row;
                return ok;
            }
            if(detected.overflow||detected.ambiguous){tracker={};alternate={};last={};return false;}
            // A slow scan can miss a thin border. Keep more cards only when
            // their strokes were all matched independently on this new frame.
            if(!ok || detected.cards.size()>=row.cards.size()){
                RowTracker next;DigitRow fresh;
                next.reset(scan.gray,detected,ok?row:last,scan.stamp);
                if(next.match(digits,gray,fresh,stamp,&pair_stats)){
                    bool same=ok && fresh.cards.size()==row.cards.size();
                    for(size_t i=0;same && i<row.cards.size();++i)
                        same=row.cards[i].digit==fresh.cards[i].digit &&
                            digit_row::same_card(row.cards[i].box,fresh.cards[i].box);
                    if(same){
                        // Keep the proven stencil while it still passes;
                        // the new fit is ready for scale or viewpoint changes.
                        alternate=std::move(next);alternate_time=scan.stamp;
                    }else{
                        alternate={};
                        tracker=std::move(next);row=std::move(fresh);
                    }
                    reference_time=scan.stamp;ok=true;
                }
            }
        }
        if(ok)last=row;
        return ok;
    }
};
