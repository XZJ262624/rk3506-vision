// Offline tracker-only regression. Run from a directory containing
// digit-templates.jpg and the synthetic row-tests/middle-34.jpg.
// Build with -DLEGACY_TRACKER when comparing against the untimed tracker.
#include "fast_tracking.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace {
constexpr uint32_t start=1000;

void reset(RowTracker& t,const cv::Mat& g,const DigitRow& row) {
#ifdef LEGACY_TRACKER
    t.reset(g,row);
#else
    t.reset(g,row,{},start);
#endif
}

bool match(RowTracker& t,const PrintedDigits& digits,const cv::Mat& g,
           DigitRow& out,uint32_t elapsed) {
#ifdef LEGACY_TRACKER
    (void)elapsed;
    return t.match(digits,g,out);
#else
    return t.match(digits,g,out,start+elapsed);
#endif
}

// Zoom about the row midpoint and move toward the bottom of the image.
// Each test frame is sampled from the original to avoid cumulative blur.
struct Pose {
    double sx=1,sy=1,dx=0,dy=0;
    cv::Mat render(const cv::Mat& src) const {
        cv::Mat out;
        cv::Matx23d m(sx,0,320*(1-sx)+dx,0,sy,244*(1-sy)+dy);
        cv::warpAffine(src,out,m,src.size(),cv::INTER_LINEAR,cv::BORDER_REPLICATE);
        return out;
    }
    bool correct_card(const RowCard& c,int i) const {
        const double x=320+(i?51:-51)*sx+dx,y=244+dy;
        if(c.digit!=3+i || std::abs(digit_row::cx(c.box)-x)>8 ||
           std::abs(digit_row::cy(c.box)-y)>8)return false;
        const cv::Rect truth(cvRound(x-36*sx),cvRound(y-48*sy),
                             cvRound(72*sx),cvRound(96*sy));
        const int overlap=(truth&c.box).area();
        return 2*overlap>=truth.area()+c.box.area()-overlap;
    }
    bool correct(const DigitRow& row) const {
        return !row.ambiguous && !row.overflow && row.cards.size()==2 &&
               correct_card(row.cards[0],0) && correct_card(row.cards[1],1);
    }
};

struct Test {
    const PrintedDigits& digits;
    cv::Mat seed;
    DigitRow ref;
    int errors=0;

    void sequence(const char* name,bool zoom,int first,int direction) {
        RowTracker t;
        reset(t,seed,ref);
        int correct=0,wrong=0,miss=0,stopped=0,first_hit=-1;
        long long duration=0;
        // ~77 Hz. For the delayed case the detector returns a frame nine
        // captures old. Stop moving at frame 18 and hold for five frames.
        for(int i=first;i<=23;++i){
            const double n=direction*std::min(i,18);
            const Pose p{zoom?1+.007*n:1,zoom?1+.013*n:1,.25*n,2*n};
            auto image=p.render(seed);
            DigitRow out;
            const auto begin=std::chrono::steady_clock::now();
            const bool hit=match(t,digits,image,out,i*13);
            duration+=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-begin).count();
            if(!hit){++miss;continue;}
            if(!p.correct(out)){++wrong;continue;}
            if(first_hit<0)first_hit=i;
            ++correct;
            stopped+=i>18;
        }
        std::printf("%s correct=%d wrong=%d miss=%d first_hit=%d stop=%d/5 mean_us=%lld\n",
                    name,correct,wrong,miss,first_hit,stopped,duration/(24-first));
        errors+=wrong;
        if(!zoom && miss)++errors;
#ifndef LEGACY_TRACKER
        // Require a match while still moving and after the scale change.
        if(zoom && (miss || stopped!=5))++errors;
#endif
    }

    // One ink component grows beyond translation-only matching. A thin
    // reflection splits the other into two short components, but preserves
    // nearly all of its strokes. Exercise both orders of the two methods.
    void mixed_pair(int enlarged) {
        const int split=1-enlarged;
        const cv::Rect half(320*enlarged,0,320,480);
        const cv::Rect card(231+102*split,194,76,100);
        auto broken=seed.clone();
        broken(cv::Rect(241+102*split,243,56,2)).setTo(246);
        RowTracker t;
        reset(t,seed,ref);
        int correct=0,miss=0,wrong=0,accepted=0;
        for(int i=0;i<4;++i){
            const double dy=24+2*i;
            const Pose zoom{1.126,1.234,0,dy},shift{1,1,0,dy};
            auto image=shift.render(broken);
            zoom.render(seed)(half).copyTo(image(half));
            DigitRow out;
            if(!match(t,digits,image,out,117+13*i)){++miss;continue;}
            if(out.ambiguous || out.overflow || out.cards.size()!=2 ||
               !zoom.correct_card(out.cards[enlarged],enlarged) ||
               !shift.correct_card(out.cards[split],split) ||
               out.cards[enlarged].box.height<=ref.cards[enlarged].box.height){
                ++wrong;continue;
            }
            ++correct;
        }
        // Keep the enlarged side visible and verify that a missing or
        // substituted companion cannot be inferred from prior matches.
        for(int i=0;i<2;++i){
            auto modified=seed.clone();
            if(i)seed(cv::Rect(231+102*enlarged,194,76,100)).copyTo(modified(card));
            else modified(card).setTo(238);
            const double dy=32+2*i;
            auto image=Pose{1,1,0,dy}.render(modified);
            Pose{1.126,1.234,0,dy}.render(seed)(half).copyTo(image(half));
            DigitRow out;
            if(match(t,digits,image,out,169+13*i) || !out.cards.empty())++accepted;
        }
        std::printf("mixed_zoom_%d_split_%d correct=%d wrong=%d miss=%d false_accept=%d/2\n",
                    3+enlarged,3+split,correct,wrong,miss,accepted);
        errors+=wrong+accepted;
#ifndef LEGACY_TRACKER
        errors+=miss;
#endif
    }

    void reject(const char* name,const cv::Mat& other) {
        RowTracker t;
        reset(t,seed,ref);
        DigitRow out;
        if(!match(t,digits,seed,out,13) || !Pose{}.correct(out)){
            std::printf("%s seed match failed\n",name);
            ++errors;return;
        }
        int accepted=0;
        for(int i=2;i<=5;++i){
            const Pose p{1+.007*i,1+.013*i,.25*i,2.*i};
            const bool hit=match(t,digits,p.render(other),out,i*13);
            if(hit || !out.cards.empty())++accepted;
        }
        std::printf("%s false_accept=%d/4\n",name,accepted);
        errors+=accepted;
    }
};
}

int main(){
    cv::setNumThreads(1);
    PrintedDigits digits("digit-templates.jpg");
    const auto seed=cv::imread("row-tests/middle-34.jpg",cv::IMREAD_GRAYSCALE);
    if(seed.size()!=cv::Size(640,480))return 2;
    Test test{digits,seed,digits.analyze(seed).row};
    if(!Pose{}.correct(test.ref)){
        std::puts("expected synthetic 34 fixture at original coordinates");
        return 2;
    }
    test.sequence("translate",false,1,1);
    test.sequence("approach",true,1,1);
    test.sequence("delayed_117ms",true,9,1);
    test.sequence("recede",true,1,-1);
    test.mixed_pair(0);
    test.mixed_pair(1);
    const cv::Rect left(231,194,76,100),right(333,194,76,100);
    auto other=seed.clone();
    other(left).setTo(238);
    test.reject("left_occluded",other);
    other=seed.clone();
    other(right).setTo(238);
    test.reject("right_occluded",other);
    seed(left).copyTo(other(right));
    test.reject("changed_to_33",other);
    seed(right).copyTo(other(left));
    test.reject("swapped_to_43",other);
    test.reject("blank",cv::Mat(seed.size(),CV_8U,cv::Scalar(238)));
#ifndef LEGACY_TRACKER
    RowTracker t;DigitRow row;
    t.reset(seed,test.ref,{},UINT32_MAX-9);
    if(!t.match(digits,seed,row,5))++test.errors;
    if(t.match(digits,seed,row,256) || !row.cards.empty())++test.errors;
    // After one side moves and the other disappears, require a new
    // observation of the complete pair before resuming.
    reset(t,seed,test.ref);
    auto hidden=seed.clone();
    hidden(right).setTo(238);
    if(match(t,digits,Pose{1.06,1.12,1.,18.}.render(hidden),row,117) ||
       !row.cards.empty())++test.errors;
    const Pose visible{1.07,1.13,1.,20.};
    if(!match(t,digits,visible.render(seed),row,130) || !visible.correct(row))++test.errors;
#endif
    std::printf("errors=%d\n",test.errors);
    return test.errors?1:0;
}
