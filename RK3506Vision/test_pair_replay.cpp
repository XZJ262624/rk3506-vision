// Board-only replay of the available 320x240 frames. The target is never
// passed to reset(). Full searches on the target serve only as a cross-check.
#include "fast_tracking.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace std;
struct Image {
    uint32_t seq,stamp;
    cv::Mat gray;
    DigitRow detected;
};
// Independent reference in the original 640x480 coordinates. 1791..94
// are the original camera detector boxes. 1795 is measured from the video.
static bool room3_position(unsigned packet,const DigitRow& row){
    const cv::Rect truth[][2]={
        {{191,66,98,56},{360,70,97,57}},
        {{181,88,105,59},{364,86,101,65}},
        {{168,102,111,69},{362,106,111,71}},
        {{162,125,113,71},{366,128,113,73}},
        {{136,158,134,92},{368,164,127,89}}
    };
    if(packet<1791 || packet>1795 || row.cards.size()!=2)return false;
    for(int i=0;i<2;++i){
        const auto& r=row.cards[i].box;const auto& b=truth[packet-1791][i];
        if(!digit_row::same_card(r,b) || std::abs(digit_row::cx(r)-digit_row::cx(b))>10 ||
           std::abs(digit_row::cy(r)-digit_row::cy(b))>8)return false;
    }
    return true;
}
static string label(const DigitRow& row){
    string s;
    for(const auto& c:row.cards)s+=c.digit<0?'?':char('0'+c.digit);
    return s.empty()?"-":s;
}
int main(int argc,char** argv){
    const bool seed_boxes=argc==13 && string(argv[3])=="--seed" && string(argv[2]).size()==2;
    const bool room3=argc==4 && string(argv[3])=="--room3";
    if(argc!=3 && !room3 && !seed_boxes)return 2;
    cv::setNumThreads(1);PrintedDigits digits("digit-templates.jpg");
    vector<Image> frames;
    ifstream in(argv[1],ios::binary);
    Image f;
    cv::Mat small(240,320,CV_8UC1);
    while(in.read((char*)&f.seq,4)){
        if(!in.read((char*)&f.stamp,4)||!in.read((char*)small.data,320*240))return 3;
        cv::resize(small,f.gray,{640,480},0,0,cv::INTER_LINEAR);
        f.detected=digits.analyze(f.gray).row;
        // Optional tracker-only test on compressed video. Supply two boxes on
        // ONE reference image; no box or label is given for any later image.
        if(seed_boxes){
            f.detected={};
            if(f.seq==stoul(argv[4])){
                for(int i=0;i<2;++i){
                    auto a=argv+5+4*i;
                    cv::Rect b(stoi(a[0]),stoi(a[1]),stoi(a[2]),stoi(a[3]));
                    if(b.empty() || (b&cv::Rect(0,0,640,480))!=b)return 2;
                    float x=b.x,y=b.y,r=b.br().x-1,t=b.br().y-1;
                    f.detected.cards.push_back({b,argv[2][i]-'0',{{{x,y},{r,y},{r,t},{x,t}}}});
                }
                cout<<"external seed ";
            }
        }
        cout<<f.seq<<" seed="<<label(f.detected)<<" ambiguous="<<f.detected.ambiguous;
        for(auto& c:f.detected.cards)cout<<" "<<c.box.x<<","<<c.box.y<<","<<c.box.width<<","<<c.box.height;
        cout<<endl;
        frames.push_back(std::move(f));
    }
    int pairs=0,hits=0,wrong=0;
    for(size_t i=1;i<frames.size();++i){
        auto& a=frames[i-1];auto& b=frames[i];
        if(label(a.detected)!=argv[2] || a.detected.ambiguous || a.detected.overflow)continue;
        ++pairs;RowTracker tracker;DigitRow row;
        auto begin=chrono::steady_clock::now();
#ifdef LEGACY_TRACKER
        tracker.reset(a.gray,a.detected);
        bool ok=tracker.match(digits,b.gray,row);
#else
        tracker.reset(a.gray,a.detected,{},a.stamp);
        bool ok=tracker.match(digits,b.gray,row,b.stamp);
#endif
        auto us=chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now()-begin).count();
        cout<<a.seq<<"->"<<b.seq<<" dt="<<b.stamp-a.stamp<<" us="<<us<<" match="<<label(row);
        if(ok){
            ++hits;wrong+=label(row)!=argv[2] || (room3 && !room3_position(b.seq,row));
            for(auto& c:row.cards)cout<<" "<<c.box.x<<","<<c.box.y<<","<<c.box.width<<","<<c.box.height;
        }
        cout<<endl;
    }
    cout<<"seeded="<<pairs<<" tracked="<<hits<<" wrong="<<wrong<<endl;
    // Use one detected reference across successive available captures.
    // Do not refresh it with the detected labels of the later images.
    int chain_hits=0;
    for(size_t i=0;i+1<frames.size();++i){
        auto& a=frames[i];
        if(label(a.detected)!=argv[2] || a.detected.ambiguous || a.detected.overflow)continue;
        RowTracker tracker;
#ifdef LEGACY_TRACKER
        tracker.reset(a.gray,a.detected);
#else
        tracker.reset(a.gray,a.detected,{},a.stamp);
#endif
        cout<<"chain from "<<a.seq;
        for(size_t j=i+1;j<frames.size() && frames[j].stamp-a.stamp<=600;j++){
            auto& b=frames[j];
            DigitRow row;
#ifdef LEGACY_TRACKER
            bool hit=tracker.match(digits,b.gray,row);
#else
            bool hit=tracker.match(digits,b.gray,row,b.stamp);
#endif
            cout<<" "<<b.seq<<"="<<label(row);
            if(hit){
                if(room3 && !room3_position(b.seq,row))++wrong;
                if(a.seq==1790 || seed_boxes)++chain_hits;
                double y=0;
                for(auto& c:row.cards)y+=digit_row::cy(c.box);
                cout<<"@"<<y/row.cards.size();
            }
        }
        cout<<endl;
    }
#ifndef LEGACY_TRACKER
    if(room3 && (hits<3 || chain_hits<4))return 1;
    if(seed_boxes && !chain_hits)return 1;
#endif
    return !pairs||wrong?1:0;
}
