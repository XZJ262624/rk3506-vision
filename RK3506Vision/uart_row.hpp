#pragma once
#include "uart_v1.hpp"
#include "digit_row.hpp"
#include "red_divider.hpp"

// V3: four digit slots, mean card-center row, card count.
class RowLink {
    uint16_t seq=0;
    std::array<int16_t,6> previous{};
    uint32_t last_stamp=0,last_full=0;
    int recent_count=0;
public:
    void clear(){previous={};recent_count=0;}
    Observation make(const DigitRow& row,uint32_t stamp,bool stable,const RedDivider& divider){
        Observation out;
        out.version=3;out.seq=seq++;out.frame_ms=stamp;out.data.fill(0);
        int n=int(row.cards.size());
        auto reject=[&](const char* reason){
            previous={};out.reason=reason;return out;
        };
        if(n>4 || row.overflow || row.ambiguous)return reject("AMBIGUOUS");
        if(!n)return reject("NO_CARD");
        int left=0, twice_y_sum=0;
        bool seen_right=false;
        for(const auto& c:row.cards){
            if(c.digit<0 || c.digit>9)return reject("DIGIT_FAIL");
            double y=digit_row::cy(c.box);
            double dx=digit_row::cx(c.box)-divider.x_at(y);
            if(!divider.covers(y))return reject("RED_LOST");
            bool on_left=dx<0 || (n==1 && std::abs(dx)<=12);
            if((n>1 && std::abs(dx)<1) || (on_left && seen_right))return reject("AMBIGUOUS");
            left+=on_left;
            seen_right|=!on_left;
            twice_y_sum+=2*c.box.y+c.box.height;
        }
        int flags=0;
        if(left>2 || n-left>2)return reject("AMBIGUOUS");
        std::array<int16_t,6> data{};
        for(int i=0;i<n;++i){
            int slot=2-left+i;
            data[slot]=row.cards[i].digit;
            flags|=1<<slot;
        }
        data[4]=flags;data[5]=n;
        bool agree=stable && previous==data && stamp!=last_stamp && stamp-last_stamp<=250;
        previous=data;last_stamp=stamp;
        // Do not transmit a brief dropout of the outer pair as a new turn.
        if(!agree){out.reason="UNSTABLE";return out;}
        if(n<recent_count && stamp-last_full<500){out.reason="COUNT_DROP";return out;}
        recent_count=n;last_full=stamp;
        out.valid=true;out.data=data;out.reason="OK";
        // Confirm slot identity independently of motion; report this frame's y.
        out.data[4]=std::clamp((twice_y_sum+n)/(2*n),0,479);
        return out;
    }
};
