#include "uart_row.hpp"
#include "row_preview.hpp"
#include <cstdlib>

static DigitRow make_row(std::initializer_list<int> xs,const char* digits){
    DigitRow row;
    for(int x:xs)row.cards.push_back({{x-10,100,20,30},*digits++-'0'});
    return row;
}
static const RedDivider centered{0,320,0,479};
static void require(bool good){if(!good)std::abort();}
static void test_queue(){
    TxQueue q;
    Observation out;
    bool saved=false;
    int expired=0,reset=0,replaced=0;
    auto drop=[&](const Observation&,const char* why){
        if(!std::strcmp(why,"EXPIRED"))++expired;
        else if(!std::strcmp(why,"RESET"))++reset;
        else if(!std::strcmp(why,"REPLACED"))++replaced;
        else std::abort();
    };
    auto input=[&](uint16_t seq,uint32_t stamp,uint32_t now,int y){
        Observation a;
        a.version=3;a.seq=seq;a.frame_ms=stamp;a.valid=y>0;a.data.fill(0);
        if(y)a.data={0,7,5,0,int16_t(y),2};
        q.submit(a,now,drop);
    };
    // Room 7 at 21:17:26, real submission times and recorded TX availability.
    input(629,58864,58904,178);
    require(q.take(58930,out,saved,drop) && !saved && out.seq==629);
    input(630,58900,58948,186);
    input(631,58928,58957,0);
    require(q.take(58970,out,saved,drop) && saved && out.seq==630 && out.valid &&
            out.frame_ms==58900 && out.data[4]==186);
    std::printf("629 -> %u saved, row=%d wait=22ms age=70ms\n",out.seq,out.data[4]);
    input(632,58952,59000,0);
    input(633,58964,59005,0);
    require(q.take(59010,out,saved,drop) && !saved && out.seq==633 && !out.valid);
    require(q.empty() && replaced==2 && !expired && !reset);
    input(1,100,120,140);input(2,125,150,0);
    require(q.take(170,out,saved,drop) && saved && out.seq==1);
    require(q.take(210,out,saved,drop) && !saved && out.seq==2 && q.empty());
    input(3,300,308,141);input(4,311,315,0);
    require(q.take(359,out,saved,drop) && !saved && out.seq==4 && expired==1);
    input(5,400,500,142);input(6,501,510,0);
    require(q.take(521,out,saved,drop) && out.seq==6 && expired==2);
    input(7,700,703,143);input(8,709,712,0);input(9,715,721,148);
    require(q.take(728,out,saved,drop) && !saved && out.seq==9 && q.empty() && replaced==4);
    input(10,800,807,153);input(11,810,818,0);q.reset(drop);
    require(reset==2 && q.empty() && !q.take(830,out,saved,drop));
    input(12,900,910,158);
    require(!q.take(1925,out,saved,drop) && expired==3 && q.empty());
    input(13,2000,2180,163);
    require(q.take(2190,out,saved,drop) && out.seq==13 && out.valid);
    input(65535,UINT32_MAX-31,UINT32_MAX-9,170);input(0,1,4,0);
    require(q.take(8,out,saved,drop) && out.seq==65535 && saved);
    require(q.take(48,out,saved,drop) && out.seq==0 && !saved && q.empty());
    std::puts("queue PASS (empty updates, replacement, expiry, reset, wrap)");
}
static void check(const DigitRow& r,const char* slots,const RedDivider& divider=centered){
    RowLink link;
    require(!link.make(r,1000,false,divider).valid);
    auto obs=link.make(r,1010,true,divider);
    require(obs.valid && obs.version==3 && obs.data[4]==115 && obs.data[5]==int(r.cards.size()));
    for(int i=0;i<4;i++)require(obs.data[i]==slots[i]-'0');
    std::printf("%s ",slots);
    for(auto c:encode(obs))std::printf("%02X ",c);
    std::puts("");
}
int main(){
    test_queue();
    RowConfirmation confirm;
    RowLink pair;
    auto visible=make_row({200,430},"75");
    auto observe=[&](uint32_t stamp){
        return pair.make(visible,stamp,confirm.observe(visible,stamp),centered);
    };
    require(!observe(100).valid && !observe(100).valid && observe(112).valid);
    confirm.clear();require(!pair.make({},125,false,{}).valid);
    require(!observe(140).valid && observe(152).valid && !observe(403).valid);
    visible.cards[1].box.x+=80;
    require(!observe(415).valid);
    require(!pair.make(visible,427,true,{0,550,0,479}).valid);
    require(!pair.make(visible,439,true,{}).valid);
    auto full=make_row({100,230,410,540},"7568"),left=make_row({100,230},"56");
    check(full,"7568");
    check(left,"5600");
    check(make_row({200,430},"56"),"0560");
    check(make_row({410,540},"56"),"0056");
    check(make_row({150},"7"),"0700");
    check(make_row({500},"7"),"0070");
    check(make_row({320},"7"),"0700");
    check(make_row({150},"0"),"0000");
    check(make_row({100,200,410},"756"),"7560");
    check(make_row({200,410,540},"568"),"0568");
    check(make_row({370,445},"75"),"7500",{0,520,0,479});
    RowLink link;
    auto moving=make_row({150,430},"12");
    moving.cards[0].box.y=105;moving.cards[1].box.y=109;
    link.make(moving,900,false,centered);
    auto a=link.make(moving,910,true,centered);
    require(a.valid && a.data[4]==122);
    moving.cards[0].box.y+=3;
    a=link.make(moving,920,true,centered);
    require(a.valid && a.data[4]==124);
    link.make(full,1000,false,centered);require(link.make(full,1010,true,centered).valid);
    require(!link.make(left,1020,false,centered).valid);
    require(!link.make(left,1509,true,centered).valid);
    require(link.make(left,1510,true,centered).valid);
    require(!link.make({},1520,false,centered).valid);
    require(!link.make(left,1530,true,centered).valid);
    left.overflow=true;require(!link.make(left,1540,true,centered).valid);
    left.overflow=false;left.ambiguous=true;require(!link.make(left,1550,true,centered).valid);
    std::puts("PASS");
}
