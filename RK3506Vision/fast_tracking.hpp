#pragma once
#include "printed_digits.hpp"
#include "pair_motion.hpp"

// A full-frame detector supplies geometry and a camera-specific exemplar.
// No output is carried forward without a fresh match of the actual strokes.
class RowTracker {
    static constexpr int W=40,H=54,N=W*H;
    struct Track {
        RowCard card;
        PairMotion motion;
        int dx=0,dy=0,vx=0,vy=0,ink=0,initial_cut=0;
        int offset[N];
        uchar reference[N];
        bool inside(int x,int y)const{
            const auto& b=card.box;
            return b.x+x>=0 && b.y+y>=0 && b.br().x+x<=640 && b.br().y+y<=480;
        }
        int sample(const uchar* base,uchar* mask,int& threshold,int delta=0)const{
            int hist[32]={};
            for(int i=0;i<N;i++)++hist[base[offset[i]+delta]>>3];
            int hi=31,lo=0,n=0;
            while(hi>0 && (n+=hist[hi])<N/4)--hi;
            n=0;while(lo<31 && (n+=hist[lo])<N/14)++lo;
            if(hi-lo<5)return 0;
            threshold=(lo+hi+1)*4;
            int count=0;
            for(int i=0;i<N;i++)count+=(mask[i]=base[offset[i]+delta]<threshold);
            return count;
        }
        bool init(const cv::Mat& g,const RowCard& c){
            if(c.digit<0)return false;
            card=c;
            cv::Point2f dst[4]={{0,0},{1,0},{1,1},{0,1}};
            auto map=cv::getPerspectiveTransform(dst,c.quad.data());
            const auto m=map.ptr<double>();
            for(int y=0;y<H;y++)for(int x=0;x<W;x++){
                double u=.084+.832*(x+.5)/W,v=.075+.85*(y+.5)/H;
                double d=m[6]*u+m[7]*v+1;
                int sx=cvRound((m[0]*u+m[1]*v+m[2])/d),sy=cvRound((m[3]*u+m[4]*v+m[5])/d);
                sx=std::clamp(sx,0,g.cols-1);sy=std::clamp(sy,0,g.rows-1);
                if(!c.box.contains(cv::Point(sx,sy)))return false;
                offset[y*W+x]=sy*640+sx;
            }
            ink=sample(g.data,reference,initial_cut);
            return ink>N/14 && ink<N*2/3;
        }
        int error(const cv::Mat& g,int x,int y,int cut,int bound)const{
            if(!inside(x,y))return 10000;
            int total=0;
            for(int j=1;j<H;j+=4){
                for(int i=j*W+1;i<(j+1)*W;i+=4)
                    total+=(g.data[offset[i]+y*640+x]<cut)!=reference[i];
                if(total>=bound)break;
            }
            return total;
        }
        bool verify(const PrintedDigits& detector,const uchar* mask,int count,bool* retried=nullptr)const{
            if(!count)return false;
            int common=0,l=W,r=-1,t=H,b=-1;
            for(int j=0;j<H;j++)for(int i=0;i<W;i++){
                int k=j*W+i;if(!mask[k])continue;
                common+=reference[k];l=std::min(l,i);r=std::max(r,i);t=std::min(t,j);b=std::max(b,j);
            }
            int total=ink+count-common;
            if(common*100<total*68 || b-t<H/3 || r-l<1)return false;
            int current=detector.quick_glyph(mask+t*W+l,W,r-l+1,b-t+1);
            if(current>=0)return current==card.digit;
            if(common*100>=total*84)return true;
            if(!retried || motion.original.empty())return false;
            // Foreshortened cards can include bits of the printed border.
            // Scaled sampling already maps the two detected ink rectangles
            // onto each other. Recheck just their shared stencil footprint.
            uchar clean[N]={};
            int a=0,both=0,c=0;
            l=W;r=-1;t=H;b=-1;
            for(int k=0;k<N;++k){
                if(!mask[k] && !reference[k])continue;
                if(!motion.original.contains(cv::Point(offset[k]%640,offset[k]/640)))continue;
                a+=reference[k];
                if(!mask[k])continue;
                clean[k]=1;++c;both+=reference[k];
                l=std::min(l,k%W);r=std::max(r,k%W);t=std::min(t,k/W);b=std::max(b,k/W);
            }
            // Keep >=90% of actual ink in each frame and the full unknown-
            // glyph IoU requirement. Never override a conflicting digit.
            if(a*10<ink*9 || c*10<count*9 || both*100<(a+c-both)*84 || b-t<H/3 || r-l<1)return false;
            const int isolated=detector.quick_glyph(clean+t*W+l,W,r-l+1,b-t+1);
            if(isolated>=0 && isolated!=card.digit)return false;
            *retried=true;
            return true;
        }
        bool scaled(const PrintedDigits& detector,const cv::Mat& g,uint32_t now,int cut,
                    RowCard& out,cv::Rect& found,bool& retried)const{
            if(!motion.predict(g,cut,now,found) || !motion.project(found,card,out))return false;
            // Map the original perspective samples onto the current image.
            // Pixel centres change with scale. Never update from a prediction.
            const auto& ref=motion.original;
            // Camera offsets repeat across the 40x54 stencil. Compute the
            // pixel-centre mapping once per input column / row on Cortex-A7.
            int xs[640],ys[480];
            auto map=[](int* lut,int lo,int hi,int anchor,int width,int dst,int size){
                for(int i=lo;i<hi;i++){
                    int n=(2*(i-anchor)+1)*size;
                    lut[i]=dst+(n-(n<0?2*width-1:0))/(2*width);
                }
            };
            map(xs,card.box.x,card.box.br().x,ref.x,ref.width,found.x,found.width);
            map(ys,card.box.y,card.box.br().y,ref.y,ref.height,found.y,found.height);
            uchar mask[N];int count=0;
            for(int k=0;k<N;k++){
                int x=xs[offset[k]%640],y=ys[offset[k]/640];
                if(unsigned(x)>=640 || unsigned(y)>=480)return false;
                count+=(mask[k]=g.data[y*640+x]<cut);
            }
            return verify(detector,mask,count,&retried);
        }
        bool match_one(const PrintedDigits& detector,const cv::Mat& g,uint32_t now,
                       RowCard& out,cv::Rect& ink,bool& retried)const{
            if(scaled(detector,g,now,initial_cut,out,ink,retried))return true;
            // A short change in illumination can merge or split the ink.
            // Re-measure contrast on this frame once, with unchanged glyph checks.
            if(!motion.original.empty() && now-motion.stamp<=50 && inside(dx+vx,dy+vy)){
                uchar mask[N];int cut=0;
                if(sample(g.data,mask,cut,(dy+vy)*640+dx+vx) && cut!=initial_cut &&
                   scaled(detector,g,now,std::clamp(cut,initial_cut-32,initial_cut+32),out,ink,retried)){
                    retried=true;
                    return true;
                }
            }
            ink={};
            return read(detector,g,out);
        }
        bool read(const PrintedDigits& detector,const cv::Mat& g,RowCard& out)const{
            uchar mask[N];int cut=0;
            int px=dx+vx,py=dy+vy;
            if(!inside(px,py)){px=dx;py=dy;}
            int count=sample(g.data,mask,cut,py*640+px);
            if(!count)cut=initial_cut;
            int bx=px,by=py,best=error(g,px,py,cut,999);
            if(best>3){
                for(int y=py-10;y<=py+10;y+=2)for(int x=px-4;x<=px+4;x+=2){
                    int e=error(g,x,y,cut,best);if(e<best){bx=x;by=y;best=e;}
                }
                if(best>12){
                    cut=initial_cut;
                    for(int y=py-120;y<=py+120;y+=4)for(int x=px-24;x<=px+24;x+=4){
                        int e=error(g,x,y,cut,best);if(e<best){bx=x;by=y;best=e;}
                    }
                }
                for(int step:{2,1}){
                    int x0=bx,y0=by,span=step*2,sy=span;
                    for(int y=y0-sy;y<=y0+sy;y+=step)for(int x=x0-span;x<=x0+span;x+=step){
                        int e=error(g,x,y,cut,best);if(e<best){bx=x;by=y;best=e;}
                    }
                }
                if(bx!=px||by!=py)count=sample(g.data,mask,cut,by*640+bx);
            }
            if(!verify(detector,mask,count))return false;
            out=card;out.box.x+=bx;out.box.y+=by;
            for(auto& p:out.quad){p.x+=bx;p.y+=by;}
            return true;
        }
        void commit(const RowCard& current){
            const int x=cvRound(digit_row::cx(current.box)-digit_row::cx(card.box));
            const int y=cvRound(digit_row::cy(current.box)-digit_row::cy(card.box));
            if(!inside(x,y))return;
            vx=std::abs(x-dx)<=8?x-dx:0;vy=std::abs(y-dy)<=12?y-dy:0;
            dx=x;dy=y;
        }
    };
    std::vector<Track> tracks;
    uint32_t pair_stamp=0;
    static bool pair_geometry(const cv::Rect& x,const cv::Rect& y){
        const double gap=digit_row::cx(y)-digit_row::cx(x);
        return gap>=.45*(x.width+y.width) && std::abs(digit_row::cy(x)-digit_row::cy(y))<=.65*gap &&
               std::min(x.height,y.height)>=.48*std::max(x.height,y.height);
    }
public:
    struct PairStats {
        unsigned scaled=0,shifted=0,rejected=0,mixed=0,retried=0;
    };
    void reset(const cv::Mat& gray,const DigitRow& source,const DigitRow& previous={},uint32_t stamp=0){
        tracks.clear();pair_stamp=stamp;
        if(source.overflow||source.ambiguous||gray.type()!=CV_8UC1||!gray.isContinuous()||gray.cols!=640||gray.rows!=480)return;
        for(const auto& c:source.cards){
            tracks.emplace_back();
            if(!tracks.back().init(gray,c)){tracks.clear();return;}
            if(source.cards.size()==2 && tracks.back().inside(0,0))
                tracks.back().motion.start(gray,c.box,tracks.back().initial_cut,stamp);
            if(previous.cards.size()==source.cards.size()){
                const auto& old=previous.cards[tracks.size()-1];
                int dx=cvRound(digit_row::cx(old.box)-digit_row::cx(c.box));
                int dy=cvRound(digit_row::cy(old.box)-digit_row::cy(c.box));
                if(old.digit==c.digit && std::abs(dx)<60 && std::abs(dy)<100 && tracks.back().inside(dx,dy)){
                    tracks.back().dx=dx;tracks.back().dy=dy;
                }
            }
        }
    }
    bool match(const PrintedDigits& digits,const cv::Mat& g,DigitRow& row,uint32_t stamp=0,PairStats* stats=nullptr){
        row={};if(tracks.empty()||g.type()!=CV_8UC1||!g.isContinuous()||g.cols!=640||g.rows!=480)return false;
        if(tracks.size()==2){
            if(stamp-pair_stamp>250)return false;
            RowCard a,b;cv::Rect ra,rb;
            bool retried=false;
            // A failed second match must not move the first track. Commit
            // positions only after fresh evidence for both glyphs and the row.
            if(!tracks[0].match_one(digits,g,stamp,a,ra,retried) ||
               !tracks[1].match_one(digits,g,stamp,b,rb,retried) ||
               !pair_geometry(a.box,b.box)){
                if(stats)++stats->rejected;
                return false;
            }
            if(!ra.empty())tracks[0].motion.accept(ra,stamp);
            if(!rb.empty())tracks[1].motion.accept(rb,stamp);
            if(stats){
                if(ra.empty()!=rb.empty())++stats->mixed;
                else if(ra.empty())++stats->shifted;
                else ++stats->scaled;
                if(retried)++stats->retried;
            }
            tracks[0].commit(a);tracks[1].commit(b);
            pair_stamp=stamp;row.cards={a,b};return true;
        }
        for(auto& t:tracks){
            RowCard c;
            if(!t.read(digits,g,c)||(!row.cards.empty() && (digit_row::cx(c.box)<=digit_row::cx(row.cards.back().box)||
                digit_row::same_card(c.box,row.cards.back().box)))){row={};return false;}
            t.commit(c);row.cards.push_back(c);
        }
        return true;
    }
};
