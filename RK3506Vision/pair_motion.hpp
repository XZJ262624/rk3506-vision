#pragma once
#include "digit_row.hpp"
#include <opencv2/imgproc.hpp>

// Find a *new* ink component before scoring the old rectified stencil.
// Scale on the ground plane changes more quickly along y than along x.
struct PairMotion {
    cv::Rect original,last;
    cv::Point2f velocity{};
    uint32_t stamp=0;
    static cv::Point2f center(const cv::Rect& r){
        return {float(digit_row::cx(r)),float(digit_row::cy(r))};
    }
    static float ratio(int n,int d){return float(n)/d;}
    // Only component bounds are needed. Label horizontal dark runs directly
    // in the camera buffer, avoiding a threshold image and contour copies.
    template<class Visit>
    static void components(const cv::Mat& gray,int cut,cv::Rect region,Visit visit){
        if(gray.type()!=CV_8UC1 || region.empty() || region.width>640 ||
           (region & cv::Rect(0,0,gray.cols,gray.rows))!=region)return;
        struct Run {int left,right,id;};
        struct Label {cv::Rect bounds;int parent;};
        std::vector<Label> labels;
        labels.reserve(32);
        auto root=[&](int i){
            while(labels[i].parent!=i)i=labels[i].parent;
            return i;
        };
        // At most ceil(width/2) disjoint dark runs in one camera row.
        Run rows[2][320];
        int previous=0;
        for(int y=0;y<region.height;y++){
            const auto* p=gray.ptr<uchar>(y+region.y)+region.x;
            auto* prior=rows[(y+1)&1];
            int count=0,first=0;
            for(int x=0;x<region.width;){
                if(p[x]>=cut){++x;continue;}
                const int left=x;
                do{++x;}while(x<region.width && p[x]<cut);
                // Right is exclusive. Touching corners are 8-connected.
                while(first<previous && prior[first].right<left)++first;
                int id=-1;
                for(int j=first;j<previous && prior[j].left<=x;++j){
                    const int k=root(prior[j].id);
                    if(id<0)id=k;
                    else if(id!=k){
                        labels[id].bounds|=labels[k].bounds;
                        labels[k].parent=id;
                    }
                }
                cv::Rect part(left,y,x-left,1);
                if(id<0){
                    if(labels.size()>=1024)return;
                    id=int(labels.size());labels.push_back({part,id});
                }else labels[id].bounds|=part;
                rows[y&1][count++]={left,x,id};
            }
            previous=count;
        }
        for(int i=0;i<int(labels.size());i++){
            const auto& b=labels[i].bounds;
            if(labels[i].parent==i && b.x>0 && b.y>0 && b.br().x<region.width && b.br().y<region.height)
                visit(b+region.tl());
        }
    }
    static bool locate(const cv::Mat& gray,int cut,cv::Rect region,
                       const cv::Rect& prior,cv::Point2f predicted,cv::Rect& found){
        found={};
        region &= cv::Rect(0,0,gray.cols,gray.rows);
        if(region.empty())return false;
        float best=1e8f;
        components(gray,cut,region,[&](const cv::Rect& r){
            const float w=ratio(r.width,prior.width),h=ratio(r.height,prior.height);
            if(w<.70f || w>1.38f || h<.63f || h>1.55f || std::abs(w-h)>.38f)return;
            const auto diff=center(r)-predicted;
            const float err=diff.dot(diff)+64*((w-1)*(w-1)+(h-1)*(h-1));
            if(err<best){best=err;found=r;}
        });
        return !found.empty();
    }
    void start(const cv::Mat& gray,const cv::Rect& box,int cut,uint32_t now){
        // Exclude the printed border. An incomplete reference disables scaling.
        const int dx=std::max(1,box.width/18),dy=std::max(1,box.height/18);
        const cv::Rect face(box.x+dx,box.y+dy,box.width-2*dx,box.height-2*dy);
        if(face.width<8 || face.height<12 || (face&cv::Rect(0,0,gray.cols,gray.rows))!=face)return;
        components(gray,cut,face,[&](const cv::Rect& r){
            if(r.height<box.height*.42 || r.width<4 || r.width>.85*box.width)return;
            if(r.area()>original.area())original=r;
        });
        last=original;stamp=now;
    }
    bool predict(const cv::Mat& gray,int cut,uint32_t now,cv::Rect& ink)const{
        if(original.empty())return false;
        const unsigned dt=now-stamp;
        if(dt>250)return false;
        auto p=center(last)+velocity*float(std::min(dt,80u));
        // A detector result may be several captures old. Search farther on
        // the first match than on subsequent 10-15 ms tracker updates.
        const int mx=std::min(42u,8+dt/5),my=std::min(118u,10+dt*3/5);
        const int w=last.width*2/3+mx,h=last.height*3/4+my;
        cv::Rect region(cvRound(p.x)-w,cvRound(p.y)-h,2*w+1,2*h+1);
        if(!locate(gray,cut,region,last,p,ink))return false;
        auto diff=center(ink)-p;
        return std::abs(diff.x)<=mx && std::abs(diff.y)<=my;
    }
    void accept(const cv::Rect& ink,uint32_t now){
        if(now!=stamp){
            const auto v=(center(ink)-center(last))*(1.f/float(now-stamp));
            velocity=(velocity+v)*.5f;
        }
        last=ink;stamp=now;
    }
    bool project(const cv::Rect& ink,const RowCard& source,RowCard& out)const{
        const float sx=ratio(ink.width,original.width),sy=ratio(ink.height,original.height);
        if(sx<.60f || sx>1.65f || sy<.50f || sy>2.2f)return false;
        auto transform=[&](cv::Point2f p){
            return cv::Point2f(ink.x+(p.x-original.x)*sx,ink.y+(p.y-original.y)*sy);
        };
        out=source;
        for(auto& p:out.quad)p=transform(p);
        cv::Point tl=transform(source.box.tl()),br=transform(source.box.br());
        out.box={tl,br};
        return tl.x>=0 && tl.y>=0 && br.x<=640 && br.y<=480;
    }
};
