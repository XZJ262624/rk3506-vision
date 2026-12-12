#pragma once
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>

struct RedDivider {
    double slope=0, intercept=0;
    int top=1,bottom=0;
    bool covers(double y) const { return y>=top && y<=bottom; }
    double x_at(double y) const { return slope*y+intercept; }
    void json(char* buffer,size_t size) const {
        if(top>bottom)std::snprintf(buffer,size,"null");
        else std::snprintf(buffer,size,"[%.5f,%.2f,%d,%d]",slope,intercept,top,bottom);
    }
};

inline RedDivider detect_red_divider(const std::vector<uchar>& jpeg) {
    // At 1/8 scale the longitudinal stripe is a narrow run. The transverse
    // stripe is wide or short-lived; a junction may interrupt a few rows.
    cv::Mat bgr=cv::imdecode(jpeg,cv::IMREAD_REDUCED_COLOR_8);
    if(bgr.size()!=cv::Size(80,60))return {};
    cv::Mat mask=cv::Mat::zeros(bgr.size(),CV_8U);
    for(int y=0;y<bgr.rows;++y){
        const auto* p=bgr.ptr<cv::Vec3b>(y);
        int start=0;
        for(int x=0;x<=bgr.cols;++x){
            if(x<bgr.cols && p[x][2]>p[x][1]+26 && p[x][2]>p[x][0]+22)continue;
            if(x-start>=1 && x-start<=11)
                std::fill(mask.ptr<uchar>(y)+start,mask.ptr<uchar>(y)+x,255);
            start=x+1;
        }
    }
    cv::Mat labels,stats,centers;
    int count=cv::connectedComponentsWithStats(mask,labels,stats,centers);
    RedDivider result;
    for(int i=1;i<count;++i){
        int top=stats.at<int>(i,cv::CC_STAT_TOP),height=stats.at<int>(i,cv::CC_STAT_HEIGHT);
        if(height<16)continue;
        std::vector<cv::Point2f> points;
        for(int y=top;y<top+height;++y){
            int sum=0,n=0;
            for(int x=0;x<mask.cols;++x)if(labels.at<int>(y,x)==i){sum+=x;++n;}
            if(n)points.emplace_back(float(sum)/n,float(y));
        }
        cv::Vec4f fit;cv::fitLine(points,fit,cv::DIST_L1,0,.01,.01);
        if(std::abs(fit[1])<.75)continue;
        double slope=fit[0]/fit[1],offset=fit[2]-slope*fit[3];
        int inliers=0;
        for(auto p:points)inliers+=std::abs(p.x-(offset+slope*p.y))<=1.25;
        if(inliers<.85*height)continue;
        RedDivider line{slope,8*offset+3.5*(1-slope),8*top-64,8*(top+height)+64};
        if(result.top<=result.bottom){
            if(std::abs(result.x_at(line.top)-line.x_at(line.top))>10 ||
               std::abs(result.x_at(line.bottom)-line.x_at(line.bottom))>10)return {};
            line.top=std::min(line.top,result.top);line.bottom=std::max(line.bottom,result.bottom);
        }
        result=line;
    }
    return result;
}
