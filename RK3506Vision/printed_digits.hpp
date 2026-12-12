#pragma once
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "digit_row.hpp"

class PrintedDigits {
    // Preserve the aspect ratio when comparing a narrow 1 and a wide 0.
    struct Glyph {
        std::array<uint32_t, 40> rows{};
        int pixels = 0;
        int holes = -1;
    };
    using Templates = std::array<std::vector<Glyph>, 10>;
    using Scores = std::array<double, 10>;
    Templates upright, tilted;

    static Glyph normalize(const cv::Mat& ink) {
        const double scale = std::min(30.0 / ink.cols, 38.0 / ink.rows);
        cv::Mat small;
        cv::resize(ink, small, {std::max(1, int(std::round(ink.cols * scale))),
                                std::max(1, int(std::round(ink.rows * scale)))}, 0, 0, cv::INTER_AREA);
        Glyph glyph{};
        int left = (32 - small.cols) / 2, top = (40 - small.rows) / 2;
        for (int y = 0; y < small.rows; ++y)
            for (int x = 0; x < small.cols; ++x)
                if (small.at<uchar>(y,x) >= 128) {
                    glyph.rows[top+y] |= uint32_t(1) << (left+x);
                    ++glyph.pixels;
                }
        return glyph;
    }

    // Count actual enclosed background pixels. Four-connected background
    // complements the eight-connected foreground used to extract the digit.
    static int enclosed_holes(const Glyph& glyph) {
        cv::Mat paper(40,32,CV_8UC1);
        int left=32,right=-1,top=40,bottom=-1;
        for (int y=0;y<40;++y) for (int x=0;x<32;++x) {
            const bool ink=(glyph.rows[y] & (uint32_t(1)<<x))!=0;
            paper.at<uchar>(y,x)=ink ? 0 : 255;
            if (ink) {
                left=std::min(left,x); right=std::max(right,x);
                top=std::min(top,y); bottom=std::max(bottom,y);
            }
        }
        if (right<left) return 0;
        const double minimum=std::max(6.0,0.018*(right-left+1)*(bottom-top+1));
        cv::Mat labels,stats,centers;
        const int n=cv::connectedComponentsWithStats(paper,labels,stats,centers,4);
        int holes=0;
        for (int i=1;i<n;++i) {
            const int* s=stats.ptr<int>(i);
            if (s[0]>0 && s[1]>0 && s[0]+s[2]<32 && s[1]+s[3]<40 && s[4]>=minimum) ++holes;
        }
        return holes;
    }

    static void match(const Glyph& sample, const Templates& templates, Scores& scores, int holes=-1) {
        for (int digit = 0; digit < 10; ++digit) {
            double& score = scores[digit];
            for (const Glyph& ref : templates[digit]) {
                if (holes>=0 && ref.holes!=holes) continue;
                // Even perfect containment cannot beat this class's best overlap.
                if (std::min(ref.pixels,sample.pixels) <= score * std::max(ref.pixels,sample.pixels)) continue;
                int overlap = 0;
                for (size_t i = 0; i < ref.rows.size(); ++i)
                    overlap += __builtin_popcount(ref.rows[i] & sample.rows[i]);
                const int total = ref.pixels + sample.pixels - overlap;
                if (total) score = std::max(score, double(overlap) / total);
            }
        }
    }

    static int decision(const Scores& scores, double minimum, double margin) {
        double best = 0, runner = 0;
        int winner = -1;
        for (int digit = 0; digit < 10; ++digit) {
            const double score = scores[digit];
            if (score > best) { runner = best; best = score; winner = digit; }
            else runner = std::max(runner, score);
        }
        return best >= minimum && best-runner >= margin ? winner : -1;
    }

    int classify(const cv::Mat& ink) const {
        const Glyph sample = normalize(ink);
        Scores scores{};
        match(sample, upright, scores);
        const int original = decision(scores, 0.72, 0.065);
        if (original >= 0 || tilted[0].empty()) return original;
        // Preserve the upright scores so a competing class at either angle counts.
        match(sample, tilted, scores);
        return decision(scores, 0.82, 0.10);
    }

    int classify_card(const cv::Mat& ink) const {
        const Glyph sample=normalize(ink);
        Scores scores{};
        match(sample,upright,scores);
        const int first=decision(scores,0.75,0.06);
        if (first<0) return -1;
        const double minimum=(first==0 || first==1) ? 0.85 : 0.78;
        if (decision(scores,minimum,0.10)==first) return first;

        // Only reconsider the existing first choice on a complete card. One
        // normalized pixel of centering jitter can change the 3 vs 8 margin.
        // Compare the actual template variants having the same large holes.
        const int holes=enclosed_holes(sample);
        Scores aligned{};
        match(sample,upright,aligned,holes);
        for (cv::Point p : {cv::Point{-1,0},{1,0},{0,-1},{0,1}}) {
            Glyph shifted=sample;  // normalize() leaves a one-pixel border.
            for (int y=0;y<40;++y) {
                const int sy=y-p.y;
                const uint32_t row=(sy>=0 && sy<40) ? sample.rows[sy] : 0;
                shifted.rows[y]=p.x<0 ? row>>1 : p.x>0 ? row<<1 : row;
            }
            match(shifted,upright,aligned,holes);
        }
        return decision(aligned,minimum,0.10)==first ? first : -1;
    }

    // Small slanted cards lose a few stroke pixels when reprojected. For this
    // row-only path, require a dominant centered component at two thresholds,
    // an atlas match at both, and agreement on the number of enclosed holes.
    int oblique_digit(const cv::Mat& card,bool& plausible) const {
        const cv::Rect roi(7,7,card.cols-14,card.rows-14);
        const cv::Mat face=card(roi);
        cv::Mat bw;
        const int cut=cvRound(cv::threshold(face,bw,0,255,cv::THRESH_BINARY_INV|cv::THRESH_OTSU));
        int previous=-1;
        for(int pass=0;pass<2;pass++) {
            if(pass)cv::threshold(face,bw,std::min(250,cut+10),255,cv::THRESH_BINARY_INV);
            int ink=cv::countNonZero(bw);
            if(ink<24 || ink>0.68*face.total() || cv::mean(face,~bw)[0]-cv::mean(face,bw)[0]<35) return -1;
            cv::Mat labels,stats,centers;const int n=cv::connectedComponentsWithStats(bw,labels,stats,centers);
            int best=0;
            for(int k=1;k<n;++k) if(!best || stats.at<int>(k,4)>stats.at<int>(best,4)) best=k;
            if(!best)return -1;
            const int *s=stats.ptr<int>(best); const cv::Rect r(s[0],s[1],s[2],s[3]);
            if(s[4]<0.86*ink || r.height<card.rows*0.48 || r.width<3 || r.width>card.cols*0.86 ||
               r.x<=0 || r.y<=0 || r.br().x>=face.cols || r.br().y>=face.rows ||
               std::abs(r.x+r.width*.5-face.cols*.5)>.22*face.cols || std::abs(r.y+r.height*.5-face.rows*.5)>.21*face.rows) return -1;
            const double density=double(s[4])/r.area();if(density<0.12||density>0.87)return -1;
            plausible=true;
            const cv::Mat mask=labels(r)==best;
            const Glyph sample=normalize(mask);const int holes=enclosed_holes(sample);
            Scores scores{}, compatible{};
            for(double aspect:{1.,0.90,1.11}) {
                Glyph g=sample;
                if(aspect!=1.){cv::Mat scaled;cv::resize(mask,scaled,{std::max(1,cvRound(mask.cols*aspect)),mask.rows},0,0,cv::INTER_LINEAR);g=normalize(scaled);}
                // Both rankings use the same overlap, so do each 40-row
                // popcount once. The pixel-count bound is valid for both.
                for(int digit=0;digit<10;++digit)for(const auto& ref:upright[digit]){
                    const bool topo=ref.holes==holes;
                    const double bound=topo?std::min(scores[digit],compatible[digit]):scores[digit];
                    if(std::min(ref.pixels,g.pixels)<=bound*std::max(ref.pixels,g.pixels))continue;
                    int overlap=0;for(size_t i=0;i<g.rows.size();++i)overlap+=__builtin_popcount(ref.rows[i]&g.rows[i]);
                    const int total=ref.pixels+g.pixels-overlap;if(!total)continue;
                    const double v=double(overlap)/total;scores[digit]=std::max(scores[digit],v);
                    if(topo)compatible[digit]=std::max(compatible[digit],v);
                }
            }
            int d=decision(scores,0.64,0.085);
            if(d<0){
                // A closed loop separates otherwise similar silhouettes, e.g.
                // 5 vs 6. Both ordinary and hole-compatible rankings must pick
                // the same class, including at the second gray threshold.
                d=decision(scores,0.70,0.035);
                if(d<0 || decision(compatible,0.70,0.12)!=d)return -1;
            }
            if(compatible[d]<0.64 || scores[d]-compatible[d]>0.045 || ((d==0 || d==1) && scores[d]<0.79))return -1;
            if(pass&&d!=previous)return -1;previous=d;
        }
        return previous;
    }

    // Examine every source pixel inside an inset quadrilateral. Sparse point
    // sampling can miss a thin "1". The inset keeps the dark printed frame out
    // of the contrast measurement. Stop as soon as two intensities differ by 25.
    static bool has_interior_contrast(const cv::Mat& gray, const cv::Point2f (&src)[4]) {
        cv::Point2f q[4];
        const float u[4]={0.1f,0.9f,0.9f,0.1f}, v[4]={0.1f,0.1f,0.9f,0.9f};
        float top=float(gray.rows), bottom=0;
        for (int i=0; i<4; ++i) {
            const auto a=src[0]*(1-u[i])+src[1]*u[i];
            const auto b=src[3]*(1-u[i])+src[2]*u[i];
            q[i]=a*(1-v[i])+b*v[i];
            top=std::min(top,q[i].y); bottom=std::max(bottom,q[i].y);
        }
        int low=255, high=0;
        const int end=std::min(gray.rows,int(std::ceil(bottom)));
        for (int y=std::max(0,int(std::ceil(top))); y<end; ++y) {
            float left=float(gray.cols), right=-1;
            for (int i=0;i<4;++i) {
                const auto &a=q[i], &b=q[(i+1)%4];
                if ((a.y<=y && y<b.y) || (b.y<=y && y<a.y)) {
                    const float x=a.x+(y-a.y)*(b.x-a.x)/(b.y-a.y);
                    left=std::min(left,x); right=std::max(right,x);
                }
            }
            const auto row=gray.ptr<uchar>(y);
            const int last=std::min(gray.cols-1,int(std::floor(right)));
            for (int x=std::max(0,int(std::ceil(left))); x<=last; ++x) {
                const int p=row[x]; low=std::min(low,p); high=std::max(high,p);
            }
            if (high-low>=25) return true;
        }
        return low>high; // leave degenerate regions to the original checks
    }

    // The competition specifies portrait cards with a 6 cm by 8 cm border.
    // Project each enclosed light quadrilateral to that plane before matching.
    static bool bordered_face(const cv::Mat& gray,const cv::Point2f (&p)[4]) {
        // At each side compare white paper just inside the boundary with the
        // darkest sample across its rim. Also works on a white playing field.
        const cv::Point2f center=(p[0]+p[1]+p[2]+p[3])*0.25f;
        int sides=0;
        for(int i=0;i<4;++i) {
            int votes=0;
            for(float t:{0.18f,0.34f,0.5f,0.66f,0.82f}) {
                const auto edge=p[i]*(1-t)+p[(i+1)%4]*t;
                const auto dc=center-edge;
                const double len=cv::norm(dc);
                if(len<3) continue;
                const auto normal=dc*(1.0f/float(len));
                auto pixel=[&](float offset) {
                    const auto at=edge+normal*offset;
                    return int(gray.at<uchar>(std::clamp(cvRound(at.y),0,gray.rows-1),
                                              std::clamp(cvRound(at.x),0,gray.cols-1)));
                };
                const int radius=std::clamp(cvRound(len*0.07),3,7);
                const int face=pixel(std::max(float(radius+2),float(len)*0.15f));
                int rim=255;
                for(int j=-radius;j<=radius && face-rim<26;++j) rim=std::min(rim,pixel(float(j)));
                if(face>=65 && face-rim>=26) ++votes;
            }
            sides+=votes>=3;
        }
        return sides>=3;
    }

    void cards(const cv::Mat& gray, double otsu, double& nearest_distance, int& digit, DigitRow* row,
               const std::vector<cv::Rect>& detail) const {
        cv::Mat reduced, white;
        cv::resize(gray,reduced,{(gray.cols+1)/2,(gray.rows+1)/2},0,0,cv::INTER_AREA);
        cv::threshold(reduced,white,otsu+(255-otsu)/3,255,cv::THRESH_BINARY);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(white,contours,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE);
        const size_t bright_count=contours.size();
        std::vector<RowCard> found;
        bool crowded=false;
        if(row) {
            cv::Mat edges;
            cv::Canny(reduced,edges,45,110);
            // Specular highlights on the glossy lab track can interrupt a
            // thin black outline for a few pixels. Bridge those small gaps
            // before tracing the frame, leaving the digit mask untouched.
            cv::morphologyEx(edges,edges,cv::MORPH_CLOSE,cv::Mat());
            std::vector<std::vector<cv::Point>> borders;
            cv::findContours(edges,borders,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE);
            for(auto& border:borders) contours.emplace_back(std::move(border));
        }
        const size_t full_start=contours.size();
        // A distant outline is only one or two pixels wide. Closing a reduced
        // image can connect it to the digit. Revisit just the source regions
        // around potential foreshortened glyphs at native resolution.
        for(const auto& roi:detail){
            // Strong gradients isolate the ink from the textured, glossy mat.
            // The second pass retains faint outlines washed out by glare.
            for(bool faint:{false,true}){
                cv::Mat edges;cv::Canny(gray(roi),edges,faint?35:65,faint?100:180);
                cv::morphologyEx(edges,edges,cv::MORPH_CLOSE,cv::Mat());
                std::vector<std::vector<cv::Point>> fine;cv::findContours(edges,fine,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE,roi.tl());
                for(auto& c:fine)contours.emplace_back(std::move(c));
            }
        }
        const float sx=float(gray.cols)/reduced.cols, sy=float(gray.rows)/reduced.rows;
        constexpr int W=96,H=128;
        const cv::Point2f dst[]={{0,0},{W-1,0},{W-1,H-1},{0,H-1}};
        for (size_t ci=0;ci<contours.size();++ci) {
            const auto& contour=contours[ci];
            const bool edge_only=ci>=bright_count;
            const bool full=ci>=full_start;
            const double area=cv::contourArea(contour);
            const float fx=full?1.f:sx,fy=full?1.f:sy;
            if (area*fx*fy<500 || area*fx*fy>gray.total()*0.80) continue;
            const cv::Rect bounds=cv::boundingRect(contour);
            if (bounds.x<=0 || bounds.y<=0 || bounds.br().x>=(full?gray.cols:reduced.cols) || bounds.br().y>=(full?gray.rows:reduced.rows)) continue;
            std::vector<cv::Point> quad;
            cv::approxPolyDP(contour,quad,0.023*cv::arcLength(contour,true),true);
            if (quad.size()!=4 || !cv::isContourConvex(quad) || cv::contourArea(quad)<0.88*area) continue;
            std::sort(quad.begin(),quad.end(),[](cv::Point a,cv::Point b) {
                return a.y==b.y ? a.x<b.x : a.y<b.y;
            });
            if (quad[0].x>quad[1].x) std::swap(quad[0],quad[1]);
            if (quad[2].x<quad[3].x) std::swap(quad[2],quad[3]);
            if (!cv::isContourConvex(quad)) continue;
            cv::Point2f src[4];
            for (int i=0;i<4;++i) src[i]={fx*quad[i].x,fy*quad[i].y};
            const double w=(cv::norm(src[1]-src[0])+cv::norm(src[2]-src[3]))/2;
            const double h=(cv::norm(src[3]-src[0])+cv::norm(src[2]-src[1]))/2;
            if (h<24 || w<14 || w<0.30*h || w>(full?2.55:1.6)*h || (full && (w<.95*h || bounds.width<1.1*bounds.height))) continue;
            const auto box=(cv::boundingRect(std::vector<cv::Point2f>(src,src+4)) &
                            cv::Rect(0,0,gray.cols,gray.rows));
            int slot=-1;
            if(row && bordered_face(gray,src)) {
                for(size_t k=0;k<found.size();++k)
                    if(digit_row::same_card(box,found[k].box)) { slot=int(k); break; }
                if(full){
                    if(slot>=0 && found[slot].digit>=0)continue;
                    cv::Mat plane;cv::warpPerspective(gray,plane,cv::getPerspectiveTransform(src,dst),{W,H});
                    bool plausible=false;const int d=oblique_digit(plane,plausible);
                    RowCard face{box,d,{src[0],src[1],src[2],src[3]}};
                    if(slot>=0 && d>=0)found[slot]=face;
                    else if(slot<0 && plausible){if(found.size()<24)found.push_back(face);else crowded=true;}
                    continue;
                } else if(slot<0) {
                    if(found.size()<24) { slot=int(found.size()); found.push_back({box,-1}); }
                    else crowded=true;
                } else if(edge_only && found[slot].digit>=0) continue;
            }
            if(edge_only && slot<0) continue;
            if (!has_interior_contrast(gray,src)) continue;

            cv::Mat card,bw,labels,stats,centers;
            // Keep the inverse map to project detections back to camera coordinates.
            const cv::Mat inverse=cv::getPerspectiveTransform(dst,src);
            cv::warpPerspective(gray,card,inverse,{W,H},cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
            cv::threshold(card,bw,0,255,cv::THRESH_BINARY_INV|cv::THRESH_OTSU);
            const cv::Rect interior(3,3,W-6,H-6);
            const int dark=cv::countNonZero(bw(interior));
            if (!dark || cv::mean(card,~bw)[0]-cv::mean(card,bw)[0]<40) continue;
            const int count=cv::connectedComponentsWithStats(bw,labels,stats,centers);
            for (int i=1;i<count;++i) {
                const int* s=stats.ptr<int>(i);
                const cv::Rect r(s[0],s[1],s[2],s[3]);
                if ((r & interior)!=r || r.height<H*0.42 || r.height>H*0.94 ||
                    r.width<3 || r.width>W*0.86 || s[4]<0.78*dark) continue;
                const double fill=double(s[4])/r.area();
                const float x=r.x+0.5f*r.width,y=r.y+0.5f*r.height;
                if (fill<0.10 || fill>0.88 || x<W*0.25 || x>W*0.75 || y<H*0.25 || y>H*0.75) continue;
                std::vector<cv::Point2f> corners={{float(r.x),float(r.y)},{float(r.br().x),float(r.y)},
                    {float(r.br().x),float(r.br().y)},{float(r.x),float(r.br().y)}};
                cv::perspectiveTransform(corners,corners,inverse);
                const auto bx=std::minmax_element(corners.begin(),corners.end(),
                    [](cv::Point2f a,cv::Point2f b) {return a.x<b.x;});
                const auto by=std::minmax_element(corners.begin(),corners.end(),
                    [](cv::Point2f a,cv::Point2f b) {return a.y<b.y;});
                if (by.second->y-by.first->y<18) continue;
                const double dx=(bx.first->x+bx.second->x-gray.cols)*0.5;
                const double dy=(by.first->y+by.second->y-gray.rows)*0.5;
                const double distance=dx*dx+dy*dy;
                if (distance>=nearest_distance && slot<0) continue;
                const int winner=classify_card(labels(r)==i);
                if(!edge_only && winner>=0 && distance<nearest_distance) {
                    digit=winner;
                    nearest_distance=distance;
                }
                if(slot>=0 && winner>=0 && found[slot].digit<0)
                    found[slot]={box,winner,{src[0],src[1],src[2],src[3]}};
            }
        }
        if(row){
            clipped_cards(gray,otsu,found);
            *row=digit_row::select(std::move(found),crowded);
        }
    }

    // A single corner outside the image leaves a five-sided white face.
    // Intersect the two surviving border segments to rectify its visible ink.
    void clipped_cards(const cv::Mat& gray,double otsu,std::vector<RowCard>& found) const {
        for(bool right:{false,true}){
            const int width=gray.cols/3;
            const cv::Rect strip(right?gray.cols-width:0,0,width,gray.rows);
            const int edge=right?gray.cols-1:0;
            cv::Mat white;
            cv::threshold(gray(strip),white,(otsu+255)*.5,255,cv::THRESH_BINARY);
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(white,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE,strip.tl());
            for(const auto& c:contours){
                const auto box=cv::boundingRect(c);
                if((right?box.br().x!=gray.cols:box.x!=0) || box.width>=width || box.height<28 ||
                   box.y<=0 || box.br().y>=gray.rows || box.width<.45*box.height || box.width>2*box.height)continue;
                std::vector<cv::Point> v;
                cv::approxPolyDP(c,v,.015*cv::arcLength(c,true),true);
                if(v.size()!=5 || !cv::isContourConvex(v))continue;
                for(int i=0;i<5;++i){
                    if(std::abs(v[i].x-edge)>1 || std::abs(v[(i+1)%5].x-edge)>1)continue;
                    const cv::Point2f a=v[(i+4)%5],b=v[i],e=v[(i+2)%5],f=v[(i+1)%5];
                    const auto ab=b-a,ef=f-e;
                    double cross=ab.cross(ef);
                    if(cv::norm(ab)<12 || cv::norm(ef)<12 || std::abs(cross)<.35*cv::norm(ab)*cv::norm(ef))break;
                    auto corner=a+ab*float((e-a).cross(ef)/cross);
                    float outside=right?corner.x-edge:edge-corner.x;
                    if(outside<0 || outside>.55*box.width)break;
                    cv::Point2f p[4]={a,corner,e,cv::Point2f(v[(i+3)%5])};
                    std::sort(p,p+4,[](auto x,auto y){return x.y<y.y;});
                    if(p[0].x>p[1].x)std::swap(p[0],p[1]);
                    if(p[2].x<p[3].x)std::swap(p[2],p[3]);
                    if(!bordered_face(gray,p))break;
                    const cv::Point2f dst[]={{0,0},{95,0},{95,127},{0,127}};
                    auto map=cv::getPerspectiveTransform(p,dst);
                    cv::Mat plane;cv::warpPerspective(gray,plane,map,{96,128},cv::INTER_LINEAR,cv::BORDER_CONSTANT,255);
                    bool plausible=false;int digit=oblique_digit(plane,plausible);
                    if(digit<0)break;
                    // Reject a stroke cut by the sensor edge, including a
                    // partial loop that could resemble another template.
                    bool cut=false;
                    std::vector<cv::Point2f> line={{float(edge),float(box.y)},{float(edge),float(box.br().y-1)}};
                    cv::perspectiveTransform(line,line,map);
                    cv::LineIterator pixels(plane,line[0],line[1]);
                    for(int k=0;k<pixels.count;++k,++pixels){
                        auto q=pixels.pos();
                        if(cv::Rect(7,7,82,114).contains(q) && **pixels<otsu){cut=true;break;}
                    }
                    if(cut)break;
                    auto old=std::find_if(found.begin(),found.end(),[&](const RowCard& card){return digit_row::same_card(card.box,box);});
                    RowCard card{box,digit,{p[0],p[1],p[2],p[3]}};
                    if(old==found.end())found.push_back(card);else if(old->digit<0)*old=card;
                    break;
                }
            }
        }
    }

public:
    explicit PrintedDigits(const std::string& atlas_path, bool enable_corrections = true) {
        cv::Mat atlas = cv::imread(atlas_path,cv::IMREAD_GRAYSCALE);
        if (atlas.size() != cv::Size(800,800)) throw std::runtime_error("invalid digit template atlas");
        for (int row=0; row<10; ++row) for (int n=0; n<10; ++n) {
            const cv::Mat cell=atlas(cv::Rect(n*80,row*80,80,80));
            cv::Mat ink;
            cv::threshold(cell,ink,128,255,cv::THRESH_BINARY_INV);
            cv::Rect box=cv::boundingRect(ink);
            if (box.empty()) throw std::runtime_error("empty digit template");
            upright[n].push_back(normalize(ink(box)));
            if (!enable_corrections) continue;
            upright[n].back().holes=enclosed_holes(upright[n].back());
            // Rotate grayscale before thresholding to retain antialiasing. The
            // larger white canvas contains the complete rotated 80x80 cell.
            for (int angle : {-12, 12}) {
                cv::Mat transform = cv::getRotationMatrix2D({39.5f,39.5f}, angle, 1);
                transform.at<double>(0,2) += 16;
                transform.at<double>(1,2) += 16;
                cv::Mat rotated;
                cv::warpAffine(cell, rotated, transform, {112,112}, cv::INTER_LINEAR,
                               cv::BORDER_CONSTANT, cv::Scalar(255));
                cv::threshold(rotated,ink,128,255,cv::THRESH_BINARY_INV);
                box=cv::boundingRect(ink);
                if (!box.empty()) tilted[n].push_back(normalize(ink(box)));
            }
        }
    }

private:
    int analyze_impl(const cv::Mat& gray, DigitRow* row) const {
        cv::Mat ink,labels,stats,centers;
        const double otsu=cv::threshold(gray,ink,0,255,cv::THRESH_BINARY_INV|cv::THRESH_OTSU);
        int components=cv::connectedComponentsWithStats(ink,labels,stats,centers);
        int digit=-1;
        double nearest_distance=std::numeric_limits<double>::infinity();
        for (int i=1; i<components; ++i) {
            const int* s=stats.ptr<int>(i);
            cv::Rect r(s[0],s[1],s[2],s[3]);
            if (r.height<18 || r.width<3 || r.width>r.height*1.2 ||
                r.x==0 || r.y==0 || r.br().x==gray.cols || r.br().y==gray.rows) continue;
            const double fill=double(s[4])/r.area();
            if (fill<0.10 || fill>0.88) continue;
            const double x=r.x+r.width*0.5-gray.cols*0.5, y=r.y+r.height*0.5-gray.rows*0.5;
            double distance=x*x+y*y;
            if (distance>=nearest_distance) continue;
            int candidate=classify(labels(r)==i);
            if (candidate>=0) { digit=candidate; nearest_distance=distance; }
        }
        if (!tilted[0].empty()) {
            std::vector<cv::Rect> detail;
            if(row){
                const cv::Rect image(0,0,gray.cols,gray.rows);std::vector<cv::Rect> proposed,narrow;
                for(int i=1;i<components;i++){
                    const int *s=stats.ptr<int>(i);const cv::Rect r(s[0],s[1],s[2],s[3]);
                    if(r.height<13 || r.height>gray.rows*.23 || r.width<.18*r.height || r.width>2.9*r.height ||
                       r.width>.34*gray.cols || s[4]<.12*r.area() || s[4]>.86*r.area())continue;
                    const bool slim=r.width<.88*r.height;
                    // A steeply projected printed 1 can still be narrow. Its
                    // height predicts the surrounding card better than its width.
                    const int px=std::max(15,cvRound(slim?1.65*r.height:.88*r.width)),py=std::max(13,cvRound(.85*r.height));
                    (slim?narrow:proposed).push_back(cv::Rect(r.x-px,r.y-py,r.width+2*px,r.height+2*py)&image);
                }
                auto larger=[](const cv::Rect&a,const cv::Rect&b){return a.area()>b.area();};
                std::sort(proposed.begin(),proposed.end(),larger);std::sort(narrow.begin(),narrow.end(),larger);
                const size_t broad_count=proposed.size();proposed.insert(proposed.end(),narrow.begin(),narrow.end());
                int budget=gray.total()*0.65;
                for(size_t i=0;i<proposed.size();i++){auto region=proposed[i];
                    bool merged=false;
                    for(auto& prev:detail){
                        if(i>=broad_count){if((prev&region).area()>.84*region.area()){merged=true;break;}continue;}
                        auto both=prev|region;int extra=both.area()-prev.area();
                        if((prev&region).area()>0 && both.area()<1.30*(prev.area()+region.area()) && extra<=budget){prev=both;budget-=extra;merged=true;break;}}
                    if(!merged && detail.size()<10 && region.area()<=budget){detail.push_back(region);budget-=region.area();}
                }
            }
            cards(gray,otsu,nearest_distance,digit,row,detail);
            if(row && !row->ambiguous && !row->overflow && !row->cards.empty() && row->cards.size()<4)
                recover_open_borders(gray,stats,*row);
        }
        return digit;
    }
    // Trace a broken outline around a complete ink component at the scale
    // of an independently detected neighbour. Sample only visible edge pixels.
    void recover_open_borders(const cv::Mat& gray,const cv::Mat& stats,DigitRow& row) const {
        auto recovered=row.cards;
        const cv::Rect image(0,0,gray.cols,gray.rows);
        for(int i=1;i<stats.rows;++i){
            const int* s=stats.ptr<int>(i);
            const cv::Rect ink(s[0],s[1],s[2],s[3]);
            if(ink.height<28 || ink.width<6 || ink.width>1.4*ink.height ||
               ink.x<=0 || ink.br().x>=gray.cols || s[4]<.12*ink.area() || s[4]>.84*ink.area())continue;
            const cv::Point center(ink.x+ink.width/2,ink.y+ink.height/2);
            if(std::any_of(recovered.begin(),recovered.end(),[&](const RowCard& c){return c.digit>=0 && c.box.contains(center);}))continue;
            const auto ref=std::find_if(row.cards.begin(),row.cards.end(),[&](const RowCard& c){
                return c.digit>=0 && std::abs(center.y-digit_row::cy(c.box))<.32*c.box.height &&
                       ink.height>.5*c.box.height && ink.height<.9*c.box.height;
            });
            if(ref==row.cards.end())continue;
            auto rim=[&](int x,int y,int dx,int dy){
                if(x<4 || y<4 || x>=gray.cols-4 || y>=gray.rows-4)return 0;
                return std::max(0,std::min(int(gray.at<uchar>(y+dy,x+dx)),int(gray.at<uchar>(y-dy,x-dx)))-gray.at<uchar>(y,x));
            };
            auto horizontal=[&](int edge,int sign){
                int best=0,result=-1;
                for(int gap=2;gap<=ink.height*.43;++gap){
                    int y=edge+sign*gap,score=0;
                    for(int k=1;k<=9;++k)score+=rim(ink.x+ink.width*k/10,y,0,3);
                    if(score>best && score>9*26){best=score;result=y;}
                }
                return result;
            };
            const int top=horizontal(ink.y,-1),bottom=horizontal(ink.br().y,1);
            if(top<0 || bottom<0)continue;
            cv::Point2f p[4];
            bool valid=true;
            for(int side=0;side<2;++side){
                int best=0;const int sign=side?1:-1;
                for(int gap=0;gap<=ink.height*.8;++gap){
                    const int mid=(side?ink.br().x:ink.x)+sign*gap;
                    if(std::abs(mid-center.x)>.60*ref->box.width)continue;
                    for(int skew=-6;skew<=6;++skew){
                        const float slope=skew*.08f;
                        int score=0,votes=0;
                        for(int k=1;k<=9;++k){
                            int y=top+(bottom-top)*k/10;
                            int strength=rim(cvRound(mid+slope*(y-(top+bottom)*.5)),y,3,0);
                            score+=std::min(150,strength);votes+=strength>=22;
                        }
                        if(votes>=4 && score>best){
                            best=score;
                            p[side]={float(mid-slope*(bottom-top)*.5),float(top)};
                            p[3-side]={float(mid+slope*(bottom-top)*.5),float(bottom)};
                        }
                    }
                }
                valid &= best>0;
            }
            if(!valid || !bordered_face(gray,p))continue;
            auto box=cv::boundingRect(std::vector<cv::Point2f>(p,p+4))&image;
            if((box&ink)!=ink || box.width<.65*ref->box.width || box.width>1.65*ref->box.width)continue;
            const cv::Point2f dst[]={{0,0},{95,0},{95,127},{0,127}};
            cv::Mat plane;cv::warpPerspective(gray,plane,cv::getPerspectiveTransform(p,dst),{96,128},cv::INTER_LINEAR,cv::BORDER_REPLICATE);
            bool plausible=false;int d=oblique_digit(plane,plausible);
            if(d<0)continue;
            RowCard card{box,d,{p[0],p[1],p[2],p[3]}};
            // Only the inset sampled by the fast tracker must be visible.
            auto old=std::find_if(recovered.begin(),recovered.end(),[&](const RowCard& c){return digit_row::same_card(box,c.box);});
            if(old==recovered.end())recovered.push_back(card);else if(old->digit<0)*old=card;
        }
        row=digit_row::select(std::move(recovered),false);
    }
public:
    // Compare current rectified strokes with all ten atlas classes.
    int quick_glyph(const uchar* mask,int stride,int w,int h) const {
        Glyph g;
        const int scale=std::max(w*38,h*30);
        int nw=(w*1140+scale/2)/scale,nh=(h*1140+scale/2)/scale;
        if(nw<2 || nh<10)return -1;
        int xs[32];for(int i=0;i<nw;i++)xs[i]=(2*i+1)*w/(2*nw);
        for(int y=0;y<nh;y++){
            auto p=mask+((2*y+1)*h/(2*nh))*stride;uint32_t bits=0;
            for(int i=0;i<nw;i++)bits|=uint32_t(p[xs[i]])<<i;
            g.rows[y+(40-nh)/2]=bits<<((32-nw)/2);g.pixels+=__builtin_popcount(bits);
        }
        Scores s{};match(g,upright,s);
        return decision(s,.57,.035);
    }
    int nearest(const cv::Mat& gray) const { return analyze_impl(gray,nullptr); }
    DigitAnalysis analyze(const cv::Mat& gray) const {
        DigitAnalysis result;
        result.nearest=analyze_impl(gray,&result.row);
        return result;
    }
};
