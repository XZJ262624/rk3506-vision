#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

struct RowCard {
    cv::Rect box;
    int digit=-1;
    std::array<cv::Point2f,4> quad{};
};

struct DigitRow {
    std::vector<RowCard> cards; // ordered by image x; a rejected glyph retains its box
    bool overflow=false;
    bool ambiguous=false;
};

struct DigitAnalysis {
    int nearest=-1; // original single-digit UART observation
    DigitRow row;
};

namespace digit_row {
inline double cx(const cv::Rect& r) { return r.x+0.5*r.width; }
inline double cy(const cv::Rect& r) { return r.y+0.5*r.height; }
inline bool same_card(const cv::Rect& a,const cv::Rect& b) {
    const double common=(a&b).area();
    return common>=0.62*std::min(a.area(),b.area()) &&
           common>=0.47*std::max(a.area(),b.area());
}

// Evaluate lines through pairs, allowing small per-card offsets due to perspective.
// Geometrically separate equal-strength rows are explicitly reported as ambiguous.
inline DigitRow select(std::vector<RowCard> cards,bool crowded) {
    DigitRow row;
    row.ambiguous=crowded;
    if (cards.empty()) return row;
    std::sort(cards.begin(),cards.end(),[](const RowCard& a,const RowCard& b) {
        return cx(a.box)<cx(b.box);
    });
    int best=-1;
    double best_error=1e30;
    std::vector<int> chosen;
    bool tied=false;
    for (int i=0;i<int(cards.size());++i) for (int j=i;j<int(cards.size());++j) {
        const auto& a=cards[i].box; const auto& b=cards[j].box;
        const double dx=cx(b)-cx(a);
        if(i!=j && (dx<0.45*(a.width+b.width) || std::min(a.height,b.height)<0.48*std::max(a.height,b.height))) continue;
        const double slope=i==j ? 0 : (cy(b)-cy(a))/dx;
        if (std::abs(slope)>0.65) continue;
        std::vector<int> group;
        double err=0;
        int known=0;
        for(int k=0;k<int(cards.size());++k) {
            const auto& c=cards[k].box;
            const double ref=(a.height+b.height)*0.5;
            const double residual=std::abs(cy(c)-cy(a)-slope*(cx(c)-cx(a)));
            if (c.height<0.5*ref || c.height>1.9*ref ||
                residual>0.32*std::min(ref,double(c.height))) continue;
            if (!group.empty() && cx(c)-cx(cards[group.back()].box)<0.37*(c.width+cards[group.back()].box.width)) continue;
            group.push_back(k);
            known+=cards[k].digit>=0;
            err+=residual/ref;
        }
        const int rank=int(group.size())*2+known;
        if(rank>best) { best=rank; best_error=err; chosen=group; tied=false; }
        else if(rank==best && group!=chosen) {
            tied=true;
            if(err<best_error){best_error=err;chosen=group;}
        }
    }
    row.ambiguous|=tied;
    row.overflow=chosen.size()>4;
    for(int k:chosen) {
        if(row.cards.size()==4) break;
        row.cards.push_back(cards[k]);
    }
    return row;
}
} // namespace digit_row
