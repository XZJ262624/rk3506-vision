// Board-side deterministic single-frame replay; never opens the camera or UART.
// --image IMAGE prints one observation. --batch MANIFEST IMAGEDIR reports all rows.
// Exit 0 also covers recognition mismatches: those are explicit in the pass column.
// Exit 1 indicates an input or detector error (results then are incomplete).
#include "printed_digits.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> fields(const std::string& s,char delimiter) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string v; std::getline(in,v,delimiter);) out.push_back(v);
    return out;
}

static cv::Rect rect(const std::string& s) {
    const auto v=fields(s,',');
    if (v.size()!=4) throw std::runtime_error("invalid box in manifest");
    return {std::stoi(v[0]),std::stoi(v[1]),std::stoi(v[2]),std::stoi(v[3])};
}

static bool evaluate(PrintedDigits& digits,const std::string& path,const std::string& name,
                     const std::string& expected,const std::string& reference) {
    const auto gray=cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) throw std::runtime_error("cannot decode "+path);
    auto start=std::chrono::steady_clock::now();
    const auto prediction=digits.analyze(gray);
    const auto& row=prediction.row;
    auto us=std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-start).count();
    std::string values;
    std::ostringstream boxes;
    std::vector<cv::Rect> found;
    for (const auto& c:row.cards) {
        if (!values.empty()) boxes << ';';
        if (c.digit < -1 || c.digit>9) throw std::runtime_error("illegal digit");
        values+=(c.digit<0 ? '?' : char('0'+c.digit));
        boxes<<c.box.x<<','<<c.box.y<<','<<c.box.width<<','<<c.box.height;
        found.push_back(c.box);
    }
    std::string state=row.overflow ? "OVERFLOW" : row.ambiguous ? "AMBIGUOUS" : values.empty() ? "-" : values;
    double minimum=-1;
    const bool geometry_applicable=reference!="-" && expected!="OVERFLOW" && expected!="AMBIGUOUS";
    if (geometry_applicable) {
        const auto truth=fields(reference,';');
        minimum=found.size()==truth.size()?1.:0.;
        if (minimum>0.) for (size_t i=0;i<truth.size();++i) {
            const auto a=rect(truth[i]),b=found[i];
            const int overlap=(a&b).area(), total=a.area()+b.area()-overlap;
            minimum=std::min(minimum,total ? double(overlap)/total : 0.);
        }
    }
    const bool good=state==expected && found.size()<=4 && (!geometry_applicable || minimum>=.50);
    std::cout<<name<<'\t'<<expected<<'\t'<<state<<'\t'<<(values.empty()?"-":values)
             <<'\t'<<(found.empty()?"-":boxes.str())<<'\t'<<std::fixed<<std::setprecision(3)
             <<minimum<<'\t'<<us<<'\t'<<(expected=="UNLABELED"?"NA":good?"1":"0")<<'\n';
    return good;
}

int main(int argc,char** argv) {
    if (!((argc==4 && std::string(argv[2])=="--image") ||
          (argc==5 && std::string(argv[2])=="--batch"))) {
        std::cerr<<"Usage: row_eval ATLAS --image JPEG | row_eval ATLAS --batch MANIFEST IMAGEDIR\n";
        return 2;
    }
    try {
        cv::setNumThreads(1);
        PrintedDigits detector(argv[1]);
        std::cout<<"file\texpected\tresult\tdigits\tboxes_xywh\tmin_iou\trecognize_us\tpass\n";
        if (argc==4) { evaluate(detector,argv[3],argv[3],"UNLABELED","-"); return 0; }
        std::ifstream input(argv[3]);
        if (!input) throw std::runtime_error("cannot open manifest");
        unsigned n=0,ok=0;
        for (std::string line;std::getline(input,line);) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (line.empty()) continue;
            const auto f=fields(line,'\t');
            if (f.size()!=3) throw std::runtime_error("manifest requires 3 fields");
            ++n;
            ok+=evaluate(detector,std::string(argv[4])+"/"+f[0],f[0],f[1],f[2]);
        }
        if (!input.eof() || !n) throw std::runtime_error("incomplete manifest");
        std::cerr<<"passing="<<ok<<" total="<<n<<" (exact result and IoU>=0.50 on labeled boxes)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
