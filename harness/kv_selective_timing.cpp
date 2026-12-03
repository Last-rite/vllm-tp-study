// CPU timing of two-stage dispatch when donor summaries were cached on admission.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Tokens = std::vector<int>;
struct View { Tokens tokens; int start; };
struct Model { std::vector<double> coef; double intercept; double threshold; };
struct Bag {
    std::unordered_map<int,int> freq;
    double norm=0;
    void fill(const Tokens& t, int start, int end) {
        for (int i=start;i<end;++i) ++freq[t[i]];
        for (const auto& p:freq) norm+=double(p.second)*p.second;
        norm=std::sqrt(norm);
    }
};
double cosine(const Bag& a,const Bag& b) {
    if (!a.norm || !b.norm) return a.norm==b.norm;
    const Bag& first=a.freq.size()<b.freq.size()?a:b;
    const Bag& second=&first==&a?b:a;
    double common=0;
    for (const auto& p:first.freq) {
        auto it=second.freq.find(p.first);
        if (it!=second.freq.end()) common+=double(p.second)*it->second;
    }
    return common/(a.norm*b.norm);
}
struct Summary {
    const View* view=nullptr;
    std::unordered_set<int> short_set;
    std::array<Bag,6> bags;
    std::array<bool,6> ready{};
    void begin(const View& v) {
        view=&v;
        short_set.insert(v.tokens.begin()+std::max(0,v.start-128),v.tokens.begin()+v.start);
    }
    const Bag& get(int idx) {
        if (!ready[idx]) {
            int n=view->start;
            int a=idx==0?0:(idx==1?std::max(0,n-512):n*(idx-2)/4);
            int b=idx<2?n:n*(idx-1)/4;
            bags[idx].fill(view->tokens,a,b);
            ready[idx]=true;
        }
        return bags[idx];
    }
    void prebuild(const View& v) {
        begin(v);
        for(int i=0;i<6;++i) get(i);
    }
};
int suffix(const View& a,const View& b) {
    int limit=std::min({512,a.start,b.start});int i=0;
    while(i<limit && a.tokens[a.start-1-i]==b.tokens[b.start-1-i]) ++i;
    return i;
}
double jaccard(const Summary& a,const Summary& b) {
    const auto& x=a.short_set.size()<b.short_set.size()?a.short_set:b.short_set;
    const auto& y=&x==&a.short_set?b.short_set:a.short_set;
    int n=0;
    for(int k:x) n+=y.count(k);
    return double(n)/std::max<size_t>(1,x.size()+y.size()-n);
}
struct Item {
    std::string id;
    int n;
    std::array<double,2> history;
    std::array<int,3> expected;
    std::array<View,5> views;
    std::array<Summary,5> summaries;
};
struct Inputs { std::array<double,10> recent{}; int fallback; };
Inputs geometry(const Item& r,const Summary& z) {
    Inputs out;
    std::array<std::array<double,8>,2> values{};
    const auto& target=*z.view;
    for(int w=0;w<2;++w) {
        const Summary& a=r.summaries[2*w];
        const Summary& h=r.summaries[2*w+1];
        auto& f=values[w];
        f[0]=suffix(*a.view,target)/512.;
        f[1]=suffix(*h.view,target)/512.;
        f[2]=jaccard(a,z);
        f[3]=jaccard(h,z);
        f[4]=std::abs(target.start-a.view->start)/6144.;
        f[5]=std::abs(double(target.tokens.size())-a.view->tokens.size())/6144.;
        double anchor=double(target.tokens.size())-15.5;
        double previous=double(h.view->tokens.size())-15.5;
        double center=(r.n+1)/2.;
        f[6]=std::log(previous/anchor);
        f[7]=std::log((1+previous-h.view->start-center)/(1+anchor-target.start-center));
    }
    for(int j=0;j<8;++j) out.recent[j]=values[0][j]-values[1][j];
    out.recent[8]=r.history[0]-r.history[1];
    out.recent[9]=r.history[0]*values[0][3]-r.history[1]*values[1][3];
    out.fallback=values[0][0]<values[1][0];
    return out;
}
int decide(double gap,int fallback) {return std::abs(gap)>1e-12 ? int(gap>0):fallback;}
double similarity(Summary& a,Summary& z,int kind) {
    if(kind<2) return cosine(a.get(kind),z.get(kind));
    double v=0;
    for(int k=2;k<6;++k) v+=cosine(a.get(k),z.get(k));
    return v*.25;
}
struct Result {int choice;int cheap;int terms;};
Result route(Item& r,const std::array<Model,3>& m,int mode,bool warm) {
    Summary cold;
    if(!warm) cold.begin(r.views[4]);
    Summary& z=warm?r.summaries[4]:cold;
    Inputs x=geometry(r,z);
    if((mode==1 || mode==2) && m[mode].threshold<1e90) {
        const auto& cheap=m[mode];
        double score=std::inner_product(cheap.coef.begin(),cheap.coef.end(),x.recent.begin(),cheap.intercept);
        if(std::abs(score)*r.n>=cheap.threshold)
            return {decide(score,x.fallback),1,0};
    }
    const auto& h=m[0];
    double gap=std::inner_product(h.coef.begin(),h.coef.begin()+8,x.recent.begin(),h.intercept);
    double bound=0;
    for(int j=8;j<14;++j) bound+=std::abs(h.coef[j]);
    constexpr std::array<int,6> order={1,4,0,3,2,5};
    for(int i=0;i<6;++i) {
        if(mode==3 && std::abs(gap)>bound+1e-10) return {decide(gap,x.fallback),int(i==0),i};
        int j=order[i];int prior=j/3;int kind=j%3;
        gap+=h.coef[8+j]*(similarity(r.summaries[prior],z,kind)-similarity(r.summaries[2+prior],z,kind));
        bound-=std::abs(h.coef[8+j]);
    }
    return {decide(gap,x.fallback),0,6};
}
int main(int argc,char** argv) {
    if(argc!=3) throw std::runtime_error("usage: selective-timing INPUT ROUNDS");
    std::ifstream in(argv[1]);
    int n=0;in>>n;
    if(!in || n<=0) throw std::runtime_error("bad case count");
    std::array<Model,3> models;
    for(auto& m:models) {
        int dim;in>>dim;
        if(dim<8 || dim>14) throw std::runtime_error("bad coefficient count");
        m.coef.resize(dim);for(auto& v:m.coef) in>>v;in>>m.intercept>>m.threshold;
    }
    if(models[0].coef.size()!=14 || models[1].coef.size()!=8 || models[2].coef.size()!=10)
        throw std::runtime_error("shape differs from fitted policy");
    std::vector<Item> items(n);
    for(auto& r:items) {
        in>>r.id>>r.n;
        for(auto& v:r.history) in>>v;
        for(auto& w:r.expected) in>>w;
        for(int j=0;j<5;++j) {
            int size;auto& v=r.views[j];in>>size>>v.start;
            if(size<=0 || v.start<0 || v.start+r.n>size) throw std::runtime_error("bad span");
            v.tokens.resize(size);for(auto& token:v.tokens) in>>token;
            r.summaries[j].prebuild(v);
        }
    }
    if(!in) throw std::runtime_error("short input");
    int rounds=std::stoi(argv[2]);
    std::mt19937 rng(917530);
    std::vector<int> order(n);std::iota(order.begin(),order.end(),0);
    for(int round=-1;round<rounds;++round) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int k:order) {
            auto& r=items[k];int offset=(k+round+8)%8;
            for(int z=0;z<8;++z) {
                // A Williams design balances both position and first-order carryover.
                constexpr std::array<int,8> order8={0,1,7,2,6,3,5,4};
                int arm=(offset+order8[z])%8;int mode=arm%4;bool warm=arm>=4;
                auto start=std::chrono::steady_clock::now();auto result=route(r,models,mode,warm);
                auto end=std::chrono::steady_clock::now();
                if(result.choice!=r.expected[mode==3?0:mode])
                    throw std::runtime_error("native/Python worker disagreement "+r.id);
                if(round>=0) std::cout<<round<<" "<<k<<" "<<arm<<" "<<result.cheap<<" "<<result.terms<<" "
                    <<std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count()<<"\n";
            }
        }
    }
}
