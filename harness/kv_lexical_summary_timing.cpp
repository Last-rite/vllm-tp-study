// Time the lexical part of the routing decision after geometry is available.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using Tokens=std::vector<int>;
constexpr int Dimensions=86;
constexpr int Stride=96;
using Signs=std::array<std::array<uint64_t,2>,6>;
using Packed=std::array<uint64_t,16>;
using Bags=std::array<std::unordered_map<int,int>,6>;
struct Exact {
    Bags counts;
    std::array<double,6> norm{};
    explicit Exact(const Tokens& tokens) {
        int n=tokens.size();
        for(int k=0;k<6;++k) {
            int start=k==0?0:(k==1?std::max(0,n-512):n*(k-2)/4);
            int end=k<2?n:n*(k-1)/4;
            for(int i=start;i<end;++i) ++counts[k][tokens[i]];
            for(auto [token,count]:counts[k]) norm[k]+=double(count)*count;
            norm[k]=std::sqrt(norm[k]);
        }
    }
};
double cosine(const Exact& a,const Exact& b,int k) {
    if(!a.norm[k] || !b.norm[k]) return a.norm[k]==b.norm[k];
    const auto& x=a.counts[k];const auto& y=b.counts[k];
    const auto& small=x.size()<y.size()?x:y;
    const auto& large=x.size()<y.size()?y:x;
    double dot=0;
    for(auto [key,f]:small) {
        auto it=large.find(key);
        if(it!=large.end()) dot+=double(f)*it->second;
    }
    return dot/(a.norm[k]*b.norm[k]);
}

Signs signature(const Tokens& t,const std::vector<int8_t>& bank) {
    std::array<std::array<int,Stride>,6> sum{};
    int n=t.size();
    auto add=[&](int bin,int begin,int end) {
        for(int i=begin;i<end;++i) {
            const int8_t* row=&bank[size_t(t[i])*Stride];
            for(int j=0;j<Dimensions;++j) sum[bin][j]+=row[j];
        }
    };
    for(int q=0;q<4;++q) add(2+q,n*q/4,n*(q+1)/4);
    add(1,std::max(0,n-512),n);
    for(int j=0;j<Dimensions;++j)
        sum[0][j]=sum[2][j]+sum[3][j]+sum[4][j]+sum[5][j];
    Signs result{};
    for(int b=0;b<6;++b) for(int i=0;i<Dimensions;++i)
        if(sum[b][i]>=0) result[b][i/64]|=uint64_t(1)<<(i%64);
    return result;
}
int width(int b,bool reduced) {return reduced?84:85+int(b<4);}
Packed pack(const Signs& origin,const Signs& prior,bool reduced,int failed) {
    Packed out{};int pos=0;
    for(int bin=0;bin<12;++bin) {
        const auto& s=(bin<6?origin:prior)[bin%6];
        for(int i=0;i<width(bin,reduced);++i,++pos)
            out[pos/64]|=((s[i/64]>>(i%64))&1)<<(pos%64);
    }
    if(reduced) {
        if(pos!=1008 || failed<0 || failed>65535) throw std::runtime_error("count outside representation");
        out[15]|=uint64_t(failed)<<48;
    } else if(pos!=1024) throw std::runtime_error("wrong resident byte budget");
    return out;
}
uint64_t word(const Packed& a,int offset) {
    int w=offset/64,s=offset%64;uint64_t v=a[w]>>s;
    if(s && w+1<16) v|=a[w+1]<<(64-s);
    return v;
}
struct Case {
    int n=0,fallback=0;
    Tokens target;
    std::vector<Exact> exact;
    Signs query{};
    std::array<std::array<Packed,2>,3> compact;
    std::array<double,4> base{},expected{};
    std::array<int,4> choice{};
};
using Coefs=std::array<std::array<double,8>,4>;
using Lut=std::array<std::array<double,Dimensions+1>,Dimensions+1>;
double score(const Case& c,const Coefs& coef,int arm,const Exact* target,const Signs* query,const Lut& lut) {
    double result=c.base[arm];
    for(int w=0;w<2;++w) {
        int pos=0;
        const Packed* p=arm?&c.compact[arm-1][w]:nullptr;
        for(int role=0;role<2;++role) {
            std::array<double,6> cosines{};
            for(int k=0;k<6;++k) {
                if(arm==0) cosines[k]=cosine(c.exact[2*w+role],*target,k);
                else {
                    int bits=width(role*6+k,arm!=1);
                    uint64_t mask=(uint64_t(1)<<(bits-64))-1;
                    int diff=__builtin_popcountll(word(*p,pos)^(*query)[k][0])
                        +__builtin_popcountll((word(*p,pos+64)^(*query)[k][1])&mask);
                    cosines[k]=lut[bits][diff];pos+=bits;
                }
            }
            double sign=w==0?1.:-1.;
            const auto& h=coef[arm];int i=3*role;
            result+=sign*(h[i]*cosines[0]+h[i+1]*cosines[1]+h[i+2]*
                          std::accumulate(cosines.begin()+2,cosines.end(),0.)*.25);
            if(arm==3 && role==1) {
                double rate=double((*p)[15]>>48)/c.n;
                result+=sign*rate*(h[6]+h[7]*cosines[0]);
            }
        }
    }
    return result;
}

int main(int argc,char**argv) {
    if(argc!=4) throw std::runtime_error("usage: INPUT SIGN_TABLE ROUNDS");
    std::ifstream bankfile(argv[2],std::ios::binary|std::ios::ate);
    auto bytes=bankfile.tellg();if(bytes<=0 || bytes%Stride!=0) throw std::runtime_error("bad sign matrix");
    std::vector<int8_t> bank(bytes);bankfile.seekg(0);bankfile.read(reinterpret_cast<char*>(bank.data()),bytes);
    std::ifstream input(argv[1]);int cases;input>>cases;
    if(!input || cases<1) throw std::runtime_error("invalid case count");
    Coefs coefs{};for(auto& row:coefs) for(double& v:row) input>>v;
    Lut table{};
    for(int i=84;i<=Dimensions;++i) for(int j=0;j<=i;++j) table[i][j]=std::cos(std::acos(-1.)*j/i);
    std::vector<Case> collection(cases);
    for(Case& c:collection) {
        int f[2];input>>c.n>>c.fallback>>f[0]>>f[1];
        for(double& x:c.base) input>>x;
        for(double& x:c.expected) input>>x;
        for(int& x:c.choice) input>>x;
        std::array<Signs,5> q;
        for(int i=0;i<5;++i){
            int n;input>>n;if(n<0) throw std::runtime_error("negative prefix");
            Tokens t(n);
            for(int& token:t) {input>>token;if(token<0||size_t(token)>=bank.size()/Stride) throw std::runtime_error("bad token");}
            c.exact.emplace_back(t);q[i]=signature(t,bank);
            if(i==4) {c.target=std::move(t);c.query=q[i];}
        }
        for(int arm=1;arm<=3;++arm) for(int w=0;w<2;++w) {
            auto& dst=c.compact[arm-1][w];
            dst=pack(q[2*w],q[2*w+1],arm!=1,arm==3?f[w]:0);
            std::string hex;input>>hex;
            static const std::string digits="0123456789abcdef";
            std::string calc;
            for(auto v:dst) for(int i=0;i<8;++i) {
                unsigned b=(v>>(8*i))&255;calc+=digits[b>>4];calc+=digits[b&15];
            }
            if(calc!=hex) throw std::runtime_error("Python/native resident bytes differ");
        }
    }
    if(!input || !bankfile) throw std::runtime_error("incomplete input");
    int rounds=std::stoi(argv[3]);std::mt19937 rng(649715);std::vector<int> order(cases);
    std::iota(order.begin(),order.end(),0);
    for(int round=-1;round<rounds;++round) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int row:order) for(int step:std::array<int,8>{0,1,7,2,6,3,5,4}) {
            const Case& c=collection[row];int arm=(row+round+8+step)%8;int mode=arm%4;
            auto tic=std::chrono::steady_clock::now();double gap;
            if(arm>=4) gap=score(c,coefs,mode,&c.exact.back(),&c.query,table);
            else if(!mode) {Exact cold(c.target);gap=score(c,coefs,mode,&cold,nullptr,table);}
            else {Signs cold=signature(c.target,bank);gap=score(c,coefs,mode,nullptr,&cold,table);}
            auto toc=std::chrono::steady_clock::now();
            int choice=std::abs(gap)>1e-12?int(gap>0):c.fallback;
            if(std::abs(gap-c.expected[mode])>1e-9 || choice!=c.choice[mode])
                throw std::runtime_error("Python/native predicted gap or choice differs at row "+std::to_string(row));
            if(round>=0) std::cout<<round<<" "<<row<<" "<<arm<<" "<<std::chrono::duration_cast<std::chrono::nanoseconds>(toc-tic).count()<<"\n";
        }
    }
}
