// Deterministic incremental byte-BPE trainer, same pretokenization as paritybpe.py.
// Standard pooled, initial-byte-normalized, adaptive weighted, and fair-max
// (Foroutan et al., ACL 2026, adapted to a single aligned training corpus).
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using I=long long;using K=uint64_t; using C=std::array<I,4>;
using Word=std::vector<int>;
K pairkey(int a,int b){return (K(uint32_t(a))<<32)|uint32_t(b);}
int left(K k){return int(k>>32);}int right(K k){return int(k&0xffffffffu);}
std::unordered_map<K,int> pairs(const Word&w){std::unordered_map<K,int> r;for(size_t i=1;i<w.size();i++)r[pairkey(w[i-1],w[i])]++;return r;}
struct Entry{C c{};std::unordered_set<int> posting;};
int main(int argc,char**argv){
 if(argc<5){std::cerr<<"usage: bpe WORD_COUNTS MODE ALPHA VOCAB\n";return 2;}
 std::ifstream in(argv[1]);std::string mode=argv[2];double alpha=std::stod(argv[3]);int vocab=std::stoi(argv[4]);
 if(!in||vocab<256||(mode!="pooled"&&mode!="balanced"&&mode!="adaptive"&&mode!="fairmax"))return 2;
 std::vector<Word> words;std::vector<C> counts;int len;
 C totals{};while(in>>len){Word w(len);for(auto&x:w)in>>x;C cs;for(auto&x:cs)in>>x;words.push_back(w);counts.push_back(cs);for(int j=0;j<4;j++)totals[j]+=I(len)*cs[j];}
 const C initial=totals;
 std::unordered_map<K,Entry> map;map.reserve(100000);
 auto update=[&](K k,int idx,int mult,int sign){
   if(sign>0){auto&e=map[k];e.posting.insert(idx);for(int j=0;j<4;j++)e.c[j]+=I(sign)*mult*counts[idx][j];}
   else {auto it=map.find(k);if(it==map.end()){std::cerr<<"missing pair";std::exit(3);}auto&e=it->second;e.posting.erase(idx);for(int j=0;j<4;j++)e.c[j]-=I(mult)*counts[idx][j];if(e.posting.empty())map.erase(it);}
 };
 for(int i=0;i<int(words.size());i++)for(auto [p,n]:pairs(words[i]))update(p,i,n,1);
 for(int k=256;k<vocab&&!map.empty();k++){
  std::array<double,4> w{1,1,1,1};
  if(mode=="balanced"||mode=="adaptive"){
    I low=std::max<I>(1,*std::min_element(totals.begin(),totals.end()));
    for(int j=0;j<4;j++){w[j]=1.0/std::max<I>(1,initial[j]);if(mode=="adaptive")w[j]*=std::min(9.0,std::pow(double(totals[j])/low,alpha));}
  }else if(mode=="fairmax"){
    // Parallel training rows have identical content counts across languages.
    // Choose largest token total (lowest content-normalized compression), then highest pair frequency in that language.
    const int worst=int(std::max_element(totals.begin(),totals.end())-totals.begin());w={0,0,0,0};w[worst]=1;
  }
  double score=-1;K best=std::numeric_limits<K>::max();
  for(const auto&[p,e]:map){
    const double s=e.c[0]*w[0]+e.c[1]*w[1]+e.c[2]*w[2]+e.c[3]*w[3];
    if(s>score||(s==score&&p<best)){best=p;score=s;}
  }
  if(score<=0 && mode=="fairmax"){ // no available pair in worst group: continue using pooled frequency
    score=-1;best=std::numeric_limits<K>::max();
    for(const auto&[p,e]:map){double s=e.c[0]+e.c[1]+e.c[2]+e.c[3];if(s>score||(s==score&&p<best)){score=s;best=p;}}
  }
  auto& e=map.at(best);std::vector<int> impacted(e.posting.begin(),e.posting.end());
  for(int i:impacted){
    const Word& old=words[i];Word next;next.reserve(old.size());
    for(size_t j=0;j<old.size();){if(j+1<old.size()&&old[j]==left(best)&&old[j+1]==right(best)){next.push_back(k);j+=2;}else next.push_back(old[j++]);}
    I n=old.size()-next.size();if(!n)continue;
    for(int j=0;j<4;j++)totals[j]-=n*counts[i][j];
    for(auto [p,v]:pairs(old)) update(p,i,v,-1);
    words[i]=std::move(next);
    for(auto [p,v]:pairs(words[i])) update(p,i,v,1);
  }
  std::cout<<left(best)<<" "<<right(best)<<"\n";
 }
}
