// Adapted from original Quishing byte-mode batch encoder. Fixed ECC M.
#include <bits/stdc++.h>
#include "qrcodegen.h"
using namespace std;
using B=unsigned char;
using V=vector<B>;
B mul[256][256],poly[31][30];
void init(){
 for(int i=0;i<256;i++)for(int j=0;j<256;j++){
  int a=i,b=j,r=0;while(b){if(b&1)r^=a;b>>=1;a=(a<<1)^((a>>7)*285);}mul[i][j]=r;
 }
 for(int p=1;p<=30;p++){
  B g[31]={1},x=1;
  for(int i=0;i<p;i++){for(int j=i+1;j>0;j--)g[j]^=mul[g[j-1]][x];x=mul[x][2];}
  memcpy(poly[p],g+1,p);
 }
}
struct Layout{
 int k,blocks,p; V masks[8];vector<uint16_t> pos;
 void load(istream& in,int n){
  in.read((char*)&k,4);in.read((char*)&blocks,4);in.read((char*)&p,4);
  for(auto &m:masks){m.resize(n*n);in.read((char*)m.data(),n*n);}
  pos.resize(8*(k+blocks*p));in.read((char*)pos.data(),pos.size()*2);
  if(!in)abort();
 }
 V code(const V& src,int v)const{
  int l=src.size(),j=v<10?1:2;
  V d(k);d[0]=64+(v<10?l>>4:l>>12);if(j==2)d[1]=l>>4;
  int carry=l&15;
  for(B b:src){d[j++]=(carry<<4)|(b>>4);carry=b&15;}
  d[j++]=carry<<4;
  for(int z=0;j<k;j++,z++)d[j]=(z&1)?17:236;
  V seq(k+p*blocks);int len=k/blocks,shorts=blocks-k%blocks,offset=0;
  for(int r=0;r<blocks;r++){
   int count=len+(r>=shorts);B rem[32]={};
   for(int t=0;t<count;t++){
    B b=d[offset++];seq[t*blocks+r-(t==len?shorts:0)]=b;
    auto table=mul[b^rem[0]];
    for(int h=0;h<p;h++)rem[h]=rem[h+1]^table[poly[p][h]];
   }
   for(int t=0;t<p;t++)seq[k+t*blocks+r]=rem[t];
  }
  return seq;
 }
} L[4][41];
int score(const V& a,int n){
 int total=0,dark=0;int cols[180]={},run[180]={};
 for(int y=0;y<n;y++){
  int line=0,len=0;
  for(int x=0;x<n;x++){
   int i=y*n+x,b=a[i];dark+=b;
   if(y&&x)total+=3*((a[i-1]==b)&(a[i-n]==b)&(a[i-n-1]==b));
   len=1+len*((line&1)==b);line=((line<<1)|b)&2047;
   run[x]=1+run[x]*((cols[x]&1)==b);cols[x]=((cols[x]<<1)|b)&2047;
   total+=(len>=5)+2*(len==5)+(run[x]>=5)+2*(run[x]==5);
   total+=40*((x>=10 && (line==1488||line==93))+(y>=10 && (cols[x]==1488||cols[x]==93)));
  }
 }
 return total+10*(abs(100*dark-50*n*n)/(5*n*n));
}
struct Entry{int id; V bytes;};
struct Result{int v=0,m=0,s[8]={};V pack;};
Result encode(const V& b,int e){
 Result r;int v=1;
 while(v<=40 && L[e][v].k<int(b.size())+(v<10?2:3))v++;
 if(v>40)return r;
 r.v=v;auto &t=L[e][v];int n=17+4*v;
 V raw=t.code(b,v),base(n*n),candidate(n*n),best;
 for(int j=0;j<(int)t.pos.size();j++)base[t.pos[j]]=(raw[j/8]>>(7-j%8))&1;
 for(int m=0;m<8;m++){
  for(int i=0;i<n*n;i++)candidate[i]=base[i]^t.masks[m][i];
  r.s[m]=score(candidate,n);
  if(!m||r.s[m]<r.s[r.m]){r.m=m;best=candidate;}
 }
 // Independent encoder with automatic version and fixed ECC, segment and selected mask.
 B tmp[qrcodegen_BUFFER_LEN_MAX],ref[qrcodegen_BUFFER_LEN_MAX];
 memcpy(tmp,b.data(),b.size());
 if(!qrcodegen_encodeBinary(tmp,b.size(),ref,(qrcodegen_Ecc)e,1,40,(qrcodegen_Mask)r.m,false)||ref[0]!=n)abort();
 r.pack.resize((n*n+7)/8);
 for(int i=0;i<n*n;i++){
  if(best[i]!=((ref[1+i/8]>>(i%8))&1))abort();
  r.pack[i/8]|=best[i]<<(7-i%8);
 }
 return r;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 init();ifstream tables("tables.bin",ios::binary);
 for(int v=1;v<=40;v++)L[1][v].load(tables,17+4*v);
 ifstream in(argv[1],ios::binary);ofstream out(argv[2],ios::binary);
 if(!in||!out)return 3;
 int cnt=0,bs=stoi(argv[3]);if(bs<1)return 4;
 while(true){
  vector<Entry> entries;int id,len;
  while(int(entries.size())<bs && in.read((char*)&id,4)){
   in.read((char*)&len,4);if(len<1||len>10000)abort();
   Entry a{id,V(len)};in.read((char*)a.bytes.data(),len);if(!in)abort();entries.push_back(move(a));
  }
  if(entries.empty())break;
  vector<Result> ret(entries.size());
  #pragma omp parallel for schedule(dynamic,8)
  for(int j=0;j<(int)ret.size();j++)ret[j]=encode(entries[j].bytes,1);
  for(int j=0;j<(int)ret.size();j++){
   auto &r=ret[j];out.write((char*)&entries[j].id,4);out.put(1);out.put(r.v);out.put(r.m);
   out.write((char*)r.s,32);if(r.v)out.write((char*)r.pack.data(),r.pack.size());
  }
  out.flush();if(!out)abort();cnt+=entries.size();if(cnt%8192==0)cerr<<cnt<<endl;
 }
 cerr<<"rows "<<cnt<<endl;
}
