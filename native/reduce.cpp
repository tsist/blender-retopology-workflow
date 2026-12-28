// Bounded-memory edge-collapse proxy for closed triangle meshes. Coordinates in object units.
// Each pass reindexes active corners. A touched vertex is never used twice in a pass.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
using std::vector;
struct P {
 double x,y,z;
 P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
 P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
 P operator*(double s)const{return {x*s,y*s,z*s};}
 double dot(P b)const{return x*b.x+y*b.y+z*b.z;}
 double sq()const{return dot(*this);}
 P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Q {
 double v[10]={};
 void add(P n,double d){
  double a[]={n.x,n.y,n.z,d};
  int k=0;
  for(int i=0;i<4;i++)for(int j=i;j<4;j++)v[k++]+=a[i]*a[j];
 }
 void join(const Q& b){for(int i=0;i<10;i++)v[i]+=b.v[i];}
 double error(P p)const{
  return p.x*(v[0]*p.x+2*(v[1]*p.y+v[2]*p.z+v[3]))+
    p.y*(v[4]*p.y+2*(v[5]*p.z+v[6]))+p.z*(v[7]*p.z+2*v[8])+v[9];
 }
};
using Callback=void(*)(int,int);
extern "C" __declspec(dllexport) int reduce_local(double* xyz,int nv,int* f,int nf,int goal,const unsigned char* pinned,int* schedule,Callback progress){
 try {
  if(nv<=0||nv>16000000||nf<=0||nf>32000000||goal<4||!xyz||!f||!pinned||!schedule||!progress)return -1;
  const bool replay=schedule[0]>0;
  vector<P> p(nv);
  for(int i=0;i<nv;i++)p[i]={xyz[3*i],xyz[3*i+1],xyz[3*i+2]};
  vector<Q> q(nv);
  vector<int> first(nv),next(3*nf),near,faces,mark(nv,-1);
  vector<unsigned char> used(nv);
  double area=0;
  for(int i=0;i<3*nf;i++)if(f[i]<0||f[i]>=nv)return -2;
  for(int i=0;i<3*nf;i+=3){
   P a=p[f[i]],n=(p[f[i+1]]-a).cross(p[f[i+2]]-a);
   double len=std::sqrt(n.sq());
   if(!(len>0))return -3;
   area+=len*.5;
   n=n*(1/len);
   for(int j=0;j<3;j++)q[f[i+j]].add(n,-a.dot(n));
  }
  for(int pass=0;pass<42 && (replay?schedule[2*pass]>0:nf>goal);pass++){
   progress(pass,nf);
   std::fill(first.begin(),first.end(),-1);
   std::copy(pinned,pinned+nv,used.begin());
   std::fill(mark.begin(),mark.end(),-1);
   for(int i=0;i<3*nf;i++){next[i]=first[f[i]];first[f[i]]=i;}
   int left=nf;
   if(!replay)schedule[2*pass]=nf;
   const int end=replay?std::min(nv,schedule[2*pass+1]):nv;
   double span=area/schedule[2*pass]*(pass<2?3.0:6.0);
   int a=0;
   for(;a<end && (replay||left>goal);a++){
    if(used[a]||first[a]<0)continue;
    near.clear();faces.clear();
    for(int k=first[a];k>=0;k=next[k]){
     int i=k-k%3;
     if(f[i]<0)continue;
     faces.push_back(i);
     for(int t=i;t<i+3;t++)if(f[t]!=a&&mark[f[t]]!=a){
       mark[f[t]]=a; near.push_back(f[t]);
     }
    }
    if(near.size()!=faces.size()||near.size()<3)continue;
    double best=span*(pass<2?.011:(pass<7?.05:(pass<11?.25:.85)));
    int b=-1;P pos{};
    for(int j:near){
     if(used[j])continue;
     P u=p[a],w=p[j],v=(u+w)*.5;
     double l=(w-u).sq();
     if(l>span)continue;
     Q e=q[a]; e.join(q[j]);
     double x=e.error(u),y=e.error(w),z=e.error(v);
     double h=2*(x+y-2*z);
     double t=h>1.e-20 ? std::clamp(.5+(x-y)/(2*h),0.,1.) : .5;
     P proposed=u+(w-u)*t;
     double cost=.002*l+std::max(0.,e.error(proposed));
     if(cost<best){best=cost;b=j;pos=proposed;}
    }
    if(b<0)continue;
    // Link condition: the only common neighbours must be the two opposite vertices.
    int ncommon=0,nfaces=0,shared[2]={-1,-1},balance=0;
    bool ok=true;
    for(int k=first[b];k>=0;k=next[k]){
     int i=k-k%3;
     if(f[i]<0)continue;
     int c=f[i+(k%3+1)%3],d=f[i+(k%3+2)%3];
     if(c==a||d==a){
      if(nfaces>=2){ok=false;break;}
      shared[nfaces++]=c==a?d:c;balance+=c==a?1:-1;
     }else faces.push_back(i);
     ncommon+=int(mark[c]==a)+int(mark[d]==a);
    }
    if(!ok||ncommon!=4||nfaces!=2||balance||shared[0]==shared[1]||faces.size()<=4)continue;
    for(int i:faces){
     P v[3],w[3];int count=0;
     for(int t=0;t<3;t++){
      int id=f[i+t];v[t]=p[id];w[t]=v[t];
      if(id==a||id==b){w[t]=pos;count++;}
     }
     if(count==2)continue;
     P n=(v[1]-v[0]).cross(v[2]-v[0]),m=(w[1]-w[0]).cross(w[2]-w[0]);
     double dot=n.dot(m);
     if(dot<=0||dot*dot<.36*m.sq()*n.sq()||m.sq()<n.sq()*.004){ok=false;break;}
    }
    if(!ok)continue;
    used[a]=used[b]=1;
    p[a]=pos;q[a].join(q[b]);
    for(int i:faces){
     int count=0;
     for(int j=i;j<i+3;j++){if(f[j]==b)f[j]=a;if(f[j]==a)count++;}
     if(count==2)f[i]=-1;
    }
    left-=2;
   }
   if(!replay)schedule[2*pass+1]=a;
   if(left==nf){if(replay||pass<11)continue;break;}
   int j=0;
   for(int i=0;i<3*nf;i+=3)if(f[i]>=0)for(int k=i;k<i+3;k++)f[j++]=f[k];
   if(j!=3*left)return -4;
   nf=left;
  }
  for(int i=0;i<nv;i++){xyz[3*i]=p[i].x;xyz[3*i+1]=p[i].y;xyz[3*i+2]=p[i].z;}
  return nf;
 } catch(...) {return -5;}
}
