// Read Blender loop topology directly; one linear pass plus DSU and vertex fan checks.
#include <algorithm>
#include <cmath>
#include <vector>
using std::vector;
namespace {
struct Point {
    double x,y,z;
    Point operator-(Point b) const {return {x-b.x,y-b.y,z-b.z};}
    Point cross(Point b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double dot(Point b) const {return x*b.x+y*b.y+z*b.z;}
    double sq() const {return dot(*this);}
};
int root(vector<int>& parent, int v) {
    while (parent[v] >= 0) {
        if (parent[parent[v]] >= 0) parent[v]=parent[parent[v]];
        v=parent[v];
    }
    return v;
}
bool join(vector<int>& parent,int a,int b) {
    a=root(parent,a);
    b=root(parent,b);
    if (a==b) return false;
    if (parent[a]>parent[b]) std::swap(a,b);
    parent[a]+=parent[b];
    parent[b]=a;
    return true;
}
bool crossing(Point a,Point b,Point c,Point d) {
    // A proper bow-tie has two coplanar opposite segments crossing strictly.
    Point ab=b-a, cd=d-c;
    Point n=ab.cross(c-a);
    double h=n.dot(d-a);
    if (h*h > 1e-25*n.sq()*(d-a).sq()) return false;
    return n.dot(ab.cross(d-a))<0 && cd.cross(a-c).dot(cd.cross(b-c))<0;
}
}

extern "C" __declspec(dllexport) int rt_closed(
    int nv,int ne,int nf,int nl,const float* xyz,const int* ev,
    const int* first,const int* cv,const int* ce,int* result) noexcept {
    try {
        if (!xyz || !ev || !first || !cv || !ce || !result || nv<3 || nv>16000000 ||
            ne<3 || ne>64000000 || nf<2 || nf>32000000 || nl!=ne*2 ||
            nl<3*nf || nl>4*nf || first[0]!=0) return 1;
        int components=nv, quads=0;
        vector<int> parent(nv,-1), opposite(ne,-1), around(nl);
        // Per-corner distance to face start and length, for reversed duplicates.
        vector<unsigned char> slot(nl);
        for (int f=0;f<nf;f++) {
            result[0]=f;
            const int begin=first[f], end=(f==nf-1?nl:first[f+1]);
            if (begin<0 || begin>=nl || end>nl || end<=begin ||
                (end-begin!=3 && end-begin!=4)) return 2;
            int n=end-begin;
            quads+=(n==4);
            Point p[4];
            for (int j=0;j<n;j++) {
                int v=cv[begin+j];
                if (v<0 || v>=nv) return 3;
                p[j]={xyz[3*v],xyz[3*v+1],xyz[3*v+2]};
                if (!std::isfinite(p[j].sq())) return 4;
                for (int k=0;k<j;k++) {
                    if (v==cv[begin+k] || !(p[k]-p[j]).sq()) return 5;
                }
            }
            for (int j=0;j<(n==3?1:4);j++) {
                Point a=p[(j+1)%n]-p[j], b=p[(j+2)%n]-p[j];
                if (a.cross(b).sq()<=a.sq()*b.sq()*1e-28) return 6;
            }
            if (n==4 && (crossing(p[0],p[1],p[2],p[3]) ||
                         crossing(p[1],p[2],p[3],p[0]))) return 7;
            int other=-1;
            bool duplicate=true;
            for (int t=begin;t<end;t++) {
                int next=(t+1==end?begin:t+1);
                const int edge=ce[t],v=cv[t],w=cv[next];
                if (edge<0 || edge>=ne) return 8;
                int a=ev[2*edge], b=ev[2*edge+1];
                if (!((a==v && b==w) || (b==v && a==w))) return 9;
                int prev=opposite[edge];
                slot[t]=static_cast<unsigned char>((n-3)*4 + (t-begin));
                around[t]=next;
                if (prev==-1) {
                    duplicate=false;
                    opposite[edge]=t;
                    components-=join(parent,v,w);
                } else {
                    if (prev<0) return 10;
                    if (cv[prev]!=w) return 11;
                    int priorStart=prev-(slot[prev]&3);
                    if (other==-1) other=priorStart;
                    if (priorStart!=other || slot[prev]/4+3!=n) duplicate=false;
                    // Cross the shared edge, then step to the next corner at v.
                    std::swap(around[prev],around[t]);
                    opposite[edge]=-2;
                }
            }
            if (duplicate) return 12;
        }
        for (int e=0;e<ne;e++) if (opposite[e]!=-2) {
            result[0]=e;
            return 13;
        }
        // Each outgoing corner belongs to exactly one cycle per manifold vertex.
        // Reuse DSU and edge buffers for fan and neighbour visitation stamps.
        if (nv>ne) return 14;
        std::fill(parent.begin(),parent.end(),-1);
        std::fill(opposite.begin(),opposite.begin()+nv,-1);
        int visited=0;
        for (int start=0;start<nl;start++) {
            if (around[start]==-1) continue;
            const int v=cv[start];
            result[0]=v;
            if (parent[v]!=-1) return 15;
            parent[v]=start;
            visited++;
            int t=start;
            do {
                if (t<0 || t>=nl || cv[t]!=v || around[t]<0) return 16;
                int e=ce[t], a=ev[2*e], b=ev[2*e+1], w=(a==v?b:a);
                if (opposite[w]==v) return 17;
                opposite[w]=v;
                int nxt=around[t];
                around[t]=-1;
                t=nxt;
            } while (t!=start);
        }
        if (visited!=nv) {
            result[0]=static_cast<int>(std::find(parent.begin(),parent.end(),-1)-parent.begin());
            return 14;
        }
        result[0]=components;
        result[1]=quads;
        return 0;
    } catch (...) {return 18;}
}
