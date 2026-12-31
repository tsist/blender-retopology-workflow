"""Oriented surface graph. A chain is owned by both of its incident regions."""
from collections import defaultdict, Counter
from itertools import groupby
import numpy as np
from .source import need


def perimeter(f):
    sides = set()
    for q in f:
        for a,b in zip(q, q[1:]+q[:1]):
            if (b,a) in sides:
                sides.remove((b,a))
            else:
                need((a,b) not in sides, 'inconsistent orientation')
                sides.add((a,b))
    nxt=dict(sides)
    need(len(sides)==len(nxt),'branched perimeter')
    loops=[]
    while nxt:
        a=min(nxt)
        r=[]
        while a in nxt:
            r.append(a)
            a=nxt.pop(a)
        need(a==r[0],'open perimeter')
        loops.append(r)
    return loops


def monotonous(path):
    return tuple(path) if path[0]<path[-1] else tuple(path[::-1])


def dist(x,y):
    return np.linalg.norm(x-y,axis=-1)


class Partition:
    def __init__(self,v,f,budget,angle=18):
        self.v,self.f,self.limit=v,f,budget
        self.controls={}
        self.patches={}
        self.logs={}
        self.arcs={}
        self.owners=defaultdict(list)
        self.normal={}
        self.edges=defaultdict(list)
        self.links=defaultdict(set)
        self.faces={}
        self.paths={}
        triangles=f.tolist()
        n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        n/=np.linalg.norm(n,axis=1)[:,None]
        h={(x,y):i for i,t in enumerate(triangles) for x,y in zip(t,t[1:]+t[:1])}
        adj=[[] for _ in f]
        cutoff=np.cos(np.radians(angle))
        for (x,y),i in h.items():
            j=h[y,x]
            if n[i]@n[j]>cutoff:
                adj[i].append(j)
        ids=np.full(len(f),-1,dtype=int)
        for t in range(len(f)):
            if ids[t]>=0:
                continue
            zone=len(self.faces)
            g=[t]
            ids[t]=zone
            for a in g:
                for b in adj[a]:
                    if ids[b]<0:
                        ids[b]=zone
                        g.append(b)
            self.faces[zone]=g
            plane=n[g].mean(axis=0)
            if np.min(n[g]@plane)>1-1e-6:
                self.normal[zone]=plane/np.linalg.norm(plane)
        for i,g in self.faces.items():
            self.paths[i]=[]
            for loop in perimeter([triangles[t] for t in g]):
                runs=[]
                labels=[int(ids[h[b,a]]) for a,b in zip(loop,loop[1:]+loop[:1])]
                k=next((j for j,l in enumerate(labels) if l!=labels[j-1]),0)
                for j,row in groupby(zip(labels[k:]+labels[:k],loop[k:]+loop[:k]),lambda x:x[0]):
                    runs.append((j,[x for _,x in row]))
                path=[]
                for m,(j,r) in enumerate(runs):
                    line=r+[runs[(m+1)%len(runs)][1][0]]
                    if len(runs)==1:
                        line=r+[r[0]]
                    u=tuple(sorted((i,j)))+(min(r),) if line[0]==line[-1] else tuple(sorted((i,j)))+tuple(sorted((line[0],line[-1])))
                    if u not in self.arcs:
                        self.arcs[u]=line
                    self.owners[u].append(i)
                    self.links[i].add(j)
                    self.edges[i].append(u)
                    path.append((u,line))
                self.paths[i].append(path)
        need(all(len(z)==2 for z in self.owners.values()),'chain ownership conflict')
        self.target={}
        self.labels={}
        self.debit=0

    def other(self,i,u):
        return u[0]+u[1]-i

    def chain(self,a,b):
        hits=[u for u in self.edges[a] if self.other(a,u)==b]
        need(len(hits)==1,'ambiguous interface')
        return hits[0]

    def raw(self,u):
        return self.v[self.arcs[u]]

    def ordered(self,u,axis=0):
        r=self.arcs[u]
        return r if self.v[r[0],axis]<self.v[r[-1],axis] else r[::-1]

    def joint(self,i,p):
        p=np.asarray(p,float)
        if i in self.controls:
            need(dist(p,self.controls[i])<.00005,'incompatible port')
        self.controls[i]=p

    def share(self,u,pts):
        r=self.arcs[u]
        pts=np.array(pts,float)
        if r[0]!=r[-1]:
            if dist(pts[0],self.v[r[-1]])<dist(pts[0],self.v[r[0]]):
                pts=pts[::-1].copy()
            self.joint(r[0],pts[0])
            self.joint(r[-1],pts[-1])
        else:
            if dist(pts[0],pts[-1])<.00005:
                pts=pts[:-1]
            i=np.argmin(dist(pts,self.v[r[0]]))
            pts=np.roll(pts,-i,0)
            if (pts[1]-pts[-1])@(self.v[r[1]]-self.v[r[-2]])<0:
                pts=np.r_[pts[:1],pts[:0:-1]]
            pts=np.vstack((pts,pts[0]))
        if u in self.target:
            old=self.target[u]
            need(pts.shape==old.shape and dist(pts,old).max()<.00005,'mismatched seam')
        self.target[u]=pts

    def get(self,u):
        if u in self.target:
            return self.target[u]
        return np.array([self.controls.get(i,self.v[i]) for i in self.arcs[u]])

    def loops(self,i):
        return [np.vstack([(self.get(u) if r==self.arcs[u] else self.get(u)[::-1])[:-1] for u,r in path])
                for path in self.paths[i]]

    def reserve(self,zones,xyz,quads,label):
        zones=tuple(zones)
        pts=np.asarray(xyz,float)
        q=np.asarray(quads,int)
        need(q.ndim==2 and q.shape[1]==4 and len(q) and np.isfinite(pts).all(),'malformed piece')
        need(set(np.unique(q))==set(range(len(pts))),'loose or missing piece vertices')
        need(not set(self.labels).intersection(zones),'overlapping face ownership')
        for i in zones:self.labels[i]=label
        self.patches[zones]=(pts,q)
        self.debit+=len(q)

    def consume(self,i,pts,quads,label):
        pts=np.asarray(pts,float)
        q=np.asarray(quads,int)
        rings=perimeter(q.tolist())
        touched=set()
        for path in self.paths[i]:
            if len(path)==1:
                u=path[0][0]
                matches=min(rings,key=lambda ring:dist(pts[ring],self.raw(u)[0]).min())
                self.share(u,pts[matches])
                touched.update(matches)
                continue
            for u,r in path:
                choices=[]
                for ring in rings:
                    p=pts[ring]
                    a=int(np.argmin(dist(p,self.v[r[0]])))
                    b=int(np.argmin(dist(p,self.v[r[-1]])))
                    if a==b:continue
                    for chain in ((ring+ring)[a:a+(b-a)%len(ring)+1],(ring+ring)[b:b+(a-b)%len(ring)+1][::-1]):
                        d=dist(pts[chain,None],self.v[r][None])
                        score=d[0,0]+d[-1,-1]+d.min(axis=0).max()+d.min(axis=1).max()
                        choices.append((score,chain))
                need(choices,'cannot resolve seam')
                chain=min(choices)[1]
                self.share(u,pts[chain])
                touched.update(chain)
        need(len(touched)==sum(map(len,rings)),'perimeter points not charged')
        self.reserve([i],pts,q,label)

    def debit_floor(self):
        # Necessary only. Every accepted option is charged again on its actual quads.
        return self.debit+sum((sum(len(r) for r in self.loops(i))+1)//2-2+len(self.paths[i])
                              for i in self.faces if i not in self.labels)
