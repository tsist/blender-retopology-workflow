"""Resample ruled strips using the original polylines, with a common span count."""
import numpy as np
from .source import need
from .regions import dist


def join(a,b):
    if dist(a[0],b[-1])<dist(a[0],b[0]):
        return b[::-1]
    return b


def walk(rows):
    n=len(rows[0])
    return np.vstack(rows),np.array([[j,j+1,j+n+1,j+n] for i in range(len(rows)-1)
            for j in range(i*n,i*n+n-1)],int)


def sample(p,n,offset=.0097,ts=None):
    """Move knots in the normal direction. Segment centres are not source vertices."""
    if n==len(p)-1 and ts is None:
        return p.copy()
    if ts is None: ts=np.linspace(0,len(p)-1,n+1)
    center=p.mean(axis=0)
    d=p-center
    center+=np.linalg.lstsq(np.c_[d*2,np.ones(len(p))],np.sum(d*d,axis=1),rcond=.00002)[0][:3]
    k=np.minimum(np.floor(ts).astype(int),len(p)-2)
    q=p[k]+(ts-k)[:,None]*(p[k+1]-p[k])
    return q+(q-center)*(np.broadcast_to(offset,(len(q),))/dist(q,center))[:,None]


def slot(g,i,n=None):
    arcs=sorted(g.edges[i],key=lambda u:len(g.raw(u)),reverse=True)[:2]
    sides=[u for u in g.edges[i] if u not in arcs]
    a,b=map(g.raw,arcs)
    b=join(a,b)
    need(len(a)==len(b) and len(sides)==2,'unmatched slot sections')
    c=join(a,g.raw(sides[0]))
    d=join(a,g.raw(sides[1]))
    if dist(a[0],c[0])>dist(a[0],d[0]):
        c,d=d,c
    need(len(c)==len(d),'unequal slot station count')
    # Keep the width at each lip, including the taper. Leave the two
    # endpoint chords anchored and free the interior knots in 3-to-2 blocks.
    spans=len(a)-1
    skip=spans//3
    n=n or spans-skip+skip%2
    rows=[]
    for x,y in zip(c,d):
        key=min([a,b],key=lambda t:abs(dist(x,y)-dist(t[0],t[-1])))
        q=key+x-key[0]
        need(dist(q[-1],y)<.0001,'unknown slot taper')
        ts=np.linspace(0,spans,n+1)
        ts[1]-=.07
        ts[-2]+=.07
        row=sample(q,n,.00945,ts=ts)
        row[[0,-1]]=q[[0,-1]]
        rows.append(row)
    v,f=walk(rows)
    g.consume(i,v,f,'channel')


def shoulder(g,i,n=None):
    arcs=sorted(g.edges[i],key=lambda u:len(g.raw(u)),reverse=True)[:2]
    a,b=map(g.raw,arcs)
    b=join(a,b)
    need(len(a)==len(b) and np.max(dist((b-a),b[0]-a[0]))<.0001,'nonparallel shoulder')
    n=n or int(np.ceil((len(a)-1)*2/3))
    A=sample(a,n,.00984)
    B=A+b[0]-a[0]
    # Preserve junction support planes along the two end generators.
    for k in (0,-1):
        delta=A[k]-a[k]
        for side in g.edges[i]:
            if side in arcs or min(dist(g.raw(side),a[k]))>.0001:continue
            normal=g.normal.get(g.other(i,side))
            if normal is not None:
                d=delta-normal*(normal@delta)
                if np.linalg.norm(d)>1e-6:
                    A[k]=a[k]+d*.00994/np.linalg.norm(d)
                    B[k]=b[k]+d*.00994/np.linalg.norm(d)
    g.consume(i,*walk([A,B]),'shoulder')


def corner(g,wall,chamfer,n=None):
    mid=g.chain(wall,chamfer)
    low=max((u for u in g.edges[chamfer] if u!=mid),key=lambda u:len(g.raw(u)))
    high=max((u for u in g.edges[wall] if u!=mid),key=lambda u:len(g.raw(u)))
    b=g.raw(mid)
    a,c=(join(b,g.raw(u)) for u in (low,high))
    n=n or len(b)-3
    def arc(p):
        return np.vstack((p[0],sample(p[1:-1],n,.0093),p[-1]))
    A,B,C=map(arc,(a,b,c))
    g.consume(chamfer,*walk([A,B]),'recess-bevel')
    g.consume(wall,*walk([B,C]),'recess-wall')
