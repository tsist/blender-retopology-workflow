"""Ordered cross sections of axial bands. Radius estimates identify families only."""
import numpy as np
from collections import defaultdict


def circles(v, f, eps=0.00008):
    sides=[defaultdict(set),defaultdict(set)]
    for tri in f.tolist():
        if np.ptp(v[tri,2])<=eps:
            continue
        for x,y in zip(tri,tri[1:]+tri[:1]):
            if abs(v[x,2]-v[y,2])<=eps:
                edges=sides[int(v[tri,2].mean()>v[x,2])]
                edges[x].add(y)
                edges[y].add(x)
    unique={}
    for side in sides:
        for row in circuits(v,side,eps):
            unique[tuple(row["loop"])]=row
    return sorted(unique.values(),key=lambda q:(q["z"],q["radius"],q["center"]))


def circuits(v,edges,eps):
    unseen=set(edges)
    while unseen:
        seed=min(unseen)
        group=[seed]
        unseen.remove(seed)
        for a in group:
            for b in sorted(edges[a]&unseen):
                group.append(b)
                unseen.remove(b)
        if len(group)<8 or any(len(edges[i])!=2 for i in group):
            continue
        ring=[seed,min(edges[seed])]
        while len(ring)<len(group):
            ring.append(next(iter(edges[ring[-1]]-{ring[-2]})))
        p=v[ring,:2]
        turns=np.diff(np.vstack((p,p[0],p[1])),axis=0)
        if np.min(np.sum(turns[:-1]*turns[1:],axis=1))<0:continue
        xy=p-p.mean(0)
        out=np.linalg.lstsq(np.c_[xy*2,np.ones(len(p))],np.sum(xy**2,axis=1),rcond=None)[0]
        center=p.mean(0)+out[:2]
        r=np.linalg.norm(p-center,axis=1)
        if np.ptp(r)>eps*2:
            continue
        d=p-center
        if (d[0,0]*d[1,1]-d[0,1]*d[1,0])<0:
            ring=ring[:1]+ring[:0:-1]
        yield dict(center=center.tolist(),radius=float(r.mean()),z=float(v[seed,2]),loop=ring)



def sections(v,f):
    return [{'center':row['center'],'station':row['z'],'radius':row['radius'],'contour':row['loop']}
            for row in circles(v,f)]
