"""Joint domain constructor. Dissolve planar interiors before committing seams.

A dual edge references a specific geometric edge, even when the same two
charts share several chains. The shortest parity routes pass across free
planar fields instead of splitting all of their original triangular fans.
"""
from heapq import heappop,heappush
from collections import defaultdict
import numpy as np
from .intake import graph
from ..regrid import paving
from ..regrid.regions import perimeter
from ..regrid.source import shell,need
from ..regrid.construct import quality


def _domains(v,f,tol):
    from .pair import _pairs
    _,_,ranges=graph(v,f)
    taken=set()
    groups=[]
    for ids in ranges:
        if len(ids)<3:continue
        x=v[np.unique(f[ids])]
        o=x.mean(0)
        n=np.linalg.svd(x-o,full_matrices=False)[2][-1]
        if abs((x-o)@n).max()>min(tol*.2,2.5e-5):continue
        try:rings=perimeter(f[ids].tolist())
        except ValueError:continue
        if not rings or sum(map(len,rings))>260:continue
        # Prevent a surface with a handle from becoming a flat disk.
        if 2*len(x)-sum(map(len,rings))-len(ids)!=2*(2-len(rings)):continue
        groups.append(rings)
        taken.update(ids)
    planar=len(groups)
    a,b,quads,cost=_pairs(v,f,tol)
    for j in np.argsort(cost,kind='stable'):
        if a[j] in taken or b[j] in taken:continue
        groups.append([quads[j].tolist()])
        taken.update((a[j],b[j]))
    paired=len(groups)-planar
    groups.extend([f[i].tolist()] for i in range(len(f)) if i not in taken)
    return groups,planar,paired


def _balance(groups,planar):
    opposite={(a,b):i for i,g in enumerate(groups) for ring in g
              for a,b in zip(ring,ring[1:]+ring[:1])}
    shape=[sum(map(len,g)) for g in groups]
    edges=[[] for g in groups]
    split=set()
    odd={i for i,n in enumerate(shape) if n%2}
    for (a,b),i in opposite.items():
        if a>b:continue
        j=opposite[b,a]
        u=(a,b)
        edges[i].append((j,u));edges[j].append((i,u))
        if min(shape[i],shape[j])==3:
            split.add(u)
            odd.symmetric_difference_update((i,j))
    initial=len(odd)
    for start in sorted(odd):
        if start not in odd:continue
        todo=[(0,start)];prev={start:None};cost={start:0}
        while todo:
            d,i=heappop(todo)
            if d!=cost[i]:continue
            if i!=start and i in odd:
                odd.remove(start);odd.remove(i)
                while i!=start:
                    i,u=prev[i]
                    split.symmetric_difference_update([u])
                break
            for j,u in edges[i]:
                fee=100 if shape[j]==3 else (1 if j<planar else 3)
                if cost.get(j,1e30)>d+fee:
                    cost[j]=d+fee
                    prev[j]=i,u
                    heappush(todo,(d+fee,j))
        else:raise ValueError('no legal parity path')
    return split,initial


def _field(points,rings):
    raw=[np.array([points[i] for i in r]) for r in rings]
    n=sum((np.cross(x-x[0],np.roll(x,-1,0)-x[0]).sum(0) for x in raw))
    n/=np.linalg.norm(n)
    a=np.cross(n,np.eye(3)[abs(n).argmin()]);a/=np.linalg.norm(a)
    basis=np.stack((a,np.cross(n,a)),axis=1)
    o=raw[0][0]
    xy=[(x-o)@basis for x in raw]
    order=sorted(range(len(xy)),key=lambda i:-paving._cross(xy[i],np.roll(xy[i],-1,0)).sum())
    p,q=paving.pave([xy[i] for i in order])
    ids=sum([rings[i] for i in order],[])
    extra=p[len(ids):]@basis.T+o
    ids.extend(range(len(points),len(points)+len(extra)))
    points.extend(extra)
    return np.array(ids)[q].tolist(),len(extra)


def rebuild(v,f,tol):
    groups,planar,paired=_domains(v,f,tol)
    split,odd=_balance(groups,planar)
    points=list(v)
    mid={u:len(points)+i for i,u in enumerate(sorted(split))}
    points.extend((v[a]+v[b])*.5 for a,b in mid)
    quads=[]
    floor=extra=singles=0
    for i,g in enumerate(groups):
        rings=[]
        for loop in g:
            r=[]
            for a,b in zip(loop,loop[1:]+loop[:1]):
                r.append(a)
                x=mid.get((min(a,b),max(a,b)))
                if x is not None:r.append(x)
            rings.append(r)
        r=rings[0]
        if i<planar:
            need(sum(map(len,rings))<=300,'domain exceeds safe fill size')
            cells,charge=_field(points,rings)
            extra+=charge
            floor+=len(cells)-charge
            quads.extend(cells)
        elif len(r)==4 and len(g[0])==4:
            quads.append(r)
        elif len(r)==2*len(g[0]):
            c=len(points)
            points.append(v[g[0]].mean(0))
            for j in range(0,len(r),2):
                quads.append([r[j],r[j+1],c,r[j-1]])
        elif len(r)==6:
            # Opposing cuts span the whole band. Adjacent cuts share a hub.
            ids=[j for j,x in enumerate(r) if x>=len(v)]
            a,b=ids
            r=r[a:]+r[:a]
            if b-a==3:
                quads.extend([r[:4],r[3:]+[r[0]]])
            else:
                if b-a!=2:r=r[4:]+r[:4]
                c=len(points)
                points.append(np.mean([points[x] for x in r[::2]],axis=0))
                quads.extend([[r[j],r[j+1],r[(j+2)%6],c] for j in (0,2,4)])
        else:
            singles+=1
            cells,_=_field(points,rings)
            quads.extend(cells)
    used,idx=np.unique(np.asarray(quads).ravel(),return_inverse=True)
    p=np.asarray(points)[used].astype('f').astype(float)
    q=idx.reshape(-1,4)
    stats=shell(p,q)
    need(quality(p,q)[0].min()>0,'invalid chart corners')
    return p,q,dict(method='domain',stats=stats,fields=planar,pairs=paired,
       raw_singles=len(groups)-planar-paired,odd=odd,seam_points=len(mid),
       field_floor=floor,field_interiors=extra,split_single=singles,
       field_discarded=len(points)-len(p),other_interiors=len(points)-len(v)-len(mid)-extra)
