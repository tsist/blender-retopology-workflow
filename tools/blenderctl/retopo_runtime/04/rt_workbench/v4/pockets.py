"""Costed retriangulation-free surgery of connected fans and shared ridges.

Cut along true folds inside an affected disk. Remove a pair of redundant
stations on a common straight interface *only* if both sides can be retiled.
Optimize each subpolygon by an interval DP; the number and order of
diagonals are unconstrained. Charge changes of valence on the merged graph.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import numpy as np
from ..game.planar import _cost
from .rewrite import _constants,_valence

def _outline(rows):
    border=set()
    for t in rows:
        for a,b in zip(t,t[1:]+t[:1]):
            if (b,a) in border:border.remove((b,a))
            else:border.add((a,b))
    link=dict(border)
    if not link or len(link)!=len(border):return
    a=min(link)
    ring=[]
    while a in link:
        ring.append(a);a=link.pop(a)
    if link or ring[0]!=a:return
    return ring

@lru_cache(None)
def _diagonals(n):
    return np.array([idx for idx in combinations(range(n),4)
                        if all((b-a)%2 for a,b in zip(idx,idx[1:]))],int)

def _tile(p,loop,n,d):
    N=len(loop)
    if N<4 or N%2 or N>18:return
    q=_diagonals(N)
    G=np.asarray(loop)
    cost=_cost(p[G[q]],n)
    # Prefer connections to vertices that are currently short of four.
    cost+=np.maximum(0,d[G[q]]-4).sum(1)*.28
    options=defaultdict(list)
    for t,v in zip(q[cost<1.e8].tolist(),cost[cost<1.e8]):
        i,j,k,l=t;options[i,l].append((j,k,float(v)))
    @lru_cache(None)
    def best(i,l):
        if l-i==1:return 0.,()
        answer=1.e16,()
        for j,k,c in options[i,l]:
            cost1,a=best(i,j)
            if cost1>=answer[0]:continue
            cost2,b=best(j,k)
            if cost1+cost2>=answer[0]:continue
            cost3,f=best(k,l)
            total=c+cost1+cost2+cost3
            if total<answer[0]:answer=total,a+b+f+((loop[i],loop[j],loop[k],loop[l]),)
        return answer
    _,out=best(0,N-1)
    if len(out)*2==N-2:return list(out)

def _suggest(p,q,guards,cap):
    table=q.tolist()
    stars=defaultdict(set)
    edges=defaultdict(set)
    d=np.bincount(q.ravel(),minlength=len(p))
    for i,row in enumerate(table):
        for k,a in enumerate(row):
            stars[a].add(i)
            edges[min(a,row[k-1]),max(a,row[k-1])].add(i)
    axis,_,free=_constants(p,q,stars)
    oldcost=_cost(p[q],axis)
    gains=[]
    m=4.1 if len(q)>cap else 2.3
    for (a,b),pair in edges.items():
        if a in guards or b in guards or min(free[a],free[b])==0:continue
        ids=sorted(stars[a]|stars[b])
        if len(ids)>10:continue
        change=free[a]==free[b]==1
        if change:
            u,w=sorted(pair)
            if abs(axis[u]@axis[w])>.999999:continue
            sides=[[i for i in ids if axis[i]@axis[f]>.999999995] for f in (u,w)]
            if sum(map(len,sides))!=len(ids):continue
        elif free[a]==free[b]==2:
            sides=[ids]
        else:continue
        cells=[]
        before=Counter(z for i in ids for z in table[i])
        if guards.intersection(before):continue
        for side in sides:
            n=axis[side[0]]
            if np.max(abs((p[q[side]]-p[a])@n))>2.9e-5:break
            r=_outline([table[i] for i in side])
            if not r:break
            if change:
                if not {a,b}<=set(r):break
                r=[v for v in r if v!=a and v!=b]
            out=_tile(p,r,n,d)
            if not out:break
            cells.extend(out)
        else:
            delta=len(ids)-len(cells)
            if delta<2:continue
            after=Counter(z for row in cells for z in row)
            remove=set(before)-set(after)
            if set((a,b))-remove or len(remove)!=delta:continue
            if any(len(stars[i])!=before[i] or (free[i]!=2 and i not in (a,b)) for i in remove):continue
            dv=np.array([d[z]+after[z]-before[z] for z in after])
            if dv.min()<3 or dv.max()>max(8,max(d[list(before)])):continue
            if any(edges.get((min(x,y),max(x,y)),set())-set(ids) and
                not any(x in table[i] and y in table[i] for i in ids)
                for row in cells for x,y in zip(row,row[1:]+row[:1])):continue
            # Price both sides together; for a fold their normals differ.
            X=p[np.array(cells)]
            normal=np.cross(X[:,2]-X[:,0],X[:,3]-X[:,1])
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-18)
            gain=oldcost[ids].sum()-_cost(X,normal).sum()+m*delta
            gain+=_valence(d[list(before)]).sum()-_valence(dv).sum()
            if gain>.0001:gains.append((float(gain),ids,cells,set(before),change))
    return gains

def solve(p,q,rings,cap,steps=3):
    lock={k for row in rings for k in row}
    stats=Counter()
    for j in range(steps):
        bids=_suggest(p,q,lock,cap)
        if not bids:break
        alive=np.ones(len(q),bool);busy=set()
        for _,ids,cells,box,change in sorted(bids,key=lambda x:-x[0]):
            if box&busy:continue
            busy.update(box)
            q[ids[:len(cells)]]=cells
            alive[ids[len(cells):]]=False
            stats['ridge' if change else 'interior']+=1
            stats['drop']+=len(ids)-len(cells)
        q=q[alive]
    return q,dict(stats)
