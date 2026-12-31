"""Jointly plan the grid at a junction of several support charts.

For each even-valence wheel select one of two phases. Alternate radii are
replaced by an interior rail node; the others cost nothing. The boundary
nodes on two neighboring charts coincide. On an open wheel, price a cross
with four fixed outer ports instead. No intermediate remeshed surface.
"""
from collections import defaultdict
import numpy as np
from ..regrid.construct import quality

def _edge(i,j):
    return min(i,j),max(i,j)

def _screen(v,arr,f=.5):
    # A transverse face spans a crease. Both diagonals are checked against
    # the two support planes via the skew gap on their projected crossing.
    a,c,b,d=v[arr].transpose(1,0,2)
    p=a+f*(c-a)
    r=a+f*(d-a)
    m=(a+b)*.5
    h=m-a
    u=r-p
    w=p-a
    normal=np.cross(h,u)
    length=np.linalg.norm(normal,axis=1)
    z=normal/np.maximum(length[:,None],1.e-18)
    cost=abs(np.sum(w*z,1))
    # Require a genuine quadrilateral, also in the other two sectors.
    cells=np.stack([np.stack(row,1) for row in ((a,p,m,r),(p,c,b,m),(m,b,d,r))],1)
    angles,ratio=quality(cells.reshape(-1,3),np.arange(len(arr)*12).reshape(-1,4))
    ok=(angles.min(1)>3.5)&(angles.max(1)<176.5)&(ratio<20.)
    return np.where(ok.reshape(-1,3).all(1),cost,np.inf)

def arrange(v,patches,owners,charts,limit):
    # Cyclic links about each source junction, using the original winding.
    links=defaultdict(dict)
    forbidden=set()
    for i,(n,rings) in enumerate(patches):
        if len(charts[i])==3:
            a,b,c=rings[0]
            links[a][b]=c,i
            links[b][c]=a,i
            links[c][a]=b,i
        else:forbidden.update(x for r in rings for x in r)
    cards=[]
    for b,link in links.items():
        for c,(a,i) in link.items():
            if a in link:
                d,j=link[a]
                cards.append((a,c,b,d,i,j))
    if not cards:return [],set(),set(),0,{}
    scores=_screen(v,np.array(cards)[:,:4])
    tight=_screen(v,np.array(cards)[:,:4],.17)
    table={(a,b):(float(e),row) for e,row in zip(scores,cards) for a,c,b,d in [row[:4]]}
    partial={(a,b):(float(e),row) for e,row in zip(tight,cards) for a,c,b,d in [row[:4]]}
    options=[]
    for b,link in links.items():
        if b in forbidden or len(link)%2 or len(link)<4:continue
        ring=[]
        u=min(link)
        while u in link and u not in ring:
            ring.append(u)
            u=link[u][0]
        if len(ring)!=len(link) or u!=ring[0]:continue
        for phase in [0,1]:
            group=[partial[a,b] for a in ring[phase::2]]
            e=max(x[0] for x in group)
            if e<=limit:options.append((-len(group),e,[x[1] for x in group]))
    plans=[]
    moved={}
    taken=set()
    dropped=set()
    for _,e,group in sorted(options):
        ids={k for row in group for k in row[4:]}
        if ids & taken:continue
        b=group[0][2]
        outer={_edge(a,c):a for a,c0,_,d,*rest in group for c in (c0,d)}
        if any(e in moved or any(len(charts[k])!=3 for k in owners[e]) for e in outer):continue
        for e,a in outer.items():
            moved[e]=.66*v[a]+.17*(v[e[0]]+v[e[1]])
        dropped.update(_edge(a,b) for a in links[b])
        taken.update(ids)
        for a,c,b,d,_,_ in group:
            keys=[a,_edge(a,c),c,b,d,_edge(d,a)]
            plans.append((keys,[(v[a]+v[b])*.5],np.array([[0,1,6,5],[1,2,3,6],[6,3,4,5]])))
    wheels=len(plans)
    for e,row in sorted(table.values()):
        if e>limit:break
        a,c,b,d,i,j=row
        if i in taken or j in taken or table[b,a][0]>limit:continue
        if any(u in moved for u in charts[i]+charts[j]):continue
        keys=[a,_edge(a,c),c,_edge(c,b),b,_edge(b,d),d,_edge(d,a)]
        # One internal four-way crossing, fixed cost 4, instead of two
        # poles plus a cut shared between them.
        plans.append((keys,[(v[a]+v[b])*.5],np.array([[0,1,8,7],[2,3,8,1],[4,5,8,3],[6,7,8,5]])))
        taken.update([i,j])
        dropped.add(_edge(a,b))
    return plans,taken,dropped,wheels,moved
