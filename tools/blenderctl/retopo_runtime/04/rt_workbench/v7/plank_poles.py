"""Joint valence exchange across polygonal cavities with identical support."""
import numpy as np

from ..regrid.construct import quality
from ..game.planar import _axes
from ..v6.plane_graph import _charts

def _patterns(i,j):
    if j-i==1:
        yield []
        return
    for k in range(i+1,j-1,2):
        for l in range(k+1,j,2):
            for left in _patterns(i,k):
                for mid in _patterns(k,l):
                    for right in _patterns(l,j):yield [[i,k,l,j]]+left+mid+right

def _patches(g,sz,perimeter,d,lock):
    rows=g.tolist()
    pair={(a,b):i for i,r in enumerate(rows) for a,b in zip(r,r[1:]+r[:1])}
    adj={i:{pair[b,a] for a,b in zip(r,r[1:]+r[:1]) if (b,a) in pair} for i,r in enumerate(rows)}
    active={frozenset([i]) for i,r in enumerate(rows) if any(d[u]>4 for u in r)}
    for _ in range(sz-1):
        active={group|{j} for group in active for i in group for j in adj[i] if j not in group}
    for row in sorted(tuple(sorted(group)) for group in active):
        ring=perimeter([rows[i] for i in row])
        if not ring or len(ring)!=2*sz+2 or lock[ring].any():continue
        yield row,ring

def rebalance(p,q,rings,perimeter):
    d=np.bincount(q.ravel(),minlength=len(p))
    lock=np.zeros(len(p),bool)
    if rings:lock[np.concatenate(rings)]=True
    q=q.copy()
    for sz in (3,4,5):
        options=[]
        patt=np.array(list(_patterns(0,2*sz+1)))
        val=np.array([np.bincount(tile.ravel()) for tile in patt])
        for ids,n in _charts(p,q):
            if len(ids)>300:continue
            group=list(_patches(q[ids],sz,perimeter,d,lock))
            if not group:continue
            indices,rim=map(np.array,zip(*group))
            cells=ids[indices]
            inside=(q[cells].reshape(len(cells),-1,1)==rim[:,None,:]).sum(1)
            orig=d[rim]
            cand=orig[:,None,:]-inside[:,None,:]+val
            delta=(orig!=4).sum(1)[:,None]-(cand!=4).sum(2)
            gain=((orig-4)**2).sum(1)[:,None]-((cand-4)**2).sum(2)
            i,j=np.where((delta>0)&(gain>=0)&(cand.min(2)>=3)&(cand.max(2)<=7))
            if not len(i):continue
            faces=rim[i[:,None,None],patt[j]]
            g=faces.reshape(-1,4)
            a,r=quality(p,g)
            margin=np.minimum(a,180.-a).reshape(len(i),-1).min(1)
            ratio=r.reshape(len(i),-1).max(1)
            mask=(margin>5.)&(ratio<17.)&((_axes(p,g)@n).reshape(len(i),-1).min(1)>.9999999)
            for k in np.flatnonzero(mask):
                row=i[k];u=j[k]
                score=delta[row,u]+.17*gain[row,u]+.02*margin[k]-.05*ratio[k]
                options.append((score,cells[row],rim[row],faces[k],cand[row,u]))
        used=set()
        for score,idx,rim,faces,deg in sorted(options,key=lambda o:-o[0]):
            if used.intersection(rim):continue
            used.update(rim)
            q[idx]=faces;d[rim]=deg
    return q
