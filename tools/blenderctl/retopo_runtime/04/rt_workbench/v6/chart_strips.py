"""Source-consistent strip subdivision. Solve one integer per simple closed strip.
Every inserted knot is shared by two quads and becomes regular. A strip
is refused in full when it crosses itself or lacks a single-face support.
"""
import numpy as np
from ..regrid.construct import quality
from ..game.planar import _axes

def _links(q):
    rows=q.tolist()
    pair={}
    for i,row in enumerate(rows):
        for j,a in enumerate(row):pair[a,row[(j+1)%4]]=i,j
    seen=set()
    for i in range(len(rows)):
        for j in range(2):
            if (i,j) in seen:continue
            start=i,j
            strip=[]
            a,b=i,j
            while (a,b%2) not in seen:
                seen.add((a,b%2))
                strip.append((a,b))
                a,b=pair[rows[a][(b+3)%4],rows[a][(b+2)%4]]
            if (a,b)==start and len({f for f,_ in strip})==len(strip):
                yield strip

def _materialize(p,q,cycle,n):
    k,z=map(np.array,zip(*cycle))
    ring=q[k[:,None],(z[:,None]+np.arange(4))%4]
    t=np.arange(1,n)/n
    pts=p[ring[:,0],None]+(p[ring[:,1]]-p[ring[:,0]])[:,None,:]*t[None,:,None]
    pts=pts.reshape(-1,3).astype('f').astype(float)
    seq=np.column_stack((ring[:,0],len(p)+np.arange(len(pts)).reshape(len(k),n-1),ring[:,1]))
    flips=np.roll(seq,-1,axis=0)
    faces=np.stack((seq[:,:-1],seq[:,1:],flips[:,1:],flips[:,:-1]),axis=2)
    return pts,faces.reshape(-1,4)

def quote(p,q,budget):
    a,b=quality(p,q)
    if not (b>20.).any():return p,q,dict(strips=0)
    x=p[q]
    err=np.abs(((x-x[:,:1])*_axes(p,q)[:,None,:]).sum(2)).max(1)
    e=np.linalg.norm(x-np.roll(x,-1,1),axis=2)
    extreme=(a.min(1)<3.)|(a.max(1)>177.)
    offers=[]
    for strip in _links(q):
        if len(strip)>budget or len(strip)<3:continue
        k,j=map(np.array,zip(*strip))
        if err[k].max()>.00004 or extreme[k].any() or b[k].max()<=20.:continue
        old=int((b[k]>20.).sum())
        cut=e[k[:,None],(j[:,None]+np.arange(4))%4]
        best=None
        for n in range(2,min(24,budget//len(k)+1)+1):
            width=cut/np.array([n,1,n,1])
            rat=width.max(1)/width.min(1)
            delta=old-int((rat>19.97).sum())*n
            if delta<=0 or rat.max()>b[k].max():continue
            if delta*5<len(k)*(n-1) and int((b>20).sum())-delta>10 and old<6:continue
            score=delta/(len(k)*(n-1))
            if best is None or score>best[0]:best=score,n
        if best:offers.append((-best[0],best[1],strip))
    keep=np.ones(len(q),bool)
    add=[]
    append=[]
    used=0
    for _,n,cycle in sorted(offers):
        k=np.array([f for f,j in cycle])
        need=len(k)*(n-1)
        if not keep[k].all() or need+used>budget:continue
        pts,quads=_materialize(p,q,cycle,n)
        alpha,ratio=quality(np.vstack((p,pts)),quads)
        if alpha.min()<3.05 or alpha.max()>176.95 or (ratio>20.).sum()>=(b[k]>20.).sum():continue
        if ratio.max()>b[k].max():continue
        keep[k]=False
        append.append(pts)
        quads[quads>=len(p)]+=used
        add.append(quads)
        used+=need
    log=dict(strips=len(add),extra=used,budget=budget)
    if not used:return p,q,log
    return np.vstack([p,*append]),np.vstack([q[keep],*add]),log
