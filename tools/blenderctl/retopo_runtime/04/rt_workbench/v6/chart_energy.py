"""Feature-constrained local Dirichlet steps with a signed-angle barrier.

The subspace belongs to the complete star, not one sheet at a time.
Evaluate candidates at float32 and change independent stars only. Avoid
sliding across almost-flat creases by limiting the full incident slab.
"""
import numpy as np
from ..v4.rewrite import _constants

def _dot(x,y):
    return np.einsum('...i,...i->...',x,y)

def _measure(x,n):
    e=np.roll(x,-1,-2)-x
    area=_dot(np.cross(e,np.roll(e,-1,-2)),n[...,None,:])
    length=np.maximum(np.linalg.norm(e,axis=-1),1.e-13)
    sine=area/(length*np.roll(length,-1,-1))
    bad=np.minimum(sine.min(-1),1.)
    ratio=length.max(-1)/length.min(-1)
    cost=.04*ratio+1./np.maximum(.001,bad)+1000.*(bad<.0524)+800.*(ratio>20.)
    return bad,ratio,cost

def _step(p,q,base,n,P,active,trust):
    # Simultaneous trial of one independent displacement per incident star.
    counts=np.bincount(q.ravel(),minlength=len(p))
    x=p[q]
    e=np.roll(x,-1,1)-x
    ratio=np.maximum(np.linalg.norm(e,axis=2),1.e-12)
    curr,aspect,cost=_measure(x,n)
    bad=active&((curr<.19)|(aspect>12.))
    if not bad.any():return 0
    target=np.zeros(len(p),bool)
    target[q[bad]]=True
    target&=(np.trace(P,axis1=1,axis2=2)>.5)
    cells=np.flatnonzero(target[q].any(1))
    if not len(cells):return 0
    d=np.zeros_like(p)
    np.add.at(d,q[cells],e[cells])
    d/=np.maximum(counts,1)[:,None]
    d=np.einsum('ijk,ik->ij',P,d)
    # For every near-violating corner accumulate the projected gradient of
    # the signed area clearance. Damped Jacobi proposals + per-star search
    # stop opposite demands from cancelling across an entire sheet.
    i,c=np.nonzero(bad[:,None]&(ratio*np.roll(ratio,-1,1)*.155>
                                 _dot(np.cross(e,np.roll(e,-1,1)),n[:,None,:])))
    ids=q[i[:,None],(c[:,None]+np.arange(3))%4]
    tri=p[ids]
    g=np.cross(n[i,None,:],np.roll(tri,1,1)-np.roll(tri,-1,1))
    g=np.einsum('ijkl,ijl->ijk',P[ids],g)
    gap=.18*ratio[i,c]*ratio[i,(c+1)%4]-_dot(np.cross(e[i,c],e[i,(c+1)%4]),n[i])
    delta=np.zeros_like(p)
    np.add.at(delta,ids,g*(gap/np.maximum(_dot(g,g).sum(1),1.e-20))[:,None,None])
    faces,slots=np.nonzero(target[q])
    v=q[faces,slots]
    order=np.argsort(v,kind='stable')
    v,faces,slots=v[order],faces[order],slots[order]
    start=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]])
    # Keep each changed face in its fixed support slab.
    score=np.add.reduceat(cost[faces],start)
    minsin=np.minimum.reduceat(curr[faces],start)
    worst=np.maximum.reduceat(aspect[faces],start)
    best=np.zeros_like(p)
    for vec in (d,delta,.35*d+.65*delta):
        for a in (.8,.28,.085):
            y=(p+a*vec).astype('f').astype(float)
            ids=v[start]
            z=x[faces].copy()
            z[np.arange(len(faces)),slots]=y[v]
            s,r,obj=_measure(z,n[faces])
            err=np.abs(_dot(y[v]-base[v],n[faces]))
            ok=(s>=np.minimum(.055,curr[faces]))&(r<=np.maximum(19.95,aspect[faces]))&(err<trust)
            value=np.add.reduceat(obj,start)
            use=(value+1.e-7<score)&np.logical_and.reduceat(ok,start)
            use&=np.maximum.reduceat(r,start)<=np.maximum(15.,worst)
            improved=ids[use]
            best[improved]=y[improved]-p[improved]
            score[use]=value[use]
    gains=np.add.reduceat(cost[faces],start)-score
    rank=np.zeros(len(p))
    rank[v[start]]=gains
    # One winner per star conflict; tie break using ordered index.
    wins=q[np.arange(len(q)),np.argmax(rank[q],1)]
    allow=rank>0
    allow[q[q!=wins[:,None]]]=False
    p[allow]+=best[allow]
    return int(allow.sum())

def relax(p,q,iterations=9):
    base=p.copy()
    p=p.copy()
    n,P,free=_constants(p,q,None)
    active=(free[q]>0).any(1)
    moves=[]
    for i in range(iterations):
        count=_step(p,q,base,n,P,active,.000008)
        moves.append(count)
        if not count:break
    return p,dict(moves=moves,sliding=int((free>0).sum()),peak_slide=float(np.linalg.norm(p-base,axis=1).max()))
