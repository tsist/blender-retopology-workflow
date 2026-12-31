"""Refine the sparse violating stencils against the original surface.

The same unknown occurs in each incident chart, both diagonals, and the
bilinear centre. A Jacobi update could let one constraint eat its neighbour.
Use serial projections instead, followed by an independent turn test.
"""
import numpy as np
from ..regrid import construct,distance


def _norm(x):
    return np.linalg.norm(x,axis=-1)


def _closest(tri,x):
    """Closest support point and barycentric weights on each triangle."""
    a,b,c=tri.transpose(1,0,2)
    u=b-a;w=c-a
    n=np.cross(u,w)
    denom=np.maximum(1.e-26,(n*n).sum(1))
    s=(np.cross(x-a,w)*n).sum(1)/denom
    t=(np.cross(u,x-a)*n).sum(1)/denom
    weights=np.column_stack((1.-s-t,s,t))
    good=weights.min(1)>=0.
    if not good.all():
        ix=np.flatnonzero(~good)
        start=tri[ix];e=np.roll(start,-1,axis=1)-start
        r=((x[ix,None]-start)*e).sum(2)/np.maximum((e*e).sum(2),1.e-24)
        r=np.clip(r,0.,1.)
        k=_norm(x[ix,None]-start-e*r[...,None]).argmin(1)
        g=r[np.arange(len(ix)),k]
        weights[ix]=0.
        weights[ix,k]=1.-g;weights[ix,(k+1)%3]=g
    return np.einsum('ij,ijk->ik',weights,tri),weights


def _samples(p,q):
    keys=np.vstack((q,q,q))
    weights=np.repeat([[.5,0.,.5,0.],[0.,.5,0.,.5],[.25]*4],len(q),axis=0)
    return keys,weights


def _stencils(v,t,p,q,limit,idx):
    keys,w=_samples(p,q)
    x=np.einsum('ij,ijk->ik',w,p[keys])
    point=np.vstack((p,x))
    d,ids=idx.nearest(point)
    active=np.flatnonzero(d>limit)
    if len(active):
        near=point[active]
        target,_=_closest(v[t[ids[active]]],near)
        for i,anchor in zip(active,target):
            if i<len(p):yield np.array([i]),np.array([1.]),anchor
            else:yield keys[i-len(p)],w[i-len(p)],anchor
    # Reverse original vertices and original edge midpoints probe the
    # opposing piecewise-linear interpolants separately.
    edges=np.stack([t,np.roll(t,1,1)],axis=2).reshape(-1,2)
    edges=edges[edges[:,0]<edges[:,1]]
    ref=np.vstack((v,v[edges].mean(1),v[t].mean(1)))
    for phase in (0,1):
        tri=np.roll(q,phase,1)[:,[0,1,2,0,2,3]].reshape(-1,3)
        d,ids=distance.TriangleIndex(p,tri).nearest(ref)
        bad=np.flatnonzero(d>limit)
        if not len(bad):continue
        active=tri[ids[bad]]
        _,weights=_closest(p[active],ref[bad])
        for i,g,anchor in zip(active,weights,ref[bad]):yield i,g,anchor


def _quality(x,q):
    angles,ratio=construct.quality(x,q)
    return np.minimum(angles.min(1),180.-angles.max(1)),ratio


def fit(v,t,p,q,trust=.0045,limit=.00875):
    index=distance.TriangleIndex(v,t)
    offers=list(_stencils(v,t,p,q,limit,index))
    if not offers:return p,dict(probes=0,shift=0.)
    touched=np.unique(np.concatenate([i for i,_,_ in offers]))
    sub=q[np.isin(q,touched).any(1)]
    x=p.copy()
    initial=_norm(np.array([u@p[i]-a for i,u,a in offers]))
    # Protect thin linked islands from being pulled through their boundary.
    cap=np.full(len(p),trust)
    edge=np.roll(sub,1,axis=1)
    np.minimum.at(cap,sub.ravel(),.16*_norm(p[sub]-p[edge]).ravel())
    np.minimum.at(cap,edge.ravel(),.16*_norm(p[sub]-p[edge]).ravel())
    margin,ratio=_quality(p,sub)
    for _ in range(14):
        for i,w,z in offers:
            r=z-w@x[i]
            size=float(np.sqrt(r@r))
            if size>limit:
                x[i]+=(1.-limit/size)*(w/(w@w))[:,None]*r
                step=x[i]-p[i]
                x[i]=p[i]+step*np.minimum(1.,cap[i]/np.maximum(_norm(step),1.e-15))[:,None]
        # Line search per vertex star. Shared vertices are adjusted en bloc.
        for _ in range(8):
            m,r=_quality(x.astype('f').astype(float),sub)
            invalid=(m<np.minimum(2.95,margin*.60))|(r>np.maximum(20.,ratio*1.09))
            if not invalid.any():break
            ids=np.unique(sub[invalid])
            x[ids]=.5*(x[ids]+p[ids])
    x=x.astype('f').astype(float)
    m,_=_quality(x,sub)
    if m.min()<=0:x=p
    final=_norm(np.array([u@x[i]-a for i,u,a in offers]))
    return x,dict(probes=len(offers),shift=float(_norm(x-p).max()),
                  before=float(initial.max()),after=float(final.max()),
                  old_out=int((initial>.01).sum()),new_out=int((final>.01).sum()))
