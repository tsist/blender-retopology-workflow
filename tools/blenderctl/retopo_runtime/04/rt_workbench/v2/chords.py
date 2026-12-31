"""Source-normal wall probes. This screen is independent of circular profiles.

Sample triangle interiors, per triangle and per surface area. Take the next
opposed surface on the inner side, rejecting grazing source exits. The origin
is outside the interval so the near-end sign is never a classification test.
"""
import numpy as np


def _dot(a,b):
    return np.einsum('ij,ij->i',a,b)


def _planes(p,f):
    a,b,c=p[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    area=np.linalg.norm(n,axis=1)
    n/=np.maximum(area[:,None],1.e-20)
    u=np.cross(c-a,n)/np.maximum(area[:,None],1.e-20)
    w=np.cross(n,b-a)/np.maximum(area[:,None],1.e-20)
    return a,n,u,w,area


def _intersections(mesh,o,d,low,high):
    a,n,u,v,_=mesh
    den=np.einsum('ij,j->i',n,d)
    dist=_dot(n,a-o)/np.where(abs(den)>1.e-11,den,1.)
    idx=np.flatnonzero((abs(den)>1.e-11)&(dist>low)&(dist<high))
    x=o+dist[idx,None]*d-a[idx]
    b,c=_dot(x,u[idx]),_dot(x,v[idx])
    ids=idx[(b>=-1.e-9)&(c>=-1.e-9)&(b+c<=1.+1.e-9)]
    ids=ids[np.argsort(dist[ids])]
    if len(ids)>1:ids=ids[np.r_[True,np.diff(dist[ids])>1.e-7]]
    return dist[ids],den[ids]


def prepare(p,f,count=128):
    mesh=_planes(p,f)
    n,area=mesh[1],mesh[-1]
    span=float(np.linalg.norm(np.ptp(p,axis=0)))
    c=np.cumsum(area)
    step=(np.arange(count)+.5)/count
    ids=np.unique(np.r_[np.searchsorted(c,step*c[-1]),(len(f)*step).astype(int)])
    rows=[]
    for i in ids:
        d=-n[i]
        o=p[f[i]].mean(0)-d*span
        t,sign=_intersections(mesh,o,d,span-.05,2.01*span)
        loc=int(np.argmin(abs(t-span))) if len(t) else -1
        if loc<0 or abs(t[loc]-span)>1.e-6 or loc+1>=len(t):continue
        if sign[loc]>=-.99 or sign[loc+1]<.7 or t[loc+1]-t[loc]<.04:continue
        rows.append((o,d,t[loc:loc+2],int(i)))
    return rows


def check(rows,p,f):
    mesh=_planes(p,f)
    bad=miss=0
    peak=0.
    worst=None
    for o,d,ref,i in rows:
        t,sign=_intersections(mesh,o,d,ref[0]-.05,ref[1]+.05)
        loc=int(np.argmin(abs(t-ref[0]))) if len(t) else -1
        if loc<0 or loc+1>=len(t) or sign[loc]>=0 or sign[loc+1]<=0:
            miss+=1
            continue
        actual=t[loc:loc+2]
        residual=actual-ref
        error=float(max(np.abs(residual).max(),abs(residual[1]-residual[0])))
        if error>.01:bad+=1
        if error>peak:
            peak=error
            worst=dict(source_triangle=i,start_mm=(o+d*ref[0]).tolist(),direction=d.tolist(),
                       original_mm=float(ref[1]-ref[0]),measured_mm=float(actual[1]-actual[0]))
    return dict(samples=len(rows),unmatched=miss,over=bad,peak_mm=peak if len(rows)>miss else None,
                worst=worst,within=bool(len(rows)>0 and miss==bad==0))
