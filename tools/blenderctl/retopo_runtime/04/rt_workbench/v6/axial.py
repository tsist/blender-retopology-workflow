"""Adjacent cylindrical sections share the ray direction, not just a budget."""
from ..v5 import reserve as prior
from ..v4 import rad_fit
from ..regrid import bands as b
import numpy as np

def _supports(runs):
    # The same unknown at both ends implies a true axial generator.
    for i, run in enumerate(runs):
        for j, (a, c) in enumerate(zip(run['nodes'], run['nodes'][1:])):
            if not np.array_equal(a,c):
                continue
            bottom, top = sorted(r['z'] for r in run['rows'][j:j+2])
            src = next(p for k, t, p in run['samples'] if k==j and not t)
            yield i, bottom, top, a, src

def _dual(X, outer, inner):
    # Couple exact source profiles to trial profiles at all angular knots
    # from all four sections. Include derivatives of moving breakpoints.
    n=len(X)
    terms=[]
    for sign, (_,lo,hi,idx,source) in ((1,outer),(-1,inner)):
        idx=idx[np.argsort(b.angle(X[idx]))]
        terms.append((sign,idx,source))
    ray=np.concatenate([b.angle(X[ids]) for _,ids,_ in terms]+[b.angle(s) for _,_,s in terms])
    ordered=np.sort(ray)
    ray=np.r_[ray,(ordered+np.diff(np.r_[ordered,ordered[0]+b.TAU])*.5)%b.TAU]
    u=b.vector(ray)
    J=np.zeros((len(ray),2*n))
    err=np.zeros(len(ray))
    drag=np.zeros(len(ray))
    ii=np.arange(len(ray))
    for sign,ids,source in terms:
        radial,slope,r,l,s,edge,den=b._intersections(X[ids],ray)
        ref,ds,*_=b._intersections(source,ray)
        err+=sign*(radial-ref)
        drag+=sign*(slope-ds)
        for tip,alpha in [(l,1-s),(r,s)]:
            node=ids[tip]
            unit=b.vector(b.angle(X[node]))
            J[ii,node]+=sign*alpha*b.cross(unit,edge)/den
            J[ii,node+n]-=sign*alpha*rad_fit.DRIFT*np.sum(X[node]*edge,axis=1)/den
    moved=np.concatenate([ids for _,ids,_ in terms])
    J[ii[:len(moved)],moved+n]+=drag[:len(moved)]*rad_fit.DRIFT
    return J,err

def _matrix(X,runs,ctr,rows,grid,ledger=None):
    M,z,wall=prior._matrix(X,runs,ctr,rows,grid)
    rails=list(_supports(runs))
    mats=[M]
    vals=[z]
    pins=np.concatenate([run['pins'] for run in runs])
    # A land changes which of the outer walls bounds the interior.
    # Sweep axial events before deciding which rails are adjacent.
    events=sorted(set(v for r in rails for v in r[1:3]))
    links=set()
    for lo,hi in zip(events,events[1:]):
        occupied=[j for j,r in enumerate(rails) if r[1]<=(lo+hi)*.5<=r[2]]
        links.update(zip(occupied,occupied[1:]))
    for i,k in sorted(links):
        l,h=rails[i],rails[k]
        if min(l[2],h[2])-max(l[1],h[1])<=.0001: continue
        J,e=_dual(X,l,h)
        J[:,np.r_[pins,pins+len(X)]]=0.
        active=abs(e)>.0048
        if ledger is not None:
            ledger['parallel_links']+=1
            ledger['parallel_active']+=int(active.sum())
        mats.append(1.08*J[active])
        vals.append(1.08*e[active])
    return np.vstack(mats),np.concatenate(vals),wall
