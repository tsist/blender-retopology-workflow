"""Guarded recovery of discontinuous cylindrical edits."""
import numpy as np
from ..v6.motion import _islands,_orient
from ..v7.precision import _file

def step(p,d):
    y=(p+d).astype('f')
    a=np.stack([y,np.nextafter(y,np.float32(np.inf)),np.nextafter(y,np.float32(-np.inf))]).astype(float)
    cost=np.maximum(abs(a-p-d),abs(_file(a)-_file(p)-d))
    t=np.take_along_axis(a,np.argmin(cost,axis=0)[None],0)[0]
    return np.where(abs(d)<1.e-8,p,t)

def refine(p,x,q,r,f,ids,w,current):
    result=current.copy()
    d=x-p
    active=np.any(d!=0,1)
    keys=_islands(q,active)
    info=[]
    for root in np.unique(keys[active]):
        selected=(keys==root)&active
        if selected.sum()<10:continue
        u=d[selected]
        _,s,v=np.linalg.svd(u,full_matrices=False)
        if s[1]<.35*s[0] or s[2]>.002*s[1]:continue
        length=np.linalg.norm(u,axis=1)
        amplitude=length.mean()
        if amplitude<.00010 or np.ptp(length)>.0004*amplitude:continue
        plane=v[:2]
        pencil=(u@plane.T)[:,::-1]*[1.,-1.]
        origin=p[selected].mean(0)
        dist=(p[selected]-origin)@plane.T
        center=origin+np.linalg.lstsq(pencil,(pencil*dist).sum(1),rcond=None)[0]@plane
        def offset(points):
            arm=((points-center)@plane.T)@plane
            return arm*(amplitude/np.maximum(1.e-10,np.linalg.norm(arm,axis=1)))[:,None]
        sign=np.sign((offset(p[selected])*u).sum())
        residual=float(abs(sign*offset(p[selected])-u).max())
        if residual>max(1.6e-5,.0003*amplitude):continue
        weights=(w*selected[ids]).sum(1)
        inside=weights>.98
        other=(w*(active&~selected)[ids]).sum(1)
        if (not inside.any() or ((weights>.01)&(~inside)).any() or
                (other[inside]>1e-7).any()):continue
        radial=np.linalg.norm((r[inside]-center)@plane.T,axis=1)
        if radial.min()<=1.01*amplitude:continue
        if np.any(((current[inside]-r[inside])*offset(r[inside])).sum(1)*sign<=0):continue
        y=result.copy()
        y[inside]=step(r[inside],sign*offset(r[inside]))
        if not _orient(r,y,f):continue
        info.append(dict(count=int(inside.sum()),n=int(len(u)),amplitude=amplitude,residual=residual))
        result=y
    return result,info


def deform(x,y,q,rest,tri,ids,weights):
    from ..v7 import motion
    result,info=motion.deform(x,y,q,rest,tri,ids,weights)
    if info.get('kind') not in ('support','islands') or info.get('fallback'):
        return result,info
    if np.array_equal(x,y):return result,info
    try:
        candidate,records=refine(x,y,q,rest,tri,ids,weights,result)
        if records:
            from ..regrid import intersect
            if (not intersect.audit(candidate,tri)['hits'] and
                    not intersect.audit(_file(candidate),tri)['hits']):
                return candidate,dict(info,cylinders=records)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        info=dict(info,cylinder_error=str(exc)[:160])
    return result,info
