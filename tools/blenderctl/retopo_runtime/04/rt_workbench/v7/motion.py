"""Motion for a preconditioned rest mesh. Reuse V6 fits for identified fields."""
import numpy as np

from ..v6 import motion as _base


def _end(x,y,rest,ids,weights):
    """Detect a rigid end beyond a sparse, monotone axial taper.

    A closest-triangle foot at an end fillet can mix a rigid plateau with
    the adjacent moving strip. Require either global separation with
    monotone displacement or local support on a rigid two-control edge.
    """
    d=y-x
    active=np.any(d!=0,axis=1)
    if active.sum()<6 or active.all():
        return
    n=np.linalg.norm(d,axis=1)
    step=np.median(d[n>=.999*n.max()],axis=0)
    length=np.linalg.norm(step)
    if length<.99*n.max():
        return
    axis=step/length
    mag=d@axis
    if np.max(np.linalg.norm(d-mag[:,None]*axis,axis=1))>.001*length:
        return
    full=mag>=.999*length
    if full.sum()<3 or not (active&~full).any():
        return
    witness=(weights*full[ids]).sum(1)
    # A plateau may also be part of a bounded pocket. With no global
    # separation, extrapolate only at the plateau edge of a moving triangle
    # with two saturated controls and a dominant rigid contribution.
    local=(full[ids].sum(1)==2)&active[ids].all(1)&(witness>=.99)
    for direction in (axis,-axis):
        z=x@direction
        if z[active].min()<=z[~active].max() or z[full].min()<=z[~full].max():
            continue
        a=mag[np.argsort(z)]
        if np.min(a-np.maximum.accumulate(a))<-.003*length:
            continue
        rows=((rest@direction)>=z[full].min())&(witness>.5)
        if rows.any():
            return rows,step
    if local.any():
        return local,step


def _radial(rest,points,delta):
    """Balance both radial projections within a small tangential freedom.

    A coarse component can be individually optimal in each lattice while
    two-dimensional travel still fails. Vary only coordinates already in
    motion. Bound tangential drift and reject changes of sign or support.
    """
    from .precision import _file
    length=np.linalg.norm(delta,axis=1)
    direction=delta/np.maximum(1.e-30,length[:,None])
    def error(r,p,axis,step):
        a=abs(((p-r)*axis).sum(-1)-step)
        b=abs(((_file(p)-_file(r))*axis).sum(-1)-step)
        return np.maximum(a,b)
    # Avoid lateral compensation if the nearest host sample is already
    # accurate in both spaces. Tiny fitted components near a symmetry plane
    # carry no directional information at binary32 precision.
    def vector_error(p):
        return np.maximum(np.linalg.norm(p-rest-delta,axis=1),
                          np.linalg.norm(_file(p)-_file(rest)-delta,axis=1))
    nearest=(rest+delta).astype('f').astype(float)
    exact=vector_error(nearest)
    choose=(exact<1.8e-5)&(exact<vector_error(points))
    points=np.where(choose[:,None],nearest,points)
    points=np.where(abs(delta)<=1.e-6*length[:,None],rest,points)
    e=error(rest,points,direction,length)
    # Leave 10% of the stroke tolerance for inversion of the measured field
    # and the difference between radial projection and radius change.
    tolerance=.90*2.e-5
    rows=np.flatnonzero((e>tolerance)&((points!=rest).sum(1)>1))
    if not len(rows):
        return points,0
    out=points.copy()
    for start in range(0,len(rows),512):
        j=rows[start:start+512]
        r,p,n,d=[a[j,None] for a in (rest,points,direction,delta)]
        best=np.maximum(e[j]-tolerance,0)+.01*np.linalg.norm(p[:,0]-r[:,0]-d[:,0],axis=1)
        offsets=np.arange(-48,49)*5.e-6
        for axis in range(3):
            t=np.repeat(p,len(offsets),axis=1)
            t[:,:,axis]=(t[:,:,axis]+offsets).astype('f')
            ok=((t[:,:,axis]-r[:,:,axis])*(p[:,:,axis]-r[:,:,axis])>0)
            distance=np.linalg.norm(t-r-d,axis=2)
            # Select the nearest feasible sample instead of chasing zero
            # projection error at the expense of an unnecessary side step.
            cost=np.maximum(error(r,t,n,length[j,None])-tolerance,0)+.01*distance
            ok &= (_file(p[:,:,axis])!=_file(r[:,:,axis]))
            cost[~ok|(distance>.00025)]=np.inf
            col=cost.argmin(1)
            idx=np.arange(len(j))
            take=cost[idx,col]<best
            best[take]=cost[idx,col][take]
            out[j[take]]=t[idx,col][take]
    return out,int(np.any(out!=points,axis=1).sum())


def deform(x,y,q,rest,tri,ids,weights):
    out,log=_base.deform(x,y,q,rest,tri,ids,weights)
    x,y,rest,weights=[np.asarray(a,dtype=float) for a in (x,y,rest,weights)]
    tri,ids=np.asarray(tri),np.asarray(ids)
    if log['kind'] in ('radial','clipped','band'):
        field=_base._infer(x,y-x,np.asarray(q),rest)
        if field is not None:
            candidate,count=_radial(rest,out,field[0])
            if _base._orient(rest,candidate,tri):
                log.update(coupled=count,rounded=int(np.any(candidate!=out,axis=1).sum()))
                out=candidate
    if log['kind']!='support' or log.get('fallback'):
        return out,log
    end=_end(x,y,rest,ids,weights)
    if end is not None:
        rows,step=end
        candidate=out.copy()
        candidate[rows]=_base._round(rest[rows],np.broadcast_to(step,rest[rows].shape))
        if _base._orient(rest,candidate,tri):
            log.update(plateau=int(rows.sum()),adjusted=int(np.any(candidate!=out,axis=1).sum()))
            out=candidate
    return out,log
