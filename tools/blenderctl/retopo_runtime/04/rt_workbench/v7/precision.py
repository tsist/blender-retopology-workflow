"""Choose a stable rest sample on the mm and m binary32 grids before binding.

No rest point is re-phased on commit. Replaying or restoring a previously
bound mesh must use those same bits, including negative zeros.
"""
import numpy as np

from ..v6.precision import align, _cos


def _file(p):
    return (p*.001).astype('f').astype(float)*1000.


def _unit(p,tri):
    a,b,c=p[tri].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    return n/np.maximum(1.e-30,np.linalg.norm(n,axis=1))[:,None]


def _phase(p):
    """Find the nearest host sample in the centre quarter of a file bin.

    For a stationary rest component with conversion error e, the exported
    motion is host motion + e_after - e. Centring e improves the two-sided
    worst case independently of the future displacement. Ignore fine grids.
    """
    step=abs(np.spacing((p*.001).astype('f')).astype(float))*1000.
    # A bin narrower than the admissible travel window still offers a
    # feasible file value. Do not perturb those fitted surfaces at rest.
    need=(step>2*2.e-5)&(abs(_file(p)-p)>.125*step)
    out=p.copy()
    if not need.any():
        return out
    x=p[need]
    h=np.abs(np.spacing(x.astype('f')).astype(float))
    best=x.copy()
    radius=np.full_like(x,np.inf)
    for i in range(1,34):
        if not np.isinf(radius).any():
            break
        for sign in (-1,1):
            a=(x+i*sign*h).astype('f').astype(float)
            dr=abs(a-x)
            use=(dr<radius)&(dr<=.001)&(abs(_file(a)-a)<=.125*step[need])
            best[use]=a[use]
            radius[use]=dr[use]
    out[need]=best
    return out


def prepare(points,tri):
    """Before first binding only. Preserve winding, normal and contact guards."""
    from ..regrid import intersect
    p=np.asarray(points,dtype='f').astype(float)
    tri=np.asarray(tri)
    out=_phase(p)
    log=dict(proposed=int(np.count_nonzero(out!=p)),changed=0,peak_mm=0.)
    if not log['proposed']:
        return p,log
    n=_unit(p,tri)
    # Restoring one end of a short edge can expose a different bad facet.
    # Recheck the entire fan. Give up instead of returning an unsafe result.
    for _ in range(12):
        bad=(_cos(out,tri)<=.999001)|((n*_unit(out,tri)).sum(1)<.999)
        if not bad.any():
            break
        ix=np.unique(tri[bad])
        if np.array_equal(p[ix],out[ix]):
            return p,dict(log,rejected='normal')
        out[ix]=p[ix]
    else:
        return p,dict(log,rejected='fan')
    file=_file(out)
    if (len(np.unique(file,axis=0))!=len(out) or intersect.audit(out,tri)['hits'] or
            intersect.audit(file,tri)['hits']):
        return p,dict(log,rejected='contact')
    log.update(changed=int(np.count_nonzero(out!=p)),peak_mm=float(np.linalg.norm(out-p,axis=1).max()))
    return out,log
