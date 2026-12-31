"""Repair a rounded moving facet, preserving exact rest components.

Blender stores float32 millimetres, the file stores float32 metres. Changing
one rounding choice may improve or worsen the match on the *whole* fan.
Only adjacent representable moving coordinates are eligible.
"""
import numpy as np

def _cos(p,t):
    def normals(a):
        x,y,z=a[t].transpose(1,0,2)
        n=np.cross(y-x,z-x)
        return n/np.maximum(1.e-30,np.linalg.norm(n,axis=1))[:,None]
    a=normals(p).astype('f').astype(float)
    b=normals((p*.001).astype('f').astype(float))
    return np.sum(a*b,axis=1)

def align(rest,points,tri):
    out=points.copy()
    cos=_cos(out,tri)
    faces=np.flatnonzero(cos<=.999001)
    rec=dict(before=float(cos.min()),count=len(faces),changed=0)
    if not len(faces):return points,rec
    eligible=points!=rest
    for f in faces[:32]:
        selected=tri[f]
        patch=tri[np.isin(tri,selected).any(axis=1)]
        ids,j=np.unique(patch,return_inverse=True)
        local=j.reshape(-1,3)
        origin=out[ids]
        baseline=_cos(origin,local).min()
        if baseline>.999001:continue
        best=baseline
        winner=None
        for i in np.searchsorted(ids,selected):
            for a in np.flatnonzero(eligible[ids[i]]):
                for d in (-np.inf,np.inf):
                    n=np.nextafter(np.float32(points[ids[i],a]),np.float32(d)).item()
                    if n==rest[ids[i],a] or abs(n-points[ids[i],a])>.000065:continue
                    trial=origin.copy()
                    trial[i,a]=n
                    score=_cos(trial,local).min()
                    if score>best:
                        best,winner=score,trial
        if best<=.999001:
            # A simultaneous choice can recover phase when every individual
            # rounding choice makes the normal worse.
            from itertools import product
            ix=np.searchsorted(ids,selected)
            movable=[(i,a) for i in ix for a in range(3) if eligible[ids[i],a]]
            if len(movable)<=5:
                for steps in product((-1,0,1),repeat=len(movable)):
                    trial=origin.copy()
                    for (i,a),step in zip(movable,steps):
                        if step:
                            trial[i,a]=np.nextafter(np.float32(points[ids[i],a]),np.float32(np.inf*step))
                    if abs(trial-points[ids]).max()>.000065 or (trial[eligible[ids]]==rest[ids][eligible[ids]]).any():continue
                    score=_cos(trial,local).min()
                    if score>best:best,winner=score,trial
        if winner is not None:
            out[ids]=winner
            rec['changed']+=1
    rec.update(after=float(_cos(out,tri).min()),peak_mm=float(abs(out-points).max()))
    if rec['after']<=.999001:raise ValueError('unresolved exported normal after bounded rounding '+str(rec))
    return out,rec
