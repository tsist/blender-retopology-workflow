"""Recover a right-handed local mechanical frame from planar supports."""
import numpy as np
from ..v3.tiers import _frame
from ..regrid import features,bands
from ..regrid.source import need

def basis(v,t):
    O=_frame(v,t)
    x=v@O
    spread=np.ptp(x,axis=0)
    u=O[:,np.argmax(spread[:2])]
    # Use the largest flat end support as the datum.
    z=O[:,2].copy()
    a,b,c=v[t].transpose(1,0,2)
    projected=abs(np.cross(b-a,c-a)@z)
    zz=x[t,2]
    lower=projected[zz.max(1)<zz.min()+.00012].sum()
    upper=projected[zz.min(1)>zz.max()-.00012].sum()
    if upper>lower:z=-z
    w=v-v.mean(0)
    if np.sum((w@u)**3)<0:u=-u
    # Refit the broad support to its whole point set, not a single
    # rounded triangle. The second axis comes from all long side edges.
    h=v@z
    end=v[h<=h.min()+.00045]
    if len(end)>=8:
        _,width,axes=np.linalg.svd(end-end.mean(0),full_matrices=False)
        if width[1]>.05 and abs(axes[2]@z)>.999999:
            z=axes[2]*np.sign(axes[2]@z)
            u-=z*(z@u)
            u/=np.linalg.norm(u)
            D=np.stack((u,np.cross(z,u)),1)
            w=v[t[:,1]]-v[t[:,0]]
            sel=(abs(w@D[:,1])<.00024)&(abs(w@u)>.5)
            if sel.sum()>6:
                direction=D@np.linalg.svd(w[sel]@D,full_matrices=False)[2][-1]
                if abs(direction@D[:,1])>.999999:
                    u=np.cross(direction*np.sign(direction@D[:,1]),z)
    return np.stack((u,np.cross(z,u),z),1)

def plan(v,t):
    from . import radial
    O=basis(v,t)
    x=v@O
    offset=np.array([0.,0.,x[:,2].min()])
    x-=offset
    need(len(features.circles(x,t))>=4,'no aligned circular cluster')
    # Remove only the coordinate scatter on repeated axial support
    # planes. Work at a few float32 ulps; measure against the raw input.
    for j in range(3):
        order=np.argsort(x[:,j])
        for group in np.split(order,np.flatnonzero(np.diff(x[order,j])>.000035)+1):
            if len(group)>1 and np.ptp(x[group,j])<.00005:
                x[group,j]=np.median(x[group,j])
    minimum=x[:,2].min()
    offset[2]+=minimum
    x[:,2]-=minimum
    rec,parts=radial.plan(x,t)
    rec['mechanical_frame']=O.tolist()
    rec['origin_components']=offset.tolist()
    return rec,(parts,O,offset)

def emit(state):
    from . import radial
    parts,O,offset=state
    p,q,r=radial.emit(parts)
    return (p+offset)@O.T,q,r
