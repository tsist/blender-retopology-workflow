"""Narrow folds originate in the source, not a post-export repair.
Retain small support charts and do not globally open near-straight
corners: a formerly legal folded junction can flip under that operation.
"""
import numpy as np
from ..v3 import atlas
from ..game.condition import project_corners
from ..regrid import construct

def build(v,t):
    # A small support envelope prevents adjoining returns being merged
    # through the opposite wall. Source knots and joint split decisions
    # retain global identities until all cell sizes have been charged.
    bill,graph=atlas.plan(v,t,tolerance=.00008,slack=.00004,ceiling=8.)
    if bill['Q']>50000:raise ValueError('chart search bound')
    _,_,shared,cuts,patches,moved=graph
    order=sorted(shared)+sorted(cuts)
    index={key:i for i,key in enumerate(order)}
    p=np.empty((bill['V'],3))
    q=np.empty((bill['Q'],4),int)
    pos=0
    for key in order:
        if key in moved:p[pos]=moved[key]
        elif isinstance(key,tuple):p[pos]=.5*(v[key[0]]+v[key[1]])
        else:p[pos]=v[key]
        pos+=1
    start=0
    for outer,inner,cells in patches:
        nodes=np.r_[[index[key] for key in outer],np.arange(pos,pos+len(inner))]
        if len(inner):p[pos:pos+len(inner)]=inner
        pos+=len(inner)
        q[start:start+len(cells)]=nodes[cells]
        start+=len(cells)
    if pos!=len(p) or start!=len(q):raise ValueError('patch tally mismatch')
    q=construct.orient(p,q)
    p=p.astype('f').astype(float)
    # Apply constrained repair only within touching links. Keep all other
    # slender positive sectors intact, including split ports on a turn.
    angles,_=construct.quality(p,q)
    inverted=(angles.min(1)<=0)|(angles.max(1)>=180)
    if inverted.any():
        rows=np.isin(q,q[inverted]).any(1)
        rows=np.isin(q,q[rows]).any(1)
        p=project_corners(p,q[rows],delta=1.8e-5,radius=.00018)
    return p,q,[],dict(method='isolated narrow fold',primary=bill,capQ=bill['capQ'])

def phase(p,q):
    """Restore mm→m normal agreement by moving a whole sector together.

    Neighbouring points near an f32 rounding boundary may round to
    opposite sides. A common translation through a representable phase
    preserves their *relative* geometry. Both triangulations of all
    neighbours are tested, limiting cumulative drift and angular change.
    """
    from ..v3.float_guard import _score
    p=p.copy()
    ref=p.copy()
    tri=q[:,[[0,1,2],[0,2,3],[1,2,3],[1,3,0]]].reshape(-1,3)
    bad=_score(p[tri])[0]<.99901
    if not bad.any():return p
    offsets=np.vstack([np.eye(3)*step for i in range(1,44) for step in (i,-i)])
    for idx in np.flatnonzero(bad)[:24]:
        if _score(p[tri[idx]])[0]>.99901:continue
        touched=np.unique(tri[bad&np.isin(tri,tri[idx]).any(1)])
        for radius in range(4):
            region=np.isin(q,touched).any(1)
            if region.sum()>160:break
            rows=tri[np.repeat(region,4)]
            mask=np.isin(rows,touched)
            src=p[rows]
            _,old=_score(src)
            steps=np.maximum(abs(np.spacing(p[touched].astype('f'))).max(0),1.e-9)
            drift=offsets*steps
            drift=drift[np.linalg.norm(drift,axis=1)<.00012]
            if not len(drift):break
            test=(src[None]+drift[:,None,None,:]*mask[None,:,:,None]).astype('f').astype(float)
            score,normals=_score(test)
            preserve=np.einsum('ijk,jk->ij',normals,old)
            allowed=(score.min(1)>.99902)&(preserve.min(1)>.965)
            obj=np.linalg.norm(drift,axis=1)+.003*(1-preserve.min(1))
            if allowed.any():
                j=np.flatnonzero(allowed)[obj[allowed].argmin()]
                z=(p[touched]+drift[j]).astype('f').astype(float)
                if np.linalg.norm(z-ref[touched],axis=1).max()<.00014:
                    p[touched]=z
                    break
            touched=np.unique(q[region])
    return p
