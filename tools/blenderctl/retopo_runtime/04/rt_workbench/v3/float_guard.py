"""Search float32 positions locally for stable export normals, without topology changes."""
import numpy as np

def _unit(x):
    n=np.cross(x[...,1,:]-x[...,0,:],x[...,2,:]-x[...,0,:])
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-35)

def _score(x):
    n=_unit(x)
    m=_unit((x*.001).astype('f').astype(float))
    return (n*m).sum(-1),n

def guard(p,q):
    """Both diagonals, all incident faces. Leave unresolved violations to strict GLB inspection."""
    p=np.asarray(p,'f').astype(float)
    q=np.asarray(q)
    if q.ndim!=2 or q.shape[1]!=4:return p
    ref=p.copy()
    tris=q[:,[[0,1,2],[0,2,3],[1,2,3],[1,3,0]]].reshape(-1,3)
    bound=.99901
    steps=np.array([(a,b,c) for a in range(-4,5) for b in range(-4,5) for c in range(-4,5)],float)
    for iteration in range(3):
        dots,_=_score(p[tris])
        bad=np.where(dots<=bound)[0]
        if not len(bad):break
        changed=False
        for i in bad[np.argsort(dots[bad])]:
            if _score(p[tris[i]])[0]>bound:continue
            best=None
            for j in tris[i]:
                tri=tris[(tris==j).any(1)]
                old,normal=_score(p[tri])
                step=np.maximum(abs(np.spacing(ref[j].astype('f')).astype(float)),.00000025)
                pts=(ref[j]+np.vstack([steps*step,steps*2.5e-5,steps*1.e-5,steps*step*2])).astype('f').astype(float)
                dist=np.linalg.norm(pts-ref[j],axis=1)
                pts=pts[dist<=.00015]
                dist=dist[dist<=.00015]
                x=np.broadcast_to(p[tri],(len(pts),len(tri),3,3)).copy()
                x[:,tri==j,:]=pts[:,None,:]
                scores,n=_score(x)
                preserve=(_unit(ref[tri])*n).sum(-1).min(1)
                valid=(scores<=bound).sum(1)<(old<=bound).sum()
                valid&=(scores[:,old>bound]>bound).all(1)
                valid&=preserve>.93
                if not valid.any():continue
                ids=np.flatnonzero(valid)
                loss=dist[ids]+.001*(1-preserve[ids])+.03*np.maximum(.9998-scores[ids].min(1),0)
                cost=loss.argmin()
                if best is None or loss[cost]<best[0]:best=(loss[cost],j,pts[ids[cost]])
            if best is not None:
                p[best[1]]=best[2]
                changed=True
        if not changed:break
    return p
