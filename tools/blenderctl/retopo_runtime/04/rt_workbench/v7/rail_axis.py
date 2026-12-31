"""Price and replace a chain of coaxial runners in the current game mesh."""
import numpy as np
from ..regrid import bands as b
from ..regrid.source import need
from ..v4 import radial,rad_fit as fit
from ..v5 import arc5 as a

def _masters(x,seq,center):
    r=np.linalg.norm(x[:,:2]-center,axis=1)
    out=[]
    for s in seq:
        sel=np.flatnonzero((np.abs(x[:,2]-s['z'])<.00008)&(np.abs(r-s['radius'])<.018))
        need(len(sel)>7,'no complete master row')
        row=sel[np.argsort(b.angle(x[sel,:2]-center))]
        out.append(dict(s,loop=row.tolist()))
    return out

def _foot(xy,n):
    """Tighten radial displacement against both breakpoint sets."""
    s=b.order(xy)
    pitch=b.TAU/n
    u=b.vector(np.arange(n)*pitch+b.angle(s[0])%pitch)
    p=u*np.linalg.norm(s,axis=1).mean()
    rays=np.r_[b.angle(s),b.angle(p)]
    ref=b.radius(s,rays)
    for step in range(4):
        val,_,j,i,h,_,_=b._intersections(p,rays)
        err=val-ref
        if abs(err).max()<=.00975:break
        A=np.zeros((len(h),n))
        A[np.arange(len(h)),i]=1-h
        A[np.arange(len(h)),j]=h
        p+=u*b.feasibility(A,err,.00955,110)[:,None]
    return p,float(abs(b.radius(p,rays)-ref).max())

def _stitch(x,f,old,new,patch):
    """Repair both sides of a seam. Insert a missing knot in the common
    support plane where a required section has one more vertex."""
    sides=np.concatenate([np.array(r['loop']) for r in old])
    drop=np.isin(f,sides).all(1)&(np.ptp(x[f,2],axis=1)>.0001)
    need(drop.any(),'no through annulus')
    remap=np.arange(len(x))
    cuts=[]
    for r,row in zip(old,new):
        ids=np.array(r['loop'])
        selected=row[((x[ids,None]-x[row])**2).sum(2).argmin(1)]
        remap[ids]=selected
        missing=np.flatnonzero(~np.isin(row,selected))
        for k in missing:cuts.append((row[k-1],row[k],row[(k+1)%len(row)]))
    before=f[~drop]
    after=remap[before]
    valid=(after!=np.roll(after,1,1)).all(1)
    after=after[valid]
    need((a.dot(a.face_normal(x[before[valid]]),a.face_normal(x[after]))>.1).all(),'adjacent planar fold')
    for i,k,j in cuts:
        hit=np.flatnonzero((after==i).any(1)&(after==j).any(1))
        need(len(hit)==1,'unowned flange split')
        h=hit[0]
        split=after[h].copy()
        split[split==i]=k
        after[h,after[h]==j]=k
        after=np.vstack([after,split])
    return np.vstack([after,patch])

def rings(g,p,f,seq,ledger):
    ctr=np.mean([s['center'] for s in seq],axis=0)
    parts=fit.groups(seq)
    master=fit.groups(_masters(p,seq,ctr))
    need(len(parts)>=2,'no opposed wall')
    original=parts[-1]
    inner=master[-1]
    # Preserve native through-bore and bevel diagonals exactly. Every other
    # concentric wall is then evaluated against an unchanged interior.
    ids=np.concatenate([s['loop'] for s in original])
    tri=g.f[np.isin(g.f,ids).all(1)]
    address=np.full(len(g.v),-1)
    address[ids]=len(p)+np.arange(len(ids))
    p=np.vstack([p,g.v[ids]])
    f=_stitch(p,f,inner,[address[r['loop']] for r in original],address[tri])
    result=dict(recovered=len(ids),old=sum(len(r['loop']) for r in inner))
    ledger.append(result)
    rim=parts[0]
    old=master[0]
    if len(rim)!=2 or abs(rim[0]['radius']-rim[1]['radius'])>.0001:return p,f
    r,s=rim
    xy=g.v[r['loop'],:2]-ctr
    maximum=min(len(r['loop']) for r in old)
    # A radial error band of width 2*epsilon admits at least this
    # approximate angular pitch. Native facets supply the actual test.
    start=max(8,int(np.floor(np.pi/np.arccos(1-min(.0198/r['radius'],.5)))))
    for n in range(start,maximum):
        plane,error=_foot(xy,n)
        other=b.order(g.v[s['loop'],:2]-ctr)
        error=max(error,b.errors(other,b.order(plane))[0])
        if error>.00981:continue
        q=np.vstack([p,*[np.c_[plane+ctr,np.full(n,r['z'])] for r in rim]])
        a0,a1=np.arange(2*n).reshape(2,n)+len(p)
        b0,b1=np.roll(a0,-1),np.roll(a1,-1)
        wall=np.vstack([np.c_[a0,b0,b1],np.c_[a0,b1,a1]])
        if s['z']<r['z']:wall=wall[:,::-1]
        try: patch=_stitch(q,f,old,[a0,a1],wall)
        except ValueError:continue
        result.update(foot=n,error=error)
        return q,patch
    return p,f
