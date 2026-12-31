"""Shared-station sweep for a doubly terminated, cross-axis shell.

The source must be a disk, a bevel annulus and a second disk. Each disk
has a pair of opposing plane lands separated by a ruled patch. Fit both
circuits together, preserving the interfaces and replacing the triangulated
rails, transition and caps as one domain. A reduction experiment only:
absolute distance must be audited on the resulting host tessellation.
"""
import numpy as np
from .intake import graph
from ..regrid.regions import perimeter
from ..regrid.source import need,shell
from ..regrid.construct import quality, orient


def _norm(x):
    return np.linalg.norm(x,axis=-1)


def _spans(v,f):
    chains,smooth,planes=graph(v,f)
    need(len(smooth)==3 and len(chains)==2,'expected two sharp circuits')
    data=[(g,perimeter(f[g].tolist())) for g in smooth]
    disks=[(g,r[0]) for g,r in data if len(r)==1]
    need(len(disks)==2 and sum(len(r)==2 for g,r in data)==1,'expected annulus between two disks')
    rims=[]
    axes=[]
    lands=[]
    size=_norm(np.ptp(v,axis=0))
    for g,row in disks:
        ring=np.asarray(row)
        faces=set(g)
        planes0=sorted((x for x in planes if x[0] in faces),key=len,reverse=True)[:2]
        need(len(planes0)==2 and len(planes0[-1])>=5,'missing paired flat regions')
        ns=[]
        arcs=[]
        for ids in planes0:
            indices=np.unique(f[ids])
            x=v[indices]
            n=np.linalg.svd(x-x.mean(0),full_matrices=False)[2][-1]
            need(abs((x-x.mean(0))@n).max()<size*.00001,'nonplanar land')
            ns.append(n)
            mask=np.isin(ring,indices)
            ends=np.flatnonzero(mask&(~np.roll(mask,1)|~np.roll(mask,-1)))
            need(len(ends)==2,'noncontiguous cap arc')
            arcs.append((mask,ends))
        need(abs(ns[0]@ns[1])>.999,'nonparallel end lands')
        axes.append(ns[0])
        rims.append(v[ring])
        lands.append(arcs)
    axis=np.cross(*axes)
    need(_norm(axis)>.2,'nearly parallel terminal axes')
    axis/=_norm(axis)
    # Estimate a common shoulder plane using the closest physical height
    # shared by the contact vertices on both contours.
    positions=[]
    for j in range(2):
        ends=np.vstack([rims[j][e] for m,e in lands[j]])
        h=ends@axis
        positions.append(float(np.median(h)))
    need(abs(positions[0]-positions[1])>size*.01,'unresolved transitions')
    rows=[]
    for i,x in enumerate(rims):
        endpoints=[]
        height=x@axis
        for j in range(2):
            for m,e in lands[j]:
                for a in rims[j][e]:
                    score=_norm(x-a)+16*abs(height-positions[j])
                    z=int(np.argmin(score))
                    endpoints.append((z,j))
        endpoints.sort()
        need(len(set(k for k,j in endpoints))==8,'missing shoulder contacts')
        cuts=[]
        for k,(s,j) in enumerate(endpoints):
            t,h=endpoints[(k+1)%8]
            pts=x[(s+np.arange((t-s)%len(x)+1))%len(x)]
            need(len(pts)>=3,'short arc')
            cuts.append((pts,j if j==h else -1))
        # Orbit the circuits in opposite boundary directions for the annulus.
        if i:cuts=[(pts[::-1],j) for pts,j in cuts[::-1]]
        choices=[]
        for k,(_,j) in enumerate(cuts):
            if j==0:
                cycle=cuts[k:]+cuts[:k]
                if [j for _,j in cycle]==[0,-1,1,-1]*2:
                    coords=[p for p,j in cycle]
                    cost=sum(_norm(p[0]-q[0]) for p,q in zip(rows[0],coords)) if i else 0.
                    choices.append((cost,coords))
        need(choices,'nonalternating shoulder regions')
        rows.append(min(choices,key=lambda item:item[0])[1])
    return rows,axis


def _sample(x,n,axis):
    s=np.r_[0.,np.cumsum(_norm(np.diff(x,axis=0)))]
    if axis is not None:
        y=(x-x[0])@axis
        if np.all(np.diff(y)*y[-1]>0):
            s=y/y[-1]
    return np.column_stack([np.interp(np.linspace(0,s[-1],n+1),s,k) for k in x.T])



def _project(x,y):
    """Closest point coordinates of x[i] in y[i], including edges."""
    a,b,c=y.transpose(1,0,2)
    u,v,w=b-a,c-a,x-a
    def dot(x,y):return np.einsum('ij,ij->i',x,y)
    A,B,C,D,E=dot(u,u),dot(v,v),dot(u,v),dot(w,u),dot(w,v)
    den=np.maximum(A*B-C*C,1.e-24)
    s=(D*B-E*C)/den
    t=(E*A-D*C)/den
    out=np.column_stack((1-s-t,s,t))
    ids=np.flatnonzero(out.min(1)<0)
    p=y[ids]
    e=np.roll(p,-1,axis=1)-p
    h=x[ids,None]-p
    r=np.clip(np.sum(h*e,2)/np.maximum(np.sum(e*e,2),1.e-22),0.,1.)
    k=_norm(h-r[:,:,None]*e).argmin(1)
    z=r[np.arange(len(k)),k]
    out[ids]=0.
    out[ids,k]=1-z
    out[ids,(k+1)%3]=z
    return out


def _fit(v,f,p,q,passes=3):
    # Freeze nearest points for one trust-region step, then reassociate both
    # directions. Simultaneously sample both diagonals of each quad so that
    # neither host retessellation nor subdivision chooses the unseen diagonal.
    from ..regrid.distance import TriangleIndex
    index=TriangleIndex(v,f)
    sample=np.array([[1,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3]*3,[.25,.5,.25],[.25,.25,.5],[.5,.25,.25],[0,.25,.75],[0,.75,.25],[.25,0,.75],[.75,0,.25],[.25,.75,0],[.75,.25,0]])
    xyz=(sample@v[f]).reshape(-1,3)
    t=q[:,[0,1,2,0,2,3]].reshape(-1,3)
    opposite=q[:,[1,2,3,1,3,0]].reshape(-1,3)
    triangles=np.vstack([t,opposite])
    ids=np.repeat(triangles,len(sample),axis=0)
    weights=np.tile(sample,(len(triangles),1))
    best=(float('inf'),p)
    history=[]
    for step in range(passes+1):
        x=(sample@p[triangles]).reshape(-1,3)
        dr,hit=index.nearest(x)
        y=v[f[hit]]
        target=(_project(x,y)[:,:,None]*y).sum(1)
        df,hit=TriangleIndex(p,t).nearest(xyz)
        corners=t[hit]
        local=_project(xyz,p[corners])
        offset=np.vstack([target-x,xyz-(p[corners]*local[:,:,None]).sum(1)])
        dist=_norm(offset)
        score=float(dist.max())
        history.append(score)
        if score<best[0]:best=score,p
        if step==passes:break
        sel=dist>score*.20
        err=dist[sel]
        normal=offset[sel]/np.maximum(err[:,None],1.e-16)
        tri=np.vstack([ids,corners])[sel]
        w=np.vstack([weights,local])[sel]
        # Block Jacobi iteration for the worst signed residuals. The
        # normal displacement limits tangential drift along a feature.
        delta=np.zeros_like(p)
        for it in range(16):
            predicted=np.einsum('ij,ijk,ik->i',w,delta[tri],normal)
            diff=err-predicted
            r=diff-np.clip(diff,-.72*score,.72*score)
            use=np.flatnonzero(abs(r)>1.e-8)
            if not len(use):break
            j=tri[use].ravel()
            mass=w[use].ravel()
            impulse=(r[use,None]*normal[use])
            shift=(w[use,:,None]*impulse[:,None]).reshape(-1,3)
            delta+=.59*np.stack([np.bincount(j,weights=z,minlength=len(p)) for z in shift.T],axis=1)/np.maximum(np.bincount(j,mass,minlength=len(p)),.1)[:,None]
        p=p+delta
    return best[1],history

def _cross(rows,axis,counts,v,f):
    # Parallel transport a centre rail across the ruled strip. Each end
    # terminates at the centre of a cap's support chord. The cap centreline
    # ends one interval short of its apex to avoid a degenerate pole.
    from ..regrid.distance import TriangleIndex
    n=sum(counts)
    spans=np.cumsum([0]+counts).tolist()
    arcs=[]
    for row in rows:
        segments=[_sample(x,k,axis if j%2 else None) for j,(x,k) in enumerate(zip(row,counts))]
        arcs.append(np.vstack([x[:-1] for x in segments]))
    points=list(np.vstack(arcs))
    q=[[k,(k+1)%n,n+(k+1)%n,n+k] for k in range(n)]
    index=TriangleIndex(v,f)
    for i in (0,1):
        def path(j,k):
            return (np.arange(spans[j],spans[j]+sum((counts+counts)[j:j+k])+1)%n+i*n).tolist()
        a,b=[path(j,3) for j in (i*2+1,i*2+5)]
        b.reverse()
        mid=(np.array([points[k] for k in a])+np.array([points[k] for k in b]))*.5
        _,hit=index.nearest(mid[1:-1])
        x=v[f[hit]]
        mid[1:-1]=(_project(mid[1:-1],x)[:,:,None]*x).sum(1)
        guide=list(range(len(points),len(points)+len(mid)))
        points.extend(mid)
        for r in (a,b):
            q.extend([[x,u,w,y] for x,u,w,y in zip(r,r[1:],guide[1:],guide)])
        for j,h in ((i*2,guide[0]),(i*2+4,guide[-1])):
            r=path(j,1)
            m=len(r)//2
            inner=[h]+list(range(len(points),len(points)+m-1))
            points.extend(np.linspace(points[h],points[r[m]],m+1)[1:-1])
            for t in (r,r[::-1]):
                q.extend([[x,u,w,y] for x,u,w,y in zip(t,t[1:],inner[1:],inner)])
            q.append([r[m-1],r[m],r[m+1],inner[-1]])
    p=np.array(points)
    return p,orient(p,np.array(q,int))

def _budget(rows,limit):
    # Every flat closure uses an even arc count with an axial terminal.
    # Total vertices for two arcs of a and b and connectors of c:
    # 4(a+b+2c) contour points, a+b+4c+2 ruled mids, a+b-4 cap mids.
    # All three count classes participate in the same integer budget.
    pitch=np.array([np.mean([_norm(np.diff(r[k],axis=0)).sum() for r in rows for k in ids])
                    for ids in ((0,4),(2,6),(1,3,5,7))])
    half=(limit+2)//12
    proportion=half*pitch/(pitch[0]+pitch[1]+2*pitch[2])
    a,b=(2*np.round(proportion[:2])).astype(int).tolist()
    c=half-(a+b)//2
    need(min(a,b)>=6 and c>=3,'inadequate station budget')
    return [a,c,b,c]*2


def build(v,f,ratio=.8):
    """Fit crossing ruled strips and a common bevel circuit, using mm.

    ratio is the maximum retained fraction, not a tolerance guarantee.
    Does not certify application-specific clearances.
    """
    from ..regrid.intersect import audit
    v=np.asarray(v,float)
    f=np.asarray(f)
    need(f.ndim==2 and f.shape[1]==3 and f.dtype.kind in 'iu' and
         0<ratio<=1 and shell(v,f)['chi']==2,'single simply connected triangle shell required')
    rows,axis=_spans(v,f)
    counts=_budget(rows,int(len(v)*ratio))
    p,q=_cross(rows,axis,counts,v,f)
    need(len(p)<=int(len(v)*ratio),'station budget exceeded')
    p,h=_fit(v,f,p,q)
    p=p.astype('f').astype(float)
    stats=shell(p,q)
    a,r=quality(p,q)
    need(a.min()>0,'folded sweep')
    t=q[:,[0,1,2,0,2,3]].reshape(-1,3)
    need(not audit(p,t)['hits'],'sweep self-contact')
    return p,q,dict(method='coupled sweep',segments=counts,stats=stats,
                    trial_sample_peak_mm=h,ring_size=sum(counts),
                    min_angle=float(a.min()),max_angle=float(a.max()),
                    long=int(sum(r>20)),max_ratio=float(r.max()))
