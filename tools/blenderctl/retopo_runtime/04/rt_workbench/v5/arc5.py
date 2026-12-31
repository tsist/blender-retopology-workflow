"""Triangle runtime LODs for solids with stepped annular lands.

Source/edited feature curves are shared by their two adjacent surface patches.
This module consumes mm positions and their current topology. No case/profile
data is used. All tests of known dimensions happen outside this module.
"""
import numpy as np
from ..regrid import regions, source
from ..v3 import tiers
from ..v4.frame import basis
from ..regrid import distance, intersect
from ..regrid.source import need

def length(a):return np.linalg.norm(a,axis=-1)
def dot(a,b):return np.einsum('...i,...i->...',a,b)
def norm(a):return a/np.maximum(length(a)[...,None],1e-25)
def face_normal(x):
    return norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]))

def circle(x):
    mid=x.mean(0)
    u=x-mid
    _,width,axes=np.linalg.svd(u,full_matrices=False)
    if width[2]>.00012*len(x)**.5 or width[1]<.16*width[0]:return
    y=u@axes[:2].T
    off=np.linalg.lstsq(2*y,dot(y,y)-dot(y,y).mean(),rcond=None)[0]
    c=mid+off@axes[:2]
    d=length(x-c)
    if np.ptp(d)>.0005:return
    return c,d.mean(),axes[2]

def zones(g):
    """Identify complete circular lands. Concave cylindrical through-bore
    stations and concave long axial contact arcs are not allowed to drift."""
    v,t=g.v,g.f
    n=face_normal(v[t])
    protected=set()
    smooth={}
    count=0
    for i,ids in g.faces.items():
        if i in g.normal:continue
        loops=g.paths[i]
        annular=len(loops)==2 and all(len(row)==1 for row in loops)
        # Check cylindrical ruling consistency in arbitrary orientation.
        if annular:
            a,b=[row[0] for row in loops]
            r1=circle(v[a[1][:-1]])
            r2=circle(v[b[1][:-1]])
            if r1 and r2:
                c,r,axis=r1
                h,s,other=r2
                if abs(axis@other)>.99999 and length(np.cross(c-h,axis))<.0004:
                    count+=1
                    if abs(r-s)<.0006 and np.mean(dot(v[t[ids]].mean(1)-c,n[ids]))<0:
                        protected.update(g.edges[i])
        smooth[i]=n[ids].mean(0)
        if annular:continue
        # Concave rails of an open channel and its shaped floor are functional.
        inner=len(np.unique(t[ids]))-sum(len(p)-1 for lo in loops for u,p in lo)
        curved=False
        for lo in loops:
            for u,path in lo:
                if len(path)<5 or path[0]==path[-1]:continue
                x=v[path]
                w=norm(x[1:]-x[:-1])
                turn=np.diff(w,axis=0)
                if np.median(turn@smooth[i])>.002:
                    curved=True
                    if np.median(length(turn))<.095 and g.other(i,u) in g.normal:
                        protected.add(u)
        if inner>0 and curved and np.linalg.svd(n[ids],compute_uv=False)[-1]>.03*np.sqrt(len(ids)):
            protected.update(g.edges[i])
    need(count>=2,'not a stepped coaxial solid')
    return protected

def _schedule(v,row,pinned,tol):
    """Minimize count of a source-subset piecewise-linear approximation.
    Dropped stations are represented by their arclength correspondence.
    """
    x=v[row]
    n=len(x)
    l=length(np.diff(x,axis=0))
    h=np.r_[0.,np.cumsum(l)]
    forbidden=np.cumsum(pinned[row])
    E=np.full((n,n),np.inf)
    d=np.arange(n-1); E[d,d+1]=0.
    for gap in range(2,min(n,28)):
        s=np.arange(n-gap);e=s+gap
        keep=forbidden[e-1]==forbidden[s]
        if not keep.any():break
        s=s[keep];e=e[keep]
        ii=s[:,None]+np.arange(1,gap)
        r=(h[ii]-h[s,None])/(h[e]-h[s])[:,None]
        error=length(x[ii]-((1-r[:,:,None])*x[s,None]+r[:,:,None]*x[e,None])).max(1)
        E[s,e]=np.where(error<=tol, (error/tol)**2,np.inf)
    score=np.zeros(n)
    prev=np.zeros(n,int)
    for i in range(1,n):
        cost=score[:i]+1+E[:i,i]/n
        j=int(np.argmin(cost))
        prev[i]=j;score[i]=cost[j]
    ids=[n-1]
    while ids[-1]:ids.append(int(prev[ids[-1]]))
    ids=ids[::-1]
    return ids

def _silhouette(g,pinned,tol,width):
    # In a foreshortened view, a small normal drift can expose an entire
    # wall behind a neighbouring part. Protect each interface's support
    # lines in the mechanically local, projected-size-critical view cone.
    frame=basis(g.v,g.f)
    a=np.arange(12)*np.pi/12
    d=frame[:,:2]@np.stack((-np.sin(a),np.cos(a)))
    projected=g.v@d
    cone=np.ptp(projected,0)*.49<tol*width
    # Orthogonal extrema also fix occlusion of narrow parallel ledges.
    cone[0]=cone[len(cone)//2]=True
    projected=projected[:,cone]
    for r in g.arcs.values():
        if len(r)<4:continue
        y=projected[r]
        pinned[np.asarray(r)[np.r_[np.argmax(y,axis=0),np.argmin(y,axis=0)]]]=True

def contacts(g,pins):
    # Infer channel limits by end planes of doubly curved open grooves,
    # keep the opposing lip and all flanks in their transverse sweep.
    fixed=zones(g)
    v,t=g.v,g.f
    slabs=[]
    for i,ids in g.faces.items():
        if i in g.normal or len(g.paths[i])!=1 or not all(u in fixed for u in g.edges[i]):continue
        ends=[u for u in g.edges[i] if g.other(i,u) in g.normal and len(g.arcs[u])>=5]
        if len(ends)!=2:continue
        normal=g.normal[g.other(i,ends[0])]
        if abs(normal@g.normal[g.other(i,ends[1])])<.999:continue
        extent=v[np.unique(t[ids])]@normal
        slabs.append((normal,min(extent),max(extent),face_normal(v[t[ids]]).mean(0)))
    if not slabs:return fixed
    for u in list(fixed):
        j,k=u[:2]
        if (j in g.normal)==(k in g.normal):continue
        r=np.array(g.arcs[u])
        if r[0]==r[-1] or len(r)<5:continue
        normal=g.normal[j if j in g.normal else k]
        keep=False
        for axis,lo,hi,_ in slabs:
            if abs(normal@axis)>.05:continue
            keep=True
            x=v[r]@axis
            zone=(np.minimum(x[:-1],x[1:])<hi+.001)&(np.maximum(x[:-1],x[1:])>lo-.001)
            pins[r[1:][zone]]=True
            pins[r[:-1][zone]]=True
        if keep:fixed.remove(u)
    for u,row in g.arcs.items():
        j,k=u[:2]
        if j in g.normal and k not in g.normal:j,k=k,j
        else:
            if j in g.normal or k not in g.normal:continue
        if row[0]==row[-1] or len(row)<5:continue
        n=g.normal[k]
        normals=face_normal(v[t[g.faces[j]]])
        # Retain the projected aperture outline on a chamfered return.
        if np.ptp(v[row]@n)<.0001 and (v@ n).max()-(v[row]@n).max()<.0001 and .15<np.median(normals@n)<.95 and any(abs(n@ax)<.05 and n@floor<-.25 for ax,lo,hi,floor in slabs):
            pins[row]=True
    return fixed

def _plan(g,pinned,tol):
    fixed=contacts(g,pinned)
    paths=[]
    for u,seq in g.arcs.items():
        if len(seq)<3 or u in fixed:continue
        if seq[0]>seq[-1]:seq=seq[::-1]
        r=np.array(seq,int)
        if seq[0]==seq[-1] and pinned[r].any():
            j=int(np.argmax(pinned[r[:-1]]))
            r=np.concatenate((r[j:-1],r[:j+1]))
        ids=_schedule(g.v,r,pinned,tol)
        if len(ids)==len(seq) or len(ids)<(4 if seq[0]==seq[-1] else 2):continue
        paths.append((u,r,ids))
    return paths

def _plan_inputs(v,t,features):
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    need(len(v)<15000,'large solids use general LOD')
    g=regions.Partition(v,t,len(t))
    locked=np.asarray(features.get('protected',np.zeros(len(v),bool)),bool)
    need(locked.shape==(len(v),),'wrong lock count')
    return g,locked.copy()


def _pack(v,t,paths,restore):
    target=np.arange(len(v))
    for _,row,ids in paths:
        s=np.arange(len(row))
        on=restore[row].copy()
        on[ids]=True
        retained=np.flatnonzero(on)
        nearest=np.argmin(abs(s[:,None]-retained),axis=1)
        target[row]=row[retained[nearest]]
    f=target[t]
    active=(f!=np.roll(f,1,1)).all(1)
    return target,np.flatnonzero(active),f[active]

def _detail(g,paths,limit):
    # Restore only the strongest residuals, with a short reserve for
    # local orientation and correspondence vetoes. Count before emission.
    from heapq import heappush,heappop
    queue=[]
    keep=np.zeros(len(g.v),bool)
    def insert(u,row,i,j):
        if j<=i+1:return
        x=g.v[row[i:j+1]]
        a=x[0];e=x[-1]-a
        h=x[1:-1]-a
        d=length(h-(h@e/np.dot(e,e)).clip(0,1)[:,None]*e)
        k=int(d.argmax())
        heappush(queue,(-d[k],u,i,j,i+k+1))
    before=len(g.f)
    maps={}
    for u,row,ids in paths:
        maps[u]=row
        before-=2*(len(row)-len(ids))
        for i,j in zip(ids,ids[1:]):insert(u,row,i,j)
    while queue and before+2<=limit:
        _,u,i,j,k=heappop(queue)
        r=maps[u]
        keep[r[k]]=True
        before+=2
        insert(u,r,i,k)
        insert(u,r,k,j)
    return keep

def _repair(g,paths,tol,limit):
    """Undo unsafe correspondences. A restored station belongs to both sides."""
    v,t=g.v,g.f
    restored=_detail(g,paths,limit)
    normal=face_normal(v[t])
    probe=None
    history=[]
    for repair in range(12):
        dst,keep,f=_pack(v,t,paths,restored)
        broken=dot(face_normal(v[f]),normal[keep])<.1
        if broken.any():
            restored[t[keep[broken]]]=True
            history.append(('orientation',int(broken.sum())))
            continue
        lost=len(v)-len(np.unique(f))
        if len(f)+lost*2!=len(t):
            raise ValueError('a nonlinear boundary split changed genus')
        # Validate point, edge midpoint and face barycentre witnesses in both
        # directions. The offline verifier also measures denser samples.
        if probe is None:probe=distance.TriangleIndex(v,t)
        cand=distance.TriangleIndex(v,f)
        w=np.array([[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3])
        old=np.flatnonzero((dst[t]!=t).any(1))
        a=old[np.max(cand.nearest((w@v[t[old]]).reshape(-1,3))[0].reshape(-1,4),axis=1)>tol]
        b=np.flatnonzero(cand.nearest(v)[0]>tol)
        moved=(t[keep]!=f).any(1)
        c=keep[moved][np.max(probe.nearest((w@v[f[moved]]).reshape(-1,3))[0].reshape(-1,4),axis=1)>tol]
        stale=np.r_[t[a].ravel(),b,t[c].ravel()]
        if not len(stale):break
        restored[stale]=True
        history.append(('correspondence',len(stale)))
    else:raise ValueError('unstable passage between adjacent chart supports')
    used=np.unique(f)
    p,f=tiers._compact(v,f)
    return p,f,history,used

def _wall(p,f,used,g,pins,radius):
    # Repartition disks left inside curved walls, keeping both boundary
    # curves and all interior samples of shaped contact surfaces intact.
    from ..v4 import levels
    fixed=zones(g)
    keep=pins.copy()
    for row in g.arcs.values():keep[row]=True
    for i,ids in g.faces.items():
        if all(u in fixed for u in g.edges[i]):keep[g.f[ids]]=True
    waves=levels._batches(p,f,keep[used],radius,False)
    count=sum(map(len,waves))
    if not count:return p,f,0
    p,f=levels._apply(p,f,waves,count,[],None,None)
    return p,f,count

def solve(v,t,level,features):
    need(level in (0,1,2),'invalid tier')
    g,pins=_plan_inputs(v,t,features)
    tol=(.03,.09,.24)[level]
    _silhouette(g,pins,tol,(1200,400,150)[level])
    paths=_plan(g,pins,tol*.993)
    need(bool(paths),'no reducible arcs')
    cap=int(features["capT"])
    p,f,hist,used=_repair(g,paths,tol*.998,cap-max(12,cap//55))
    if level==2 or len(f)>cap:
        p,f,n=_wall(p,f,used,g,pins,tol*.2)
        hist.append(('ruled_disks',n))
    stats=source.shell(p,f)
    need(stats['chi']==len(v)-len(t)//2,'changed topology')
    need(not intersect.audit(p,f)['hits'],'surface contact after arc simplification')
    return p,f,dict(T=len(f),V=len(p),capT=int(features['capT']),history=hist,
                    arcs=len(paths),method='rail contact slab')
