"""Tessellation for independently displayed, static, untextured mechanical LODs.

The coordinate system is millimetres, with no source identity in the planner.
The input must be the current (possibly deformed) surface and not a cache of
the pristine asset. Transient clusters are never used as edit controls.
"""
import numpy as np

from ..game import reduce as quadric
from ..regrid import distance, intersect, source
from ..v3 import float_guard
from ..v4 import levels as disks


def _meter_xyz(p):
    return (p*.001).astype('f').astype(float)*1000.


def _norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def stabilize(v, t, locked=None):
    """Select a nearby mm float whose metre encoding keeps all incident normals.

    The bound is in mm, measured against the original input. Even a single
    near-collinear face can invert when crossing the two float lattices.
    A search move must reduce the number of failing faces in its entire star.
    The routine fails closed if the source orientation cannot be honoured.
    """
    v = np.asarray(v,float)
    t = np.asarray(t,int)
    p = v.astype('f').astype(float)
    locked = np.zeros(len(v),bool) if locked is None else np.asarray(locked,bool)
    source.need(locked.shape==(len(v),),'expected one lock bit per vertex')
    reference = float_guard._unit(v[t])
    def check(x, normal):
        dots, n = float_guard._score(x)
        keep = (n*normal).sum(-1)
        return dots, keep, (dots<=.99902)|(keep<.975)
    _,_,bad = check(p[t],reference)
    changed = set()
    if bad.any():
        # One-axis perturbations first, then a small combined lattice.
        grid = np.mgrid[-3:4,-3:4,-3:4].reshape(3,-1).T
        steps = np.vstack([grid,grid*3,grid*8])
        for _ in range(3):
            progress = False
            for j in np.flatnonzero(bad):
                if not check(p[t[j]],reference[j])[-1]:
                    continue
                best = None
                for i in t[j]:
                    if locked[i]:continue
                    use = (t==i).any(1)
                    ids = t[use]
                    if len(ids)>512:continue
                    ref = reference[use]
                    was = check(p[ids],ref)[-1]
                    pitch = np.maximum(abs(np.spacing(v[i].astype('f')).astype(float)),2e-7)
                    values = (v[i]+steps*pitch).astype('f').astype(float)
                    disp = _norm(values-v[i])
                    values = values[disp<=.00012]
                    if not len(values):continue
                    a = np.broadcast_to(p[ids],(len(values),len(ids),3,3)).copy()
                    a[:,ids==i,:] = values[:,None,:]
                    scores, orient, fail = check(a,ref)
                    valid = (fail.sum(1)<was.sum())&(~fail[:,~was].any(1))
                    if not valid.any():continue
                    cost = (.001*fail.sum(1)+_norm(values-v[i])+
                            .001*(1-orient.min(1))+.001*(1-scores.min(1)))
                    idx = int(np.argmin(np.where(valid,cost,np.inf)))
                    if best is None or cost[idx]<best[0]:
                        best=(cost[idx],int(i),values[idx])
                if best is not None:
                    p[best[1]]=best[2]
                    changed.add(best[1])
                    progress=True
                else:
                    # A single-vertex search can fail when the face altitude is
                    # comparable to the combined rounding intervals. Separate
                    # all three vertices along their in-plane edge normals,
                    # testing the entire patch on both floating lattices.
                    js=t[j]
                    y=p[js]
                    d=quadric._unit(np.cross(reference[j],np.roll(y,1,0)-np.roll(y,-1,0)))
                    s=np.arange(1,8193)[:,None,None]
                    delta=np.sqrt([2,3,5,7,11,13,17,19,23]).reshape(1,3,3)
                    lift=((s-1)%1024+1)/1024
                    pp=(y+((s*delta%1)-.5)*.000035+lift*.000093*d).astype('f').astype(float)
                    pp[:,locked[js]]=y[locked[js]]
                    cost=_norm(pp-v[js]).max(1)
                    good=(cost<=.00012)&(~check(pp,reference[j])[-1])
                    use=np.isin(t,js).any(1)
                    ft=t[use]
                    old=check(p[ft],reference[use])[-1]
                    # Rank using the full patch, not the offending face alone.
                    # Submicron translations of that face can damage adjacent
                    # skinny triangles sharing a long side.
                    order=np.argsort(np.where(good,cost,np.inf))[:good.sum()]
                    for start in range(0,len(order),256):
                        ids=order[start:start+256]
                        patch=np.broadcast_to(p[ft],(len(ids),len(ft),3,3)).copy()
                        for k,i in enumerate(js):patch[:,ft==i,:]=pp[ids,k,None,:]
                        now=check(patch,reference[use])[-1]
                        valid=(~now[:,~old].any(1))&(now.sum(1)<old.sum())
                        if valid.any():
                            idx=ids[valid][0]
                            changed.update(map(int,js[_norm(pp[idx]-y)>0]))
                            p[js]=pp[idx]
                            progress=True
                            break
            _,_,remain = check(p[t],reference)
            if not remain.any() or not progress:break
    dots,keep,fail=check(p[t],reference)
    source.need(not fail.any(),f'no stable encoding for {int(fail.sum())} triangle(s)')
    source.need(np.array_equal(p[locked],v[locked].astype('f').astype(float)),'altered pin')
    return p,dict(initially_unstable=int(bad.sum()),adjusted=len(changed),
                  max_mm=float(_norm(p-v).max()),normal_min=float(dots.min()),
                  orientation_min=float(keep.min()))


def _rank(p, edges, Q, crease, rank, lock, tol, local):
    """Joint edge and survivor placement; solve relative to the edge midpoint.

    Crease estimates use heights on both outgoing segments and the removed
    middle segment. Corner and feature pin positions override all estimates.
    """
    def code(e):
        return e[:,0]*len(p)+e[:,1]
    a,b=edges.T
    linked=np.isin(code(edges),code(crease))
    ok=~(lock[a]&lock[b])&~((rank[a]==2)&(rank[b]==2))
    ok&=(rank[a]==0)|(rank[b]==0)|linked
    ok&=~(lock[a]&(rank[b]>rank[a]))&~(lock[b]&(rank[a]>rank[b]))
    a,b=edges[ok].T
    if not len(a):
        return np.empty((0,2),int),np.empty((0,3)),np.empty(0)
    A,B=p[a],p[b]
    span=_norm(B-A)
    q=Q[a]+Q[b]
    H=q[:,:3,:3]
    mid=(A+B)*.5
    rhs=q[:,:3,3]+(H@mid[...,None])[...,0]
    opt=mid-np.linalg.solve(H+1.e-8*np.eye(3),rhs[...,None])[...,0]
    opt[_norm(opt-mid)>.6*span]=mid[_norm(opt-mid)>.6*span]
    along=(rank[a]==1)&(rank[b]==1)
    freea=lock[a]|(rank[a]>rank[b])
    freeb=lock[b]|(rank[b]>rank[a])
    near=np.zeros(len(p),int)
    np.add.at(near,crease[:,0],crease[:,1])
    np.add.at(near,crease[:,1],crease[:,0])
    l=p[near[a[along]]-b[along]]
    r=p[near[b[along]]-a[along]]
    U,V=A[along],B[along]
    arc=mid.copy()
    arc[along]+=(quadric._unit(U-l)-quadric._unit(r-V))*span[along,None]/12
    intoa=(rank[a]==1)&(rank[b]==2)
    intob=(rank[a]==2)&(rank[b]==1)
    residual=np.zeros(len(a))
    residual[intoa]=quadric._to_line(A[intoa],p[near[a[intoa]]-b[intoa]],B[intoa])
    residual[intob]=quadric._to_line(B[intob],p[near[b[intob]]-a[intob]],A[intob])
    best=np.zeros_like(A)
    score=np.full(len(a),np.inf)
    for x in (A.copy(),B.copy(),arc,opt,mid):
        x[freea]=A[freea]; x[freeb]=B[freeb]
        h=np.column_stack((x,np.ones(len(x))))
        err=np.sqrt(np.maximum((h*(q@h[...,None])[...,0]).sum(1),0))
        penalty=np.maximum(err*.43,residual)
        y=x[along]
        penalty[along]=np.maximum.reduce((err[along]*.2,quadric._to_line(y,U,V),
                           quadric._to_line(U,l,y),quadric._to_line(V,y,r)))
        replace=penalty<score
        score[replace]=penalty[replace]
        best[replace]=x[replace]
    threshold=np.minimum(local[a],local[b])
    price=score/threshold+span*.00015
    use=np.flatnonzero(score<threshold)
    use=use[np.argsort(price[use],kind='stable')]
    # Hold a pin's original index for direct verification after compaction.
    src=np.where(freeb,b,a)
    dst=np.where(freeb,a,b)
    return np.column_stack((src[use],dst[use])),best[use],score[use]


def _collapse(v,t,lock,tol,goal,local=None):
    """Contract disjoint stars. Keep source ownership all the way to GLB checks."""
    shift=v.mean(0)
    local=np.full(len(v),tol) if local is None else local.copy()
    p=v-shift
    f=t.copy()
    e,n,l,r=quadric._adjacency(p,f)
    crease,rank=quadric._features(p,e,n,l,r)
    Q=quadric._quadrics(p,f,n)
    identity=np.arange(len(v))
    origin=identity.copy()
    history=[]
    reject=set()
    for wave in range(60):
        if goal<=0:break
        if wave:e,n,l,r=quadric._adjacency(p,f)
        choices,where,score=_rank(p,e,Q,crease,rank,lock,tol,local)
        if not len(choices):break
        links=[set() for _ in p]
        stars=[set() for _ in p]
        for a,b in e.tolist():
            links[a].add(b);links[b].add(a)
        for i,(a,b,c) in enumerate(f.tolist()):
            stars[a].add(i);stars[b].add(i);stars[c].add(i)
        active=[]
        busy=set()
        for i,(a,b) in enumerate(choices.tolist()):
            if a in busy or b in busy or (a,b) in reject:continue
            ring=links[a]&links[b]
            if len(ring)!=2 or any(len(links[k])<=3 for k in ring):continue
            active.append(i)
            busy.update(links[a],links[b])
        if not active:break
        selected=choices[active]
        pos=where[active]
        slots=[]; owners=[]
        for i,(a,b) in enumerate(selected.tolist()):
            rows=stars[a]^stars[b]
            slots.extend(rows); owners.extend([i]*len(rows))
        trial=p.copy()
        trial[selected[:,0]]=trial[selected[:,1]]=pos
        xyz=trial[f[slots]]+shift
        # Compare the actual post-Blender and second-quantized face normals.
        host=xyz.astype('f').astype(float)
        dots,after=float_guard._score(host)
        unstable=((after*n[slots]).sum(1)<.62)|(dots<=.99902)
        ok=np.ones(len(active),bool)
        ok[np.asarray(owners)[unstable]]=False
        reject.update(map(tuple,selected[~ok].tolist()))
        use=np.flatnonzero(ok)[:goal]
        if not len(use):
            if wave>=8:break
            continue
        a,b=selected[use].T
        p[a]=pos[use]
        rank[a]=np.maximum(rank[a],rank[b])
        local[a]=np.minimum(local[a],local[b])
        Q[a]+=Q[b]
        remap=identity.copy()
        remap[b]=a
        f=remap[f]
        f=f[(f!=np.roll(f,1,1)).all(1)]
        origin=remap[origin]
        crease=np.sort(remap[crease],1)
        crease=crease[crease[:,0]!=crease[:,1]]
        history.append(len(a))
        goal-=len(a)
    live,reindex=np.unique(f,return_inverse=True)
    out=p[live]+shift
    out[lock[live]]=v[live[lock[live]]]
    return out,reindex.reshape(-1,3),np.searchsorted(live,origin),live,history


def _guards(v,t,level,features):
    """Concave arcs get a smaller error budget, including both ends of a slot.

    Keep assembly interface markers independent of shape heuristics. The caller
    provides hard position locks and may also designate immutable triangles.
    """
    hard=np.asarray(features.get('protected',np.zeros(len(v),bool)),bool).copy()
    critical=np.asarray(features.get('critical_faces',np.zeros(len(t),bool)),bool)
    source.need(hard.shape==(len(v),) and critical.shape==(len(t),),'unexpected feature mask shape')
    hard[t[critical]]=True
    e,n,l,r=quadric._adjacency(v,t)
    center=v[t].mean(1)
    cosine=quadric._dot(n[l],n[r])
    bend=quadric._dot(n[l],center[r]-center[l])
    # Signed convexity discriminates inward fillets and bore walls. A very
    # small fold is often quantisation noise in an originally flat polygon.
    concave=(bend>1.e-8)&(cosine<np.cos(.01))&(cosine>np.cos(.60))
    delicate=np.zeros(len(v),bool)
    delicate[e[concave]]=True
    return hard,delicate


def _run(v,t,level,features):
    cap=int(features['capT'])
    goal=max(0,(len(t)-cap+1)//2)
    locks,delicate=_guards(v,t,level,features)
    limit=(.03,.09,.24)[level]
    tol=limit*.68
    local=np.where(delicate,np.minimum(tol,.0025),tol)
    p,f,idx,live,hist=_collapse(v,t,locks,tol,goal,local)
    return p,f,idx,live,hist,locks,delicate


def _check(v,t,out,f,level):
    # Inspect the geometry the renderer actually receives. Shape samples are
    # a shortlist test only; full independent metrology remains necessary.
    y=_meter_xyz(out)
    chi=len(v)-len(t)//2
    source.need(len(out)-len(f)//2==chi,'genus changed')
    source.need(source.shell(y,f)['chi']==chi,'bad exported shell')
    source.need(not intersect.audit(y,f)['hits'],'self-contact after encoding')
    d=distance.surface(v,t,y,f,steps=2,refine=32)
    peak=max(d[s]['max_mm'] for s in ('forward','reverse'))
    source.need(peak<=(.03,.09,.24)[level],f'surface shortlist {peak:.7g} mm')
    return peak


def solve(v,t,level,features):
    """Return one freshly solved, fully priced source-relative triangle mesh.

    Caller may supply immutable source vertices (protected), immutable triangles
    (critical_faces), and a hard *acceptance* target in triangles (capT).
    Over-budget results are reported, never labelled as accepted assets.
    """
    source.need(level in (0,1,2),'unknown LOD')
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    cap=int(features['capT'])
    source.need(cap>0,'nonpositive level target')
    if level==0:
        cap=min(cap,4*len(t)//5,2*(4*len(v)//5-len(v)+len(t)//2))
    features=dict(features,capT=cap)
    locks,delicate=_guards(v,t,level,features)
    errors=[]
    for route in ('crease + disk','bounded disk','source surface'):
        try:
            n=0
            if route=='crease + disk':
                p,f,idx,live,hist,locks,delicate=_run(v,t,level,features)
            else:
                p,f,live,hist=v,t,np.arange(len(v)),[]
            hard=locks[live]
            before=len(f)
            if len(f)>cap and route!='source surface':
                if route=='crease + disk':
                    limit=.0104
                    pins=hard
                else:
                    # Independent fallback: solve local PL graph replacement
                    # with a more conservative envelope, no moving vertices.
                    limit=(.0088,.025,.063)[level]
                    pins=hard|delicate[live]
                waves=disks._batches(p,f,pins,limit,False)
                n=min(sum(map(len,waves)),(len(f)-cap+1)//2)
                p,f=disks._apply(p,f,waves,n,[],None,None)
                live=np.unique(live)
                if n:
                    gone=np.zeros(len(live),bool)
                    left=n
                    for wave in waves:
                        for rec in wave[:left]:gone[rec[0]]=True
                        left-=min(left,len(wave))
                        if not left:break
                    hard=hard[~gone]
            expected=len(t)-2*(sum(hist)+n)
            source.need(len(f)==expected,'incorrect contraction ledger')
            p,cast=stabilize(p,f,hard)
            peak=_check(v,t,p,f,level)
            return p,f,dict(method=route,level=level,capT=cap,source_T=len(t),
                            budget_met=len(f)<=cap,T=len(f),V=len(p),planned_T=expected,
                            protected=int(locks.sum()),concave=int(delicate.sum()),
                            contractions=sum(hist),disk_input_T=before,disks=n,
                            batches=hist,cast=cast,shortlist_mm=peak,rejections=errors)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as err:
            errors.append(str(err)[:200])
    raise ValueError('no stable game level '+str(errors))
