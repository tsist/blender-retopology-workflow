"""Runtime only. Price progressive surface disks in source space, then replay.

Vertices of the control cage are never derived from these triangles. No file,
case, identity or user gauge enters the planner. Units: millimetres.
"""
from itertools import combinations
import numpy as np
from ..regrid import source, bands, features
from ..v3 import tiers

def _dot(a,b):
    return np.einsum("...i,...i->...",a,b)

def _disk(x,condition=True):
    """Minimax triangulation of a star domain, vectorized over equal valence.

    The height residual between two PL graphs is affine on the intersection
    of an old and a new triangle. Its absolute maximum lies on a corner of that
    intersection: boundary vertex, old centre or spoke/diagonal intersection.
    Do not approximate a distant part of the surface by a single tangent plane.
    """
    m,d,_=x.shape
    edge=np.roll(x,-1,1)
    n=np.cross(x,edge)
    n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1.e-30)
    z=n.sum(1)
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-30)
    h=_dot(x,z[:,None])
    c=_dot(np.cross(x[:,:,None],x[:,None]),z[:,None,None])
    j=np.arange(d)
    w=c[:,j,(j+1)%d]
    turn=np.arctan2(w,_dot(x,edge)-h*np.roll(h,-1,1)).sum(1)
    valid=(w.min(1)>1.e-10)&(turn<3*np.pi)
    # Solve s * spoke = (1-u) * a + u * b in the projection.
    den=c[:,:,None,:]-c[:,:,:,None]
    with np.errstate(divide='ignore',invalid='ignore'):
        s=c[:,None]/den
        u=c.swapaxes(1,2)[:,:,:,None]/den
        inner=(s>=-1.e-9)&(s<=1+1.e-9)&(u>=-1.e-9)&(u<=1+1.e-9)
        dh=s*h[:,:,None,None]-(1-u)*h[:,None,:,None]-u*h[:,None,None,:]
    crossing=np.where(inner,np.abs(dh),0.).max(1)
    crossing[:,j,(j+1)%d]=crossing[:,j,j-1]=0.
    # Every ordered interval is solved once. A valid triangle and its two
    # children partition that interval, with no requirement of a fan root.
    abc=np.asarray(list(combinations(range(d),3)))
    a,b,e=abc.T
    A,B,E=c[:,b,e],c[:,e,a],c[:,a,b]
    area=A+B+E
    present=(A>=-1.e-10)&(B>=-1.e-10)&(E>=-1.e-10)
    residual=np.abs(A*h[:,a]+B*h[:,b]+E*h[:,e])/np.maximum(area,1.e-20)
    err=np.maximum.reduce([np.where(present,residual,0.),crossing[:,a,b],
                           crossing[:,b,e],crossing[:,e,a]])
    ab=x[:,b]-x[:,a]
    ae=x[:,e]-x[:,a]
    k=np.cross(ab,ae)
    norm=np.linalg.norm(k,axis=2)
    squared=np.maximum.reduce([_dot(ab,ab),_dot(ae,ae),_dot(ae-ab,ae-ab)])
    aspect=squared/np.maximum(area,1.e-20)
    # A small normal offset can imply a large section error. Scale by
    # directional incidence at both ends, excluding coplanar zero motion.
    if condition:
        # Re-evaluate the PL overlay in all three section projections.
        # Only one-to-one support changes may consume intersection budget.
        # A grazing graph may fold under a projection even when its change
        # is tiny. Retain a separate submicron intrinsic reserve there.
        # This is a heuristic, not an all-direction distance certificate.
        intrinsic=err
        for g in range(3):
            u,v=x[:,:, (g+1)%3],x[:,:, (g+2)%3]
            section=u[:,:,None]*v[:,None,:]-v[:,:,None]*u[:,None,:]
            signed=section[:,j,(j+1)%d]
            orient=np.sign(signed.sum(1))
            section*=orient[:,None,None]
            graph=(signed*orient[:,None]>1.e-11).all(1)
            den=section[:,:,None,:]-section[:,:,:,None]
            height=x[:,:,g]
            with np.errstate(divide='ignore',invalid='ignore'):
                s=section[:,None]/den
                r=section.swapaxes(1,2)[:,:,:,None]/den
                inner=(s>=-1.e-9)&(s<=1+1.e-9)&(r>=-1.e-9)&(r<=1+1.e-9)
                dh=s*height[:,:,None,None]-(1-r)*height[:,None,:,None]-r*height[:,None,None,:]
            cell=np.where(inner,np.abs(dh),0.).max(1)
            cell[:,j,(j+1)%d]=cell[:,j,j-1]=0.
            aa,bb,cc=section[:,b,e],section[:,e,a],section[:,a,b]
            weight=aa+bb+cc
            centre=(aa>=-1.e-10)&(bb>=-1.e-10)&(cc>=-1.e-10)
            peak=np.abs(aa*height[:,a]+bb*height[:,b]+cc*height[:,e])/np.maximum(weight,1.e-20)
            err1=np.maximum.reduce([np.where(centre,peak,0.),cell[:,a,b],cell[:,b,e],cell[:,e,a]])
            cost=np.where(graph[:,None]&(weight>1.e-11),err1,np.inf)
            err=np.where(intrinsic<.00072,err,np.maximum(err,cost))
    allowed=(area>1.e-9)&(area>.08*norm)&(aspect<1.e5)&valid[:,None]
    base=np.where(allowed,err+aspect*1.e-11,np.inf)
    # Right/left child intervals share an actual diagonal, not independent
    # virtual edges. Triangles can connect three non-adjacent boundary nodes.
    ix=np.zeros((d,d,d),int)
    ix[a,b,e]=np.arange(len(a))
    costs=np.zeros((m,d,d))
    via=np.zeros((m,d,d),np.int8)
    for span in range(2,d):
        i=np.arange(d-span)
        j=i+span
        mids=i[:,None]+np.arange(1,span)
        test=np.maximum(np.maximum(costs[:,i[:,None],mids],costs[:,mids,j[:,None]]),
                        base[:,ix[i[:,None],mids,j[:,None]]])
        costs[:,i,j]=test.min(2)
        via[:,i,j]=test.argmin(2)+i+1
    return costs[:,0,-1],via

def _decode(path,via):
    stack=[(0,len(path)-1)]
    faces=[]
    edges=[]
    while stack:
        a,b=stack.pop()
        m=int(via[a,b])
        faces.append((path[a],path[m],path[b]))
        for i,j in ((a,m),(m,b)):
            if j>i+1:
                stack.append((i,j))
                edges.append((min(path[i],path[j]),max(path[i],path[j])))
    return faces,edges

def _offers(v,links,dirty,pins,reserve,limit,condition):
    bins={}
    for i in sorted(dirty):
        ring=links[i]
        d=len(ring)
        if pins[i] or d<3 or d>16:continue
        j=next(iter(ring))
        path=[]
        faces=[]
        for _ in ring:
            path.append(j)
            j,f=ring[j]
            faces.append(f)
        if path[0]!=j or len(set(path))!=d:continue
        bins.setdefault(d,[]).append((i,path,faces))
    for d,items in sorted(bins.items()):
        count=1+310000//d**3
        for start in range(0,len(items),count):
            ids,path,faces=map(np.asarray,zip(*items[start:start+count]))
            cost,via=_disk(v[path]-v[ids,None],condition)
            cost+=reserve[faces].max(1)
            for j in np.flatnonzero(cost<limit).tolist():
                row=path[j].tolist()
                born,chords=_decode(row,via[j])
                if any(b in links[a] for a,b in chords):continue
                yield (float(cost[j]),int(ids[j]),row,faces[j].tolist(),born,chords)

def _batches(v,t,pins,limit=.0043,condition=True):
    # Face slots stay stable. Each record contains the exact addresses of the
    # old disk and d-2 replacement triangles; its Euler price is always -2T.
    links=tiers._links(len(v),t)
    dirty=set(range(len(v)))
    reserve=np.zeros(len(t))
    batches=[]
    pending={}
    for wave in range(48):
        for i in dirty:pending.pop(i,None)
        for row in _offers(v,links,dirty,pins,reserve,limit,condition):
            pending[row[1]]=row
        batch=[]
        changed=set()
        used=set()
        charge={}
        for err,i,path,old,born,edges in sorted(pending.values()):
            if i in used or changed.intersection(edges) or any(b in links[a] for a,b in edges):continue
            ends={a for edge in edges for a in edge}
            lose=[k for k in path if k not in ends]
            if any(len(links[k])<=3+charge.get(k,0) for k in lose):continue
            for k in lose:charge[k]=charge.get(k,0)+1
            changed.update(edges)
            used.update(path)
            batch.append((i,path,old,born,err))
        if not batch:break
        dirty=used
        for i,path,old,born,err in batch:
            links[i].clear()
            for k in path:del links[k][i]
            for idx,(a,b,c) in zip(old,born):
                links[a][b]=c,idx
                links[b][c]=a,idx
                links[c][a]=b,idx
                reserve[idx]=err
            pending.pop(i,None)
        batches.append(batch)
    return batches

def _apply(v,t,waves,n,jobs,rot,center):
    f=t.copy()
    active=np.ones(len(t),bool)
    for batch in waves:
        if n<=0:break
        for _,_,old,born,_ in batch[:n]:
            source.need(active[old].all(),'expired dynamic disk')
            f[old[:-2]]=born
            active[old[-2:]]=False
        n-=len(batch)
    source.need(n<=0,'overspent dynamic disk plan')
    if not jobs:return tiers._compact(v,f[active])
    index=np.cumsum(active)-1
    walls=[(reg,index[ids],flip,meta) for reg,ids,flip,meta in jobs]
    p=(v-center)@rot
    x,ft=tiers._ruled(p,f[active],walls)
    moved=(p!=x).any(1)
    out=v.copy()
    out[moved]=x[moved]@rot.T+center
    return tiers._compact(out,ft)

def _plan(v,t,top_T,limit=.00435,condition=True):
    from . import level_bore
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    rot=tiers._frame(v,t)
    center=v.mean(0)
    p=(v-center)@rot
    jobs,pins=level_bore.jobs(p,t)
    axial=bands.stacks(v,t,features.circles(v,t))
    if axial:
        # Two opposing profiles may each pass radius/diameter constraints,
        # yet exhaust a shared thickness allowance when used simultaneously.
        # Price actual co-oriented ruled sections, largest savings first.
        from ..v2 import chords
        lines=chords.prepare(v,t,len(t))
        offers=[]
        for axis in range(3):
            for x,rows,ids,anchor in tiers._paths(p,t,axis):
                try:
                    job=tiers._sweep(p,t,axis,x,rows,ids,anchor,.00974)
                except (ArithmeticError,ValueError,IndexError,np.linalg.LinAlgError):
                    continue
                if job:offers.append(job)
        for job in sorted(offers,key=lambda r:-r[-1]['delta_V']):
            rim=np.concatenate([r[0] for r in job[0]])
            if pins[rim].any() or not tiers._compatible(p,t,jobs+[job]):continue
            q,f=tiers._ruled(p,t,jobs+[job])
            y=(q@rot.T+center).astype('f').astype(float)
            xyz=(.001*y).astype('f').astype(float)*1000.
            check=chords.check(lines,xyz,f)
            if not check['within'] or check['peak_mm']>.00984:continue
            job[-1]['joint_wall_mm']=check['peak_mm']
            jobs.append(job)
            pins[rim]=True
        condition=False
        limit=.0063
    pins[t[pins[t].any(1)]]=True
    waves=_batches(v,t,pins,limit,condition)
    count=sum(map(len,waves))
    # For a shell lacking two projected edits, retain only the stricter
    # intrinsic overlay cap. Directional checks are still required in QA.
    if count<2 and len(jobs)<2:
        more=_batches(v,t,pins,.0044,False)
        if sum(map(len,more))>count:
            count=sum(map(len,more))
            waves=more
            condition=False
            limit=.0044
    book=tiers._budget(len(t),top_T,count,jobs)
    T=[int(n) for n,_,_ in book]
    targets=[3*min(int(top_T),len(t))//4,3*T[0]//4]
    steps=[dict(T=val,target_T=target,gap_T=val-target,disks=n,surfaces=list(ids))
           for (val,ids,n),target in zip(book,targets)]
    nonfan=sum(1 for wave in waves for _,_,_,born,_ in wave
               if not set.intersection(*(set(face) for face in born)))
    record=dict(nonfan_disks=nonfan,grazing_reserve_mm=.00072 if condition else None,T=T,target_T=targets,levels=steps,source_T=len(t),top_T=int(top_T),
                waves=list(map(len,waves)),patch_mm=limit,incidence=condition,
                surfaces=[a[-1] for a in jobs],
                method='progressive minimax projected disks + shared wall subsets')
    return record,(v,t,waves,steps,jobs,rot,center)

def plan(v,t,top_T):
    source.need(int(top_T)>0,'nonpositive control cost')
    return _plan(v,t,int(top_T))

def emit(state):
    v,t,waves,steps,jobs,rot,center=state
    result=[]
    for row in steps:
        p,f=_apply(v,t,waves,row['disks'],[jobs[k] for k in row['surfaces']],rot,center)
        source.need(len(f)==row['T'] and source.shell(p,f)['chi']==len(v)-len(t)//2,
                    'runtime disk budget or topology changed')
        result.append((p,f,dict(row)))
    return result
