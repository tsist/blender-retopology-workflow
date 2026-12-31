"""Plan a periodic sweep on source-face charts, with one cyclic station schedule.

No intermediate triangle mesh is generated.  Opposite boundaries of every
annular chart must agree on direction, sampling count and cyclic transport.
"""
import numpy as np
from ..regrid import construct, regions
from ..regrid.source import need


def _norm(x):
    return np.linalg.norm(x,axis=-1)


def _transport(v,left,band):
    # Unroll the new frontier in opposite orientation to the current rim.
    arcs=regions.perimeter(band.tolist())
    need(len(arcs)==2, 'sweep front is not annular')
    row=next((r for r in arcs if left[0] not in r),None)
    need(row is not None and len(row)==len(left),'sweep changes edge count')
    edges={(int(a),int(b)) for z in band.tolist() for a,b in zip(z,z[1:]+z[:1])}
    if (int(left[0]),int(left[1])) in edges:row.reverse()
    choices=[]
    for k,i in enumerate(row):
        if (int(left[0]),i) not in edges and (i,int(left[0])) not in edges:continue
        r=np.array(row[k:]+row[:k])
        if not all((a,b) in edges or (b,a) in edges for a,b in zip(left.tolist(),r.tolist())):continue
        diag=np.array([((a,b) in edges or (b,a) in edges) for a,b in zip(left.tolist(),np.roll(r,-1).tolist())])
        if any(((a,b) in edges or (b,a) in edges)==d for a,b,d in zip(np.roll(left,-1).tolist(),r.tolist(),diag)):continue
        choices.append((float(np.mean(_norm(v[r]-v[left])**2)),r,diag))
    need(choices,'no continuous correspondence between stations')
    _,right,diag=min(choices,key=lambda z:z[0])
    return right,diag


def _grid(v,t,g):
    need(len(g.arcs)>=2 and all(len(g.paths[i])==len(g.edges[i])==2 for i in g.faces),'expected cycle of swept annuli')
    n=len(next(iter(g.arcs.values())))-1
    need(n>=4 and all(len(a)==n+1 and a[0]==a[-1] for a in g.arcs.values()),'unequal annular sections')
    edge=min(g.arcs)
    index=g.owners[edge][0]
    visited=set()
    row=np.array(g.arcs[edge][:-1])
    rows=[]
    diagonals=[]
    stops=[]
    while index not in visited:
        visited.add(index)
        stops.append(len(rows))
        e=next(k for k in g.edges[index] if k!=edge)
        f=t[g.faces[index]]
        while len(f):
            current=np.isin(f,row).any(1)
            need(current.sum()==2*n,'sweep row bifurcation')
            rows.append(row)
            row,cross=_transport(v,row,f[current])
            diagonals.append(cross)
            f=f[~current]
        need(set(g.arcs[e])==set(row),'front misses shared section')
        index=g.other(index,e)
        edge=e
    need(len(visited)==len(g.faces) and np.array_equal(row,rows[0]),'nontrivial seam transport')
    rows=np.asarray(rows)
    need(rows.size==len(v)==len(np.unique(rows)),'incomplete sweep')
    return rows,np.asarray(diagonals),stops


def _trace(v,t):
    need(len(v)*2==len(t),'sweep requires toroidal shell')
    return _grid(v,t,regions.Partition(v,t,0))


def _overlay(x,d,a,b):
    """Bidirectional distance bound by overlay in a shared parameter strip.

    Each original isoline joins left station parameter s to right parameter t.
    On either side parameters increase strictly. Split at all intersections
    with the candidate diagonal. A difference of affine maps attains maximum
    norm at a vertex on each polygon of that overlay.
    """
    span=b-a
    den=(span*span).sum(1)
    if den.min()<1.e-18:return None
    s=((x-a)*span).sum(2)/den
    s[0]=0
    s[-1]=1
    if np.diff(s,axis=0).min()<=0:return None
    points=_norm(x-a-s[:,:,None]*span).max(0)
    errors=np.maximum(points,np.roll(points,-1))
    left=np.vstack([x[1:-1],np.where(d[:,:,None],x[:-1],x[1:])])
    right=np.roll(np.vstack([x[1:-1],np.where(np.roll(d,1,1)[:,:,None],x[1:],x[:-1])]),-1,1)
    sl=np.vstack([s[1:-1],np.where(d,s[:-1],s[1:])])
    sr=np.vstack([np.roll(s[1:-1],-1,1),np.where(d,np.roll(s[1:],-1,1),np.roll(s[:-1],-1,1))])
    # Use a planar projection of each target cell, not a unit
    # rectangle. Tapered strips otherwise cause spurious tangential error.
    roll=lambda a: np.roll(a,-1,axis=0)
    normal=np.cross(roll(b)-a,b-roll(a))
    twice=lambda u,v: (np.cross(u,v)*normal).sum(-1)
    left_p=sl[:,:,None]*span+a
    right_p=sr[:,:,None]*roll(span)+roll(a)
    cost=[]
    for p,q in [(a,roll(b)),(b,roll(a))]:
        side_l=twice(left_p-p,q-p)
        side_r=twice(right_p-p,q-p)
        den=side_l-side_r
        u=np.divide(side_l,den,out=np.zeros_like(den),where=abs(den)>1.e-30)
        chord=twice(left_p-p,right_p-left_p)
        w=np.divide(chord,den,out=np.zeros_like(den),where=abs(den)>1.e-30)
        delta=left-p+(right-left)*u[:,:,None]-(q-p)*w[:,:,None]
        cost.append(np.maximum(errors,_norm(delta).max(0)))
    return np.minimum(*cost),cost[0]<=cost[1]



def _strip(x,d,tol):
    a,b=x[0],x[-1]
    shift=lambda a:np.roll(a,-1,0)
    if len(x)==2:
        error=np.zeros(len(a))
        diag=d[0]
    else:
        probe=_overlay(x,d,a,b)
        if probe is None:return
        error,diag=probe
        if error.max()>tol:return
    # Reject folded or degenerate strip parameterizations in the common
    # projection. Score only this abstract transition; no mesh is emitted.
    points=np.stack((a,shift(a),shift(b),b),axis=1)
    edges=np.roll(points,-1,axis=1)-points
    normal=np.cross(shift(b)-a,b-shift(a))
    turns=(np.cross(edges,np.roll(edges,-1,axis=1))*normal[:,None]).sum(2)
    if turns.min()<=0:return
    lengths=_norm(edges)
    ratio=lengths.max(1)/lengths.min(1)
    area=_norm(normal)*.5
    across=(lengths[:,0]+lengths[:,2])*.5
    along=(lengths[:,1]+lengths[:,3])*.5
    # Area-integrated squared displacement, with extra cost for elongating
    # along the coarsening direction. The reference aspect is sqrt(20).
    risk=np.sum(area*error**2*(1+(along/across)**2/20))
    twist=abs((normal*(shift(b)-b-shift(a)+a)).sum(1))/(8*area)
    return dict(diagonal=diag,risk=float(risk),peak=float(error.max()),long=int((ratio>20).sum()),
                worst=float(ratio.max()),twist=float(twist.max()),high_twist=int((twist>tol).sum()))


def _schedule(x,d,tol,cap):
    n=len(x)-1
    history=[{} for i in range(n+1)]
    history[0][0]=(0.,0,0.,None)
    for i in range(n):
        for j in range(i+1,min(n,i+32)+1):
            trial=_strip(x[i:j+1],d[i:j],tol)
            # Bounded search on each frontier: stop on the first infeasible
            # extension. Its best result is not a global impossibility proof.
            if not trial:break
            for k,(risk,count,peak,_) in history[i].items():
                item=(risk+trial['risk'],count+trial['long'],max(peak,trial['worst']))
                prior=history[j].get(k+1)
                if prior is None or item<prior[:3]:
                    history[j][k+1]=(*item,(i,trial))
    legal=[k for k in history[n] if k>=4]
    need(legal,'no convex cyclic schedule')
    count=min(legal,key=lambda k:(max(0,k-cap),history[n][k][:3],k))
    path=[]
    i=n
    for k in range(count,0,-1):
        prev,trial=history[i][k][3]
        path.append((prev,i,trial))
        i=prev
    return path[::-1],min(legal)


def plan(v,t,*,tol=.00998,capQ=None,protect=False):
    """Allocate a complete periodic strip network before building any faces."""
    v=np.asarray(v,float)
    t=np.asarray(t)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() and len(v)>0 and
         t.ndim==2 and t.shape[1]==3 and t.dtype.kind in 'iu' and len(t)>0 and
         t.min()>=0 and t.max()<len(v),'invalid sweep geometry')
    need(0<tol<=.01,'sweep tolerance must preserve the precision contract')
    try:
        grid,d,stops=_trace(v,t)
    except (KeyError,IndexError,StopIteration) as exc:
        raise ValueError('incomplete swept shell') from exc
    n,m=grid.shape
    cap=min(len(v)*4//5,len(t)*2//5) if capQ is None else int(capQ)
    x=v[grid]
    prev=np.roll(x,1,axis=0)
    chord=np.roll(x,-1,axis=0)-prev
    alpha=np.clip(((x-prev)*chord).sum(2)/np.maximum((chord*chord).sum(2),1.e-18),0.,1.)
    pivot=int(_norm(x-prev-alpha[:,:,None]*chord).max(1).argmax())
    index=(np.arange(n+1)+pivot)%n
    path,minimum=_schedule(x[index],d[index[:-1]],tol,cap//m)
    rows=[int(index[a]) for a,b,z in path]
    Q=len(rows)*m
    log=[dict(start=int(index[a]),span=b-a,**{k:w for k,w in z.items() if k!='diagonal'})
         for a,b,z in path]
    report=dict(method='annular-sweep',V=Q,Q=Q,capQ=cap,within_budget=Q<=cap,
                annuli=len(stops),source_stations=n,source_interfaces=stops,section_count=m,
                stations=len(rows),min_Q_on_frontier=minimum*m,
                max_control_bound_mm=max(z['peak'] for z in log),tolerance_mm=tol,
                long=sum(z['long'] for z in log),worst_ratio=max(z['worst'] for z in log),
                high_twist=sum(z['high_twist'] for z in log),cc_center_risk_mm=max(z['twist'] for z in log),
                control_diagonal='02',log=log)
    state=dict(stations=x[rows],diagonal=np.stack([z['diagonal'] for a,b,z in path]),Q=Q)
    if protect:
        extra,mask=_loops(state['stations'],tol)
        state.update(mask=mask,Q=Q+extra)
        report['pre_support_bound_mm']=report.pop('max_control_bound_mm')
        report.update(V=Q+extra,Q=Q+extra,within_budget=Q+extra<=cap,
                      added_for_twist=extra,quality_stage='before support',method='annular-sweep-supported')
    return report,state


def emit(state):
    stations=state['stations']
    p=stations.reshape(-1,3).copy()
    grid=np.arange(len(p)).reshape(stations.shape[:2])
    nxt=np.roll(grid,-1,axis=0)
    faces=np.stack((grid,np.roll(grid,-1,axis=1),np.roll(nxt,-1,axis=1),nxt),axis=-1)
    flip=~state['diagonal']
    faces[flip]=np.roll(faces[flip],-1,axis=1)
    if 'mask' in state:
        p,faces=_support(stations,state['diagonal'],state['mask'])
    q=construct.orient(p,faces.reshape(-1,4))
    need(len(q)==len(p)==state['Q'],'sweep budget mismatch')
    return p,q,[]


def _loops(x,tol):
    # Pair neighbouring rows. A strip of high twist gets a closed dual loop
    # with turns one cell beyond its ends. No hanging nodes or global splits.
    n,m=x.shape[:2]
    need(n%2==0,'paired twist loops need even station count')
    h=np.roll(x,-1,axis=0)
    r=np.roll(x,-1,axis=1)
    f=np.roll(h,-1,axis=1)
    norm=np.cross(h-r,f-x)
    twist=abs((norm*(f-h-r+x)).sum(2))/(4*_norm(norm))
    choices=[]
    for phase in range(2):
        mask=np.zeros((n,m,4),bool)
        for k in range(phase,n,2):
            i,j=k,(k+1)%n
            active=np.maximum(twist[i],twist[j])>tol
            if not active.any():continue
            # Close isolated one-cell gaps before routing loop corners.
            active|=np.roll(active,1)&np.roll(active,-1)
            for row in (i,j):
                mask[row,:,1]=active|np.roll(active,-1)
                mask[row,:,3]=np.roll(mask[row,:,1],1)
            corners=mask[i,:,1]^mask[i,:,3]
            mask[i,:,2]=corners
            mask[j,:,0]=corners
        count=mask.sum(2)
        need(np.all((count==2)|(count==0)),'twist loop branches')
        cost=int((count>0).sum()*2+(mask[:,:,1]&mask[:,:,3]).sum())
        choices.append((cost,mask))
    return min(choices,key=lambda a:a[0])


def _support(x,diag,mask):
    # Opposite splits make two additional interior points straddling the
    # diagonal, with a turning three-quad chart at each return. Point weights
    # are affine on one of the source control facets.
    n,m=x.shape[:2]
    p=list(x.reshape(-1,3))
    q=[]
    mids={}
    def add(point):
        p.append(point)
        return len(p)-1
    def midpoint(a,b):
        key=tuple(sorted((a,b)))
        if key not in mids:mids[key]=add(.5*(p[a]+p[b]))
        return mids[key]
    for i in range(n):
        for j in range(m):
            a=i*m+j
            c=((i+1)%n)*m+(j+1)%m
            ids=[a,i*m+(j+1)%m,c,((i+1)%n)*m+j]
            if not diag[i,j]:a,c=ids[1],ids[3]
            axes=mask[i,j]
            if not axes.any():
                q.append(ids if diag[i,j] else ids[1:]+ids[:1])
            elif axes[1] and axes[3]:
                b,d=(ids[3],ids[1]) if diag[i,j] else (ids[2],ids[0])
                u,w=midpoint(a,b),midpoint(c,d)
                h=add(.30*p[a]+.65*p[c]+.05*p[b])
                l=add(.65*p[a]+.30*p[c]+.05*p[d])
                q.extend([[u,b,c,h],[w,d,a,l],[c,w,l,h],[a,u,h,l]])
            else:
                center=add((p[a]+p[c])*.5)
                k=next(k for k in range(4) if axes[k] and axes[k-1])
                a,b,c,d=ids[k:]+ids[:k]
                u,w=midpoint(a,b),midpoint(a,d)
                q.extend([[a,u,center,w],[center,u,b,c],[center,c,d,w]])
    return np.asarray(p),np.asarray(q)
