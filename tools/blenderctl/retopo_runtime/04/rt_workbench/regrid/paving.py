"""Fixed-boundary convex quadrangulation on a plane.

Search a visible slit disk, recursively choosing an oriented four-corner
cell and its three child intervals. Re-entrant cells are charged for real
inner support; competing bowed slices can consume several of them at once.
An optional second pass spends an explicit additional point allowance
on whole ribbons without changing the shared interface.
"""
from collections import Counter
import numpy as np


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _visible(loop):
    # Visibility in a slit polygon. A chord cannot leave the interior cone
    # at either endpoint, hit any vertex, or cross any original edge.
    n=len(loop)
    d=loop[None,:,:]-loop[:,None,:]
    tangent=np.roll(loop,-1,axis=0)-loop
    prev=np.roll(tangent,1,axis=0)
    c=_cross(prev,tangent)
    a=_cross(tangent[:,None],d)
    b=_cross(prev[:,None],d)
    eps=1.e-9
    cone=np.where(c[:,None]>=-eps,np.minimum(a,b),np.maximum(a,b))>eps
    valid=cone&cone.T
    # For each chord, reject any non-endpoint on it and all proper crossings.
    same=(np.linalg.norm(d,axis=2)<1.e-9)
    for i in range(n):
        j=np.flatnonzero(valid[i])
        if not len(j):
            continue
        x=_cross(d[i,j,None],d[i,None])
        hit=(np.abs(x)<eps) & ~same[i,None] & ~same[j]
        if np.any(hit):
            hit &= (d[i,None]*d[j]).sum(2)<0
        crossing=(x*np.roll(x,-1,axis=1)<-1.e-15) & ((a[:,i,None]*a[:,j]).T<-1.e-15)
        valid[i,j[np.any(hit|crossing,axis=1)]]=False
    valid &= valid.T.copy()
    idx=np.arange(n)
    valid[idx,np.roll(idx,1)]=valid[idx,np.roll(idx,-1)]=True
    return valid


def _bridge(points,rings,order=0):
    # Deterministic, shortest view bridges for disjoint holes.
    rings=[list(r) for r in rings]
    while len(rings)>1:
        flat=np.array(sum(rings,[]))
        tails=np.array(sum([r[1:]+r[:1] for r in rings],[]))
        nxt=points[tails]-points[flat]
        prev=np.array(sum([r[-1:]+r[:-1] for r in rings],[]))
        ante=points[flat]-points[prev]
        orient=_cross(ante,nxt)
        n=len(rings[0])
        costs=np.linalg.norm(points[flat[:n,None]]-points[flat[None,n:]],axis=2)
        options=[]
        for p in np.argsort(costs.ravel()):
            i,j=divmod(int(p),len(flat)-n)
            j+=n
            a,b=points[flat[[i,j]]]
            d=b-a
            tang=np.stack((d,-d))
            lo=_cross(ante[[i,j]],tang)
            hi=_cross(nxt[[i,j]],tang)
            if np.any(np.where(orient[[i,j]]<0,np.maximum(lo,hi),np.minimum(lo,hi))<1.e-9):
                continue
            x=_cross(d,points[flat]-a)
            y=_cross(d,points[tails]-a)
            u=_cross(nxt,a-points[flat])
            v=_cross(nxt,b-points[flat])
            if np.any((x*y<-1.e-14)&(u*v<-1.e-14)):
                continue
            if np.any((abs(x)<1.e-9) & (((points[flat]-a)*(points[flat]-b)).sum(1)<-1.e-9)):
                continue
            options.append((i,j))
            if len(options)>order:break
        if not options:raise ValueError("no visible hole bridge")
        i,j=options[-1]
        a=rings[0]
        for k,r in enumerate(rings):
            if j<len(r):break
            j-=len(r)
        b=rings.pop(k)
        rings[0]=a[:i+1]+b[j:]+b[:j+1]+a[i:]
    return rings[0]


def _dp(x):
    """Odd index spans contain an even number of corners. Given closing
    edge j->i, test all reachable ordered triples of subintervals with
    split points k and l. At least one diagonal must be internal.
    """
    n=len(x)
    valid=_visible(x)
    d=x[None]-x[:,None]
    e=np.linalg.norm(d,axis=-1)
    cost=np.full((n,n),np.inf)
    split=np.full((n,n,2),-1,np.int32)
    cost[np.arange(n-1),np.arange(1,n)]=0.
    for span in range(3,n,2):
        for i in np.flatnonzero(np.diag(valid,span)).tolist():
            j=i+span
            k=np.flatnonzero(np.isfinite(cost[i,i+1:j-1:2]))*2+i+1
            l=np.flatnonzero(np.isfinite(cost[i+2:j:2,j]))*2+i+2
            if not len(k) or not len(l):continue
            a,b=np.nonzero(np.isfinite(cost[np.ix_(k,l)]))
            if not len(a):continue
            k,l=k[a],l[b]
            s0=_cross(d[j,i],d[i,k])
            s1=_cross(d[i,k],d[k,l])
            s2=_cross(d[k,l],d[l,j])
            s3=_cross(d[l,j],d[j,i])
            simple=((s0>1.e-9)&(s2>1.e-9)&valid[k,j])|((s1>1.e-9)&(s3>1.e-9)&valid[i,l])
            if not np.any(simple):continue
            lengths=np.stack([e[i,k],e[k,l],e[l,j],np.full(len(a),e[j,i])])
            angle=np.stack([s1,s2,s3,s0])/(lengths*np.roll(lengths,-1,axis=0))
            amin=angle.min(0)
            ratio=lengths.max(0)/lengths.min(0)
            val=(amin<1.e-5)*1.e8 + ratio**3 + 12./np.maximum(np.abs(amin),.002)**2
            val+=cost[i,k]+cost[k,l]+cost[l,j]
            val[~simple]=np.inf
            ix=int(val.argmin())
            cost[i,j]=val[ix]
            split[i,j]=k[ix],l[ix]
    if not np.isfinite(cost[0,-1]):raise ValueError("polygon has no unsplit decomposition")
    out=[]
    stack=[(0,n-1)]
    while stack:
        i,j=stack.pop()
        if j==i+1:continue
        k,l=split[i,j]
        out.append([i,k,l,j])
        stack.extend(((i,k),(k,l),(l,j)))
    return np.asarray(out)


def _shape(p):
    e=np.roll(p,-1,axis=-2)-p
    norm=np.linalg.norm(e,axis=-1)
    turn=_cross(e,np.roll(e,-1,axis=-2))
    sine=turn/np.maximum(norm*np.roll(norm,-1,axis=-1),1.e-18)
    return sine.min(axis=-1), norm.max(axis=-1)/np.maximum(norm.min(axis=-1),1.e-9)


def _inset(p):
    """Use the good internal diagonal as a radial kernel. Its endpoints
    lie on one side of the line through the reflex vertex's neighbours.
    Contracting the reflex ray less than the other three rays
    moves that corner into the convex cell without moving any input point.
    """
    e=np.roll(p,-1,axis=0)-p
    i=int(_cross(np.roll(e,1,axis=0),e).argmin())
    a,b,c,d=np.roll(p,-i,axis=0)
    t,base,extra=np.mgrid[.12:.9:10j,.2:.75:7j,.12:.9:6j].reshape(3,-1,1)
    center=t*a+(1-t)*c
    side_a=_cross(d-b,a-b)
    side_center=_cross(d-b,center-b)
    use=(side_center[:,None]<-1.e-10)
    minimum=side_a/np.minimum(-1.e-12,side_center[:,None])
    base=minimum+base*(1-minimum)
    # A->B->C->D CCW: C lies right of directed B->D.
    cut=(side_a-base*side_center[:,None])/np.maximum(side_a-side_center[:,None],1.e-12)
    r=extra*cut
    use &= (r>0.) & (base<1.)
    pts=(1-base[:,None])*p+base[:,None]*center[:,None]
    pts[:,i]=(1-r)*a+r*center
    cells=np.stack((np.broadcast_to(p,pts.shape),np.broadcast_to(np.roll(p,-1,axis=0),pts.shape),
                    np.roll(pts,-1,axis=1),pts),axis=2)
    cells=np.concatenate((cells,pts[:,None]),axis=1)
    low,ratio=_shape(cells)
    v=np.min(low,axis=1)/ratio.max(1)**.65
    v[~use.ravel()]=-1.
    if not (v.max()>0):
        raise ValueError("infeasible radial inset")
    return pts[v.argmax()]


def _resolve(xy,quads):
    out=[]
    points=list(xy)
    for q,bad in zip(quads,_shape(xy[quads])[0]<1.e-5):
        q=list(q)
        if not bad:
            out.append(q)
            continue
        ps=_inset(xy[q])
        inner=list(range(len(points),len(points)+4))
        points.extend(ps)
        out.extend([[q[k-1],q[k],inner[k],inner[k-1]] for k in range(4)])
        out.append(inner)
    return np.array(points), np.array(out)


def _bow(p,i,n,depth):
    a,b=p[i],p[(i+1)%len(p)]
    t=np.arange(1,n+1)[:,None]/(n+1)
    normal=np.array([a[1]-b[1],b[0]-a[0]])
    inner=a+t*(b-a)+normal*(4*t*(1-t)*depth)
    return inner


def _guide(p,order,q):
    """Offer a short bowed chain on a long edge. It absorbs unmatched
    re-entrant boundary segments with one extra point per needed edge.
    The shallow convex segment on the outside keeps the input edge whole.
    """
    low,ratio=_shape(p[q])
    nbad=int((low<1.e-5).sum())
    if not nbad or len(p)>100:
        return p,q
    n=len(p)
    x=p[order]
    length=np.linalg.norm(np.roll(x,-1,axis=0)-x,axis=1)
    # Long edges close to an obstructed face are likely to have spare room.
    centers=p[q[low<1.e-5]].mean(axis=1)
    mid=(x+np.roll(x,-1,axis=0))*.5
    near=np.linalg.norm(mid[:,None]-centers[None],axis=2).min(axis=1)
    rank=length/np.maximum(near,length*.54)
    candidates=np.argsort(-rank)[:4]
    best,bscore=(p,q),(4*nbad,np.inf)
    for k in candidates:
        for count in range(2,min(4*nbad,10),2):
            if count>bscore[0]:break
            y=_bow(x,k,count,.1)
            inner=np.arange(n,n+count)
            chain=np.insert(order,k+1,inner)
            vertices=np.vstack((p,y))
            # No contour beside the endpoints may enter the bowed cap.
            cap=np.r_[order[k],order[(k+1)%n],inner[::-1]]
            z=vertices[cap]
            edge=np.roll(z,-1,axis=0)-z
            if np.any(_cross(edge,np.roll(edge,-1,axis=0))<=1.e-9):
                continue
            others=np.delete(x,[k,(k+1)%n],axis=0)
            if np.any((_cross(edge[None],others[:,None]-z[None])>=-1.e-9).all(axis=1)):
                continue
            if not _simple(vertices[chain]):continue
            try:
                cells=chain[_dp(vertices[chain])]
                capcells=cap[_dp(z)]
            except ValueError:continue
            cells=np.vstack((cells,capcells))
            angle,ratio=_shape(vertices[cells])
            debit=count+4*int((angle<1.e-5).sum())
            score=debit,float(np.sum(ratio**2+1/np.maximum(np.abs(angle),.02)**2))
            if score<bscore:
                best,bscore=(vertices,cells),score
            if bscore[0]<=count:break
    return best


def _simple(p):
    d=np.roll(p,-1,axis=0)-p
    side=_cross(d[:,None],p[None]-p[:,None])
    cuts=side*np.roll(side,-1,axis=1)<-1.e-14
    return not np.any(cuts&cuts.T)


def _ribbons(xy,quads,budget):
    """Enumerate non-branching opposite-edge corridors on the true mesh."""
    nxt={(r[j-1],r[j]):(i,j) for i,r in enumerate(quads.tolist()) for j in range(4)}
    ratio=_shape(xy[quads])[1]
    for seed in np.flatnonzero(ratio>20.):
        q=quads[seed]
        lens=np.linalg.norm(xy[q]-xy[np.roll(q,1)],axis=1)
        j0=int(np.argmax(lens+np.roll(lens,2)))
        for j in (j0,(j0+2)%4):
            path=[]
            indices=[]
            i=seed
            while len(path)<min(budget,12) and i not in indices:
                face=np.roll(quads[i],-j)
                d=np.linalg.norm(xy[face]-xy[np.roll(face,1)],axis=1)
                if d[0]+d[2]<=d[1]+d[3] or (len(path) and ratio[i]<9):break
                path.append(face)
                indices.append(i)
                if ratio[i]>19 and seed<=i and (seed!=i or j==j0):
                    yield tuple(indices),np.array(path)
                pair=nxt.get((face[2],face[1]))
                if pair is None:break
                i,j=pair


def _loss(x):
    s,r=_shape(x)
    bad=np.maximum(.0523-s,0.)
    return np.maximum(r-19.,0.)**2+np.maximum(r-40.,0.)**3+3.e5*bad**2


def _insert(xy,path,bases):
    # Leave the two terminal shared edges whole. Pull both seam ends
    # into the corridor, and let the middle row absorb the longer spans.
    a=xy[np.r_[path[:,0],path[-1,1]]]
    b=xy[np.r_[path[:,3],path[-1,2]]]
    n=len(a)
    t,d,slip,end=bases.T[:, :, None, None]
    m=np.linspace(-.5,.5,n)[None,:,None]*slip
    left=a+(t+m)*(b-a)
    right=b+(d+m)*(a-b)
    for row in (left,right):
        row[:,[0,-1]]+=end*(row[:,[1,-2]]-row[:,[0,-1]])
    axis=np.linspace(0,1,n)[None,:,None]
    left=left[:,:1]+axis*(left[:,-1:]-left[:,:1])
    right=right[:,:1]+axis*(right[:,-1:]-right[:,:1])
    candidates=np.concatenate((np.broadcast_to(a,left.shape),left,right,np.broadcast_to(b,left.shape)),axis=1)
    j=np.arange(n-1)
    cells=np.stack([j,j+1,j+n+1,j+n],axis=1)
    cells=np.vstack((cells,cells+n,cells+2*n,[3*n,0,n,2*n],[n-1,4*n-1,3*n-1,2*n-1]))
    values=candidates[:,cells]
    s,r=_shape(values)
    score=(np.maximum(r-19.,0.)**2+np.maximum(r-40.,0.)**3+3.e5*np.maximum(.0523-s,0.)**2).sum(1)
    score[s.min(1)<.0526]=np.inf
    k=int(score.argmin())
    ids=np.r_[path[:,0],path[-1,1],np.arange(len(xy),len(xy)+2*n),path[:,3],path[-1,2]]
    return score[k],candidates[k,n:3*n],ids[cells]


def _stagger(xy,path,bases):
    # A point in each successive face. The two outer rows terminate
    # one cell apart, so no hanging node is introduced at either end.
    a=xy[np.r_[path[:,0],path[-1,1]]]
    b=xy[np.r_[path[:,3],path[-1,2]]]
    n=len(path)
    t,tilt,pitch=bases.T[:, :, None, None]
    delta=np.linspace(-.5,.5,n)[None,:,None]
    step=np.clip(t+tilt*delta,.02,.98)
    focus=.5-pitch*delta
    left=a[:-1]+focus*(a[1:]-a[:-1])
    right=b[:-1]+focus*(b[1:]-b[:-1])
    h=left+step*(right-left)
    candidates=np.concatenate((np.broadcast_to(a,(len(h),n+1,2)),np.broadcast_to(b,(len(h),n+1,2)),h),axis=1)
    x=np.arange(n+1)
    y=x+n+1
    z=np.arange(n)+2*n+2
    qa=np.stack((x[1:-1],x[2:],z[1:],z[:-1]),axis=1)
    qb=np.stack((y[1:-1],y[:-2],z[:-1],z[1:]),axis=1)
    cells=np.vstack((qa,qb,[y[0],x[0],x[1],z[0]],[x[-1],y[-1],y[-2],z[-1]]))
    values=candidates[:,cells]
    s,r=_shape(values)
    score=(np.maximum(r-19.,0.)**2+np.maximum(r-40.,0.)**3+3.e5*np.maximum(.0523-s,0.)**2).sum(1)
    score[s.min(1)<.0526]=np.inf
    k=int(score.argmin())
    ids=np.r_[path[:,0],path[-1,1],path[:,3],path[-1,2],np.arange(len(xy),len(xy)+n)]
    return score[k],h[k],ids[cells]


def refine(xy,quads,extra):
    """Spend at most extra points, preserving all interface coordinates."""
    if extra<2:return xy,quads
    extra=min(extra,4*len(quads))
    quads=np.asarray(quads,int)
    loss=_loss(xy[quads])
    bases=np.array([(l,l,tilt,end) for l in (.12,.16,.20,.24,.30)
                    for tilt in (-.18,-.12,0.,.12,.18) for end in (.5,.72,.94)])
    chain_bases=np.array([(t,tilt,pitch) for t in (.2,.3,.4,.5,.6,.7,.8)
                          for tilt in (-.85,-.55,-.24,0.,.24) for pitch in (.3,.65,.88)])
    options=[]
    for indices,path in _ribbons(xy,quads,extra):
        if len(path)>1 and 2*(len(path)+1)<=extra and loss[list(indices)].max()>2000:
            score,p,q=_insert(xy,path,bases)
            gain=loss[list(indices)].sum()-score
            if gain>5:options.append((gain,indices,p,q))
        for flip,variant in enumerate((path,path[:,::-1])):
            if len(path)<2:continue
            score,p,q=_stagger(xy[:,::-1] if flip else xy,variant,chain_bases)
            if flip:p,q=p[:,::-1],q[:,::-1]
            gain=loss[list(indices)].sum()-score
            if gain>5:
                options.append((gain,indices,p,q))
    # Opposite-edge paths have at most two neighbours per face. Their
    # conflict graph therefore reduces to intervals on disjoint chains.
    # Choose compatible replacements by cost and remaining point budget.
    links={}
    for gain,indices,p,q in options:
        for a,b in zip(indices,indices[1:]):
            links.setdefault(a,set()).add(b)
            links.setdefault(b,set()).add(a)
    order={}
    for first in sorted(links,key=lambda k:(len(links[k]),k)):
        i=first
        while i not in order:
            order[i]=len(order)
            avail=links[i]-order.keys()
            if not avail:break
            i=min(avail)
    at=[[] for _ in order]
    for j,(_,indices,p,q) in enumerate(options):
        pos=[order[i] for i in indices] if len(indices)>1 else []
        if not pos or max(pos)-min(pos)+1!=len(pos):continue
        at[min(pos)].append(j)
    dp=np.zeros((len(order)+1,extra+1))
    picks=np.full(dp.shape,-1,dtype=int)
    for i in reversed(range(len(order))):
        dp[i]=dp[i+1]
        for j in at[i]:
            gain,indices,p,q=options[j]
            value=gain+dp[i+len(indices),:extra+1-len(p)]
            win=value>dp[i,len(p):]
            dp[i,len(p):][win]=value[win]
            picks[i,len(p):][win]=j
    used=set()
    points=[xy]
    cells=[]
    inserted=0
    i=0
    while i<len(order):
        j=picks[i,extra-inserted]
        if j<0:
            i+=1
            continue
        gain,indices,p,q=options[j]
        i+=len(indices)
        used.update(indices)
        points.append(p)
        cells.append(q+inserted*(q>=len(xy)))
        inserted+=len(p)
    return np.vstack(points),np.vstack([np.delete(quads,sorted(used),axis=0)]+cells)


def _domain(xy,rings):
    to=np.concatenate([np.roll(r,-1) for r in rings])
    d=xy[to]-xy
    if len(np.unique(xy,axis=0))!=len(xy):
        raise ValueError("coincident planar boundary vertices")
    span=xy[None]-xy[:,None]
    side=_cross(d[:,None],span)
    cross=side*side[:,to]<-1.e-14
    contact=(np.abs(side)<1.e-9)&((span*(span-d[:,None])).sum(axis=2)<-1.e-9)
    if np.any(cross&cross.T) or np.any(contact):
        raise ValueError("boundary crossing or touch")
    # Winding is signed. The root encloses all holes exactly once;
    # no pair of holes is nested. An exterior clockwise contour is invalid.
    area=[]
    for i,r in enumerate(rings):
        z=xy[r]-xy[r[0]]
        ar=float(_cross(z,np.roll(z,-1,axis=0)).sum()/2)
        if (ar if i==0 else -ar)<=1.e-10:
            raise ValueError("expected CCW exterior and CW holes")
        area.append(ar)
        for j,other in enumerate(rings):
            if i==j:continue
            k=other[0]
            above=xy[r,1]>xy[k,1]
            through=(above!=np.roll(above,-1))&(side[r,k]*d[r,1]>0)
            if bool(int(through.sum())%2)!=(i==0):
                raise ValueError("invalid nesting of planar loops")
    return sum(area)


def _validate(points,q,n,rings,expected):
    if (not np.isfinite(points).all() or len(np.unique(points,axis=0))!=len(points)
            or len(q)!=n//2+len(rings)-2+len(points)-n
            or len(np.unique(q))!=len(points)):
        raise ValueError("invalid planar point or face count")
    a=points[q]
    d=np.roll(a,-1,axis=1)-a
    turns=_cross(d,np.roll(d,-1,axis=1))
    if turns.min()<=1.e-10 or _shape(a)[0].min()<=1.e-6:
        raise ValueError("non-convex or degenerate planar cell")
    if not np.isclose(turns.sum()/4,expected,atol=1.e-8,rtol=1.e-9):
        raise ValueError("planar area mismatch")
    edges=Counter((a,b) for row in q.tolist() for a,b in zip(row,row[1:]+row[:1]))
    for r in rings:
        for a,b in zip(r,np.roll(r,-1)):
            if edges[a,b]!=1 or (b,a) in edges:
                raise ValueError("boundary changed")
            del edges[a,b]
    if any(count!=1 or (b,a) not in edges for (a,b),count in edges.items()):
        raise ValueError("internal edge mismatch")


def pave(loops,extra=0):
    """Return (points, quads), retaining the input vertices as a prefix.
    The CCW exterior and CW holes omit closing duplicates. The sum of
    their edge counts must be even. Extra is an optional allowance for
    quality improvements beyond the constructive plan's actual cost.
    """
    if not isinstance(extra,(int,np.integer)) or extra<0:
        raise ValueError("invalid planar point budget")
    if not len(loops) or min(map(len,loops))<3 or sum(map(len,loops))%2:
        raise ValueError("missing planar boundary or odd edge count")
    xy=np.asarray(np.vstack(loops),float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():
        raise ValueError("invalid planar coordinates")
    rings=np.split(np.arange(len(xy)),np.cumsum(list(map(len,loops)))[:-1])
    expected=_domain(xy,rings)
    n=len(xy)
    seq=np.asarray(_bridge(xy,rings))
    q=seq[_dp(xy[seq])]
    if len(loops)==1:xy,q=_guide(xy,seq,q)
    points,q=refine(*_resolve(xy,q),extra)
    _validate(points,q,n,rings,expected)
    return points,q
