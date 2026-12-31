"""Re-fit a chamfered exterior using the actual oriented STL strip in three rows."""
import numpy as np
from .source import need


def _dot(a,b):
    return (a*b).sum(-1)


def _norm(a):
    return np.linalg.norm(a,axis=-1)


def _direction(a):
    length=_norm(a)
    need((length>1e-12).all(),"degenerate chamfer direction")
    return a/length[...,None]


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _rail(poly, shift, steps, first, bound):
    """Generate free knots and feasible spans, checking all intervening STL corners."""
    arc=poly[:,:2]
    s=np.arange(steps*first,steps*(len(arc)-1-first)+1)/steps
    k=np.minimum(s.astype(int),len(arc)-2)
    delta=np.diff(arc,axis=0)
    unit=_direction(delta)
    turn=_cross(unit[:-1],unit[1:])
    signs=np.r_[turn[0],turn,turn[-1]]
    # Follow the exterior of each curved span; the sign reverses in concave regions.
    t=np.column_stack((unit[:,1],-unit[:,0]))
    normal=t[k].copy()
    mask=(s==k)&(k>0)
    normal[mask]=_direction(t[k[mask]]+t[k[mask]-1])
    side=np.sign(np.interp(s,np.arange(len(arc)),signs))
    offset=normal*side[:,None]*shift
    offset[[0,-1]]=0
    xy=arc[k]+delta[k]*(s-k)[:,None]+offset
    cl=np.array([(i,j) for i in range(len(s)) for j in range(i+1,min(i+1+steps*4,len(s))) if s[j]-s[i]>=.49])
    i,j=cl.T
    ax=_direction(xy[j]-xy[i])
    err=np.full(len(i),0.)
    for m in range(1,5):
        p=k[i]+m
        hit=p<s[j]
        z=arc[p[hit]]-xy[i[hit]]
        err[hit]=np.maximum(err[hit],abs(_cross(ax[hit],z)))
    ok=err<=bound
    points=np.column_stack((xy, np.full(len(xy),poly[0,2])))
    return points,s,cl[ok]


def _strip(v,f,chains):
    """Collect actual diagonal edges between the two rings and identify cut-end vertices."""
    _,b,c=chains
    lb={x:i for i,x in enumerate(b)}
    lc={x:i for i,x in enumerate(c)}
    seam=set()
    fans=[set() for _ in (0,1)]
    for tri in f.tolist():
        for x in tri:
            if x in lb:
                for y in tri:
                    if y in lc:
                        seam.add((lb[x],lc[y]))
        for k,i in enumerate((0,-1)):
            if c[i] in tri and c[1 if not k else -2] in tri:
                for x in tri:
                    if v[b[0],2]<v[x,2]<v[c[0],2]:
                        fans[k].add(x)
    need(all(len(x)==1 for x in fans),'expected an intermediate chamfer vertex at each cut end')
    need(seam,'no connecting bevel diagonals')
    return np.array(sorted(seam)),v[[next(iter(x)) for x in fans]]


def _crossings(mid,top,bevel,m,n,station):
    # At the intersection of two diagonals in the (station,z) projection, measure
    # the non-planarity in the remaining transverse direction.
    tangent=_direction(m[:,1]-m[:,0])
    axes=np.stack((tangent, np.column_stack((-tangent[:,1],tangent[:,0]))),axis=2)
    bidx=np.searchsorted(bevel[:,0],np.clip(np.round(station).astype(int),0,len(mid)-1))
    idx=np.clip(bidx[:,None]+np.arange(-6,14),0,len(bevel)-1)
    bottom=mid[bevel[idx,0],:2]
    upper=top[bevel[idx,1],:2]
    # ml,mr,nl,nr: coordinates of the STL cross-edge relative to candidate corners.
    ml=(bottom-m[:,0,None,:])@axes
    mr=(bottom-m[:,1,None,:])@axes
    nl=(upper-n[:,0,None,:])@axes
    nr=(upper-n[:,1,None,:])@axes

    def crossing(a,b):
        a0,a1=a[...,0],a[...,1]
        b0,b1=b[...,0],b[...,1]
        inside=a0*b0<=0
        t=np.divide(a0,a0-b0,out=np.zeros_like(a0),where=inside&(a0!=b0))
        return np.max(np.where(inside,abs(a1+t*(b1-a1)),0),axis=1)
    ruling=np.maximum(crossing(ml,nl),crossing(mr,nr))
    forward=crossing(ml,nr)
    reverse=crossing(mr,nl)
    # Screening approximation; true 3D distances are checked after assembly.
    # Vertex positions in a fully creased Catmull-Clark grid lie on the ruled
    # bilinear surface. Check all source crossings on every 1/4 isoparameter line.
    cc=ruling.copy()
    for t in (.25,.5,.75):
        cc=np.maximum(cc,crossing(ml*(1-t)+mr*t,nl*(1-t)+nr*t))
        cc=np.maximum(cc,crossing(ml*(1-t)+nl*t,mr*(1-t)+nr*t))
    # Diagonal edges can deviate from each bilinear subcell by up to 1/64 twist.
    twist=abs(_cross(tangent,n[:,1]-n[:,0]))/64
    return np.maximum(np.maximum(np.minimum(forward,reverse),ruling),cc+twist), forward<=reverse


def _walk(mid,top,bevel,nt=2,shift=.0097,bound=.0133):
    """Shortest monotone path in the graph of admissible paired stations.

    Straight spans can bridge up to four input edges. Both directions of a
    control diagonal are tried. Horizontal projected offsets on a chamfer may
    exceed its normal error; only the final triangle tests decide 3D fit.
    """
    b,s,bs=_rail(mid,.00964,6,1,.00980)
    c,t,ct=_rail(top,shift,nt,2,bound)
    width=_norm(mid[bevel[:,0]]-top[bevel[:,1]]).min()
    near=_norm(b[:,None,:2]-c[None,:,:2])<2*width
    i,j=bs.T
    k,l=ct.T
    h,g=np.where(near[i[:,None],k]&near[j[:,None],l])
    u,w=bs[h].T
    x,y=ct[g].T
    # Bound memory use while evaluating the possible quad spans.
    error=np.empty(len(h))
    forward=np.empty(len(h),bool)
    for start in range(0,len(h),2048):
        sl=slice(start,start+2048)
        error[sl],forward[sl]=_crossings(mid,top,bevel,b[bs[h[sl]],:2],c[ct[g[sl]],:2],s[u[sl]])
    ok=error<bound
    best={(0,0):(0,0.)}
    parent={}
    for r in np.where(ok)[0]:
        left=(u[r],x[r]);right=(w[r],y[r])
        if left not in best:
            continue
        level,score=best[left]
        cost=level+1,score+(error[r]/bound)**4+((s[w[r]]-s[u[r]])-(t[y[r]]-t[x[r]]))**2
        if right not in best or cost<best[right]:
            best[right]=cost
            parent[right]=left,forward[r],error[r]
    last=(len(b)-1,len(c)-1)
    if last not in best:
        raise ValueError(('no chamfer path',len(best),max((s[k],t[l]) for k,l in best)))
    path=[last];flip=[];errors=[]
    while path[-1] in parent:
        left,a,d=parent[path[-1]]
        path.append(left);flip.append(a);errors.append(d)
    ii,jj=np.array(path[::-1]).T
    return b[ii],c[jj],np.array(flip[::-1]),np.array(errors[::-1])


def _build(v,f,chains):
    a,b,c=v[np.array(chains)]
    seam,ends=_strip(v,f,chains)
    B,C,forward,error=_walk(b,c,seam)
    B=np.vstack((b[0],B,b[-1]))
    C=np.vstack((c[:2],C,c[-2:]))
    A=B.copy()
    A[:,2]=np.median(a[:,2])
    A[[0,-1]]=a[[0,-1]]
    # A direct quad across the intermediate cut vertex can be concave.
    # The two adjacent spans instead define a six-sided end patch. Place its
    # three-way hub on the local bevel triangle, with 70% of the error allowance
    # as outward slack against the shrinkage of the new interior chords.
    fr,run=.35,.825
    X=ends
    I=(1-fr)*((1-run)*X+run*C[[1,-2]])+fr*B[[0,-1]]
    N=np.cross((B[[1,-2]]-B[[0,-1]])*np.array([1,-1])[:,None],C[[1,-2]]-B[[0,-1]])
    I+=_direction(N)*.007
    layers=[A,B,C,np.vstack((X,I))]
    ma=len(A);mb=len(B);mc=len(C)
    quads=[(i,i+1,ma+i+1,ma+i) for i in range(ma-1)]
    for i,positive in enumerate(forward):
        j=ma+i+1
        k=ma+mb+i+2
        q=(j,j+1,k+1,k)
        quads.append(q if positive else q[1:]+q[:1])
    idx=ma+mb+mc
    for i in (0,1):
        side=1-2*i
        u=ma+i*(mb-1)
        w=ma+mb+i*(mc-1)
        x=idx+i
        o=x+2
        patch=[(u,u+side,o,x),(w+side,w,x,o),(w+2*side,w+side,o,u+side)]
        for q in patch:
            quads.append(q if not i else (q[0],q[3],q[2],q[1]))
    return layers,quads,dict(ends=[idx,idx+1],segments=[len(d)-1 for d in layers[:3]],screen_horizontal_mm=float(max(error)))

def _distance(source,target,k=6):
    """Sample each source triangle and measure to all nearby triangular faces."""
    # Test triangle pairs only if their boxes touch under the permitted displacement.
    low=source.min(1)[:,None,:]-.01
    high=source.max(1)[:,None,:]+.01
    i,j=np.where(np.all((high>=target.min(1))&(low<=target.max(1)),axis=2))
    T=target[j]
    edge=np.roll(T,-1,axis=1)-T
    normal=_direction(np.cross(edge[:,0],edge[:,1]))
    outward=np.cross(edge,normal[:,None,:])
    grid=np.array([(a,b,k-a-b) for a in range(k+1) for b in range(k+1-a)])/k
    P=grid@source
    best=np.full(P.shape[:2],np.inf)
    for start in range(0,len(i),1024):
        block=slice(start,start+1024)
        Q=P[i[block]]
        e=edge[block,None]
        d=Q[:,:,None]-T[block,None]
        interior=(_dot(outward[block,None],d)<=0).all(2)
        plane=abs(_dot(d[:,:,0],normal[block,None]))
        closest=d-e*np.clip(_dot(e,d)/_dot(e,e),0,1)[...,None]
        distance=np.where(interior,plane,_norm(closest).min(2))
        np.minimum.at(best,i[block],distance)
    need(np.isfinite(best).all(),'chamfer disparity beyond tolerance')
    worst=np.unravel_index(np.argmax(best),best.shape)
    return dict(max_mm=float(best[worst]),point=P[worst].tolist(),samples=int(best.size))


def solve(v,f,chains):
    """Construct a pair of open bands with a partial-height corner at each cut end.

    The input is three ordered STL chains: vertically paired rails and a bevel rim.
    Layer 4 contains both intermediate end corners, then two interior hub points.
    The origin of each face preserves the chosen Blender control diagonal.
    """
    v=np.asarray(v,dtype=float)
    f=np.asarray(f,dtype=int)
    need(len(chains)==3 and len(set(map(len,chains)))==1 and len(chains[0])>=8,'three comparable open rails required')
    indices=np.array(chains)
    need(indices.dtype.kind in 'iu' and indices.min()>=0 and indices.max()<len(v)
         and len(np.unique(indices))==indices.size,'expected distinct open rails')
    a,b,c=v[indices]
    need(all(np.ptp(row[:,2])<.00008 for row in (a,b,c)) and a[0,2]<b[0,2]<c[0,2],
         'expected horizontal rails in ascending order')
    need(_norm(a[:,:2]-b[:,:2]).max()<.00008,'unpaired vertical rails')
    edge=(chains[0][0],chains[0][1])
    flank=[t.tolist() for t in f if edge[0] in t and edge[1] in t and any(x in chains[1] for x in t)]
    need(len(flank)==1,'unable to orient vertical band')
    tri=flank[0]
    reverse=tri[(tri.index(edge[0])+1)%3]!=edge[1]
    if reverse:
        chains=[row[::-1] for row in chains]
    layers,quads,details=_build(v,f,chains)
    if reverse:
        sizes=[len(a) for a in layers]
        mapping=np.concatenate([np.arange(n-1,-1,-1)+sum(sizes[:i]) for i,n in enumerate(sizes[:3])]
                               +[np.arange(sum(sizes[:3]),sum(sizes))])
        quads=[tuple(map(int,q)) for q in mapping[quads]]
        layers=[layer[::-1] for layer in layers[:3]]+layers[3:]
        details['ends'].reverse()
    Q=np.vstack(layers).astype(np.float32).astype(float)[quads]
    delta=np.roll(Q,-1,axis=1)-Q
    turns=np.cross(delta,np.roll(delta,-1,axis=1))
    need((_dot(turns,turns.sum(1)[:,None])>0).all(),'nonconvex chamfer')
    target=Q[:,[[0,1,2],[0,2,3]]].reshape(-1,3,3)
    use=np.zeros(len(v),bool)
    use[np.array(chains)]=True
    for corner in layers[-1][:2]:
        use[(v==corner).all(1)]=True
    mask=use[f].all(1)
    for i,x in zip((0,-1),layers[-1][:2]):
        stop=set([row[i] for row in chains])|set(np.flatnonzero((v==x).all(1)))
        mask&=~np.isin(f,list(stop)).all(1)
    source=v[f[mask]]
    # Exclude neighbouring horizontal land and closing end plates.
    normal=_direction(np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0]))
    source=source[np.abs(normal[:,2])<.999999]
    need(len(source)==4*(len(a)-1)+2,'unexpected internal vertices or gap in the chamfer strip')
    details.update(source_triangles=len(source),quads=len(Q),grid=6,
                   source_to_candidate=_distance(source,target),candidate_to_source=_distance(target,v[f[use[f].any(1)]]))
    need(max(details[tag]['max_mm'] for tag in ('source_to_candidate','candidate_to_source'))<.00990,
         'sampled control exceeds bevel margin')
    return layers,quads,details
