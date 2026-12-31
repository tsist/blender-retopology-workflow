"""Runtime triangle tiers planned on source surface domains, in millimetres.

Every disk has a common undirected contour for the sides it borders. A chart
replacement is admissible only if old and new PL graphs have the same projected
domain and a bounded vertical distance on their planar overlay. This compares
the surface, including interiors. No triangle-to-quad conversion is involved.
"""
import numpy as np
from ..regrid import features, bands, source


def _dot(a,b):
    return np.sum(a*b,axis=-1)


def _cost(x):
    """Batch directed polygon charts. x is the cyclic boundary about the origin.

    For two piecewise-affine graphs the extrema of the height difference are
    at vertices of the common subdivision. Check the centre and intersections
    of all old spokes with proposed diagonals. Boundary errors are zero.
    """
    m,d,_=x.shape
    tri=np.cross(x,np.roll(x,-1,axis=1))
    normals=tri/np.maximum(np.linalg.norm(tri,axis=2,keepdims=True),1e-30)
    axis=normals.sum(1)
    axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-30)
    h=_dot(x,axis[:,None])
    c=_dot(np.cross(x[:,:,None],x[:,None]),axis[:,None,None])
    j=np.arange(d)
    ok=(_dot(tri,axis[:,None])>1e-10).all(1)
    # One turn only, with all positive triangles: this makes projection injective.
    angles=np.arctan2(c[:,j,(j+1)%d],_dot(x,np.roll(x,-1,1))-h*np.roll(h,-1,1))
    ok&=angles.sum(1)<3*np.pi
    # Maximum crossing height for each prospective diagonal i -> j.
    den=c[:,:,None,:]-c[:,:,:,None]
    with np.errstate(divide='ignore',invalid='ignore'):
        s=c[:,None]/den
        a=c.transpose(0,2,1)[:,:,:,None]/den
        interior=(s>=-1e-9)&(s<=1+1e-9)&(a>=-1e-9)&(a<=1+1e-9)
        dh=s*h[:,:,None,None]-(1-a)*h[:,None,:,None]-a*h[:,None,None,:]
    cross=np.where(interior,np.abs(dh),0.).max(1)
    cross[:,j,j]=0
    cross[:,j,(j+1)%d]=0
    cross[:,j,j-1]=0
    # Test all admissible fan vertices without projecting onto a fitted circle.
    i=j[:,None]
    k=(i+np.arange(1,d-1))%d
    l=(k+1)%d
    u,b,w=c[:,k,l],c[:,l,i],c[:,i,k]
    area=u+b+w
    inside=(u>=-1e-10)&(b>=-1e-10)&(w>=-1e-10)
    cen=(u*h[:,i]+b*h[:,k]+w*h[:,l])/np.maximum(area,1e-16)
    err=np.maximum(cross.max(2),np.where(inside,np.abs(cen),0.).max(2))
    good=ok[:,None]&(area.min(2)>1e-9)&inside.any(2)
    # Prefer less needle-like diagonals when geometry is tied.
    e=_dot(x[:,:,None]-x[:,None],x[:,:,None]-x[:,None])
    badness=(np.maximum(e[:,i,k],np.maximum(e[:,k,l],e[:,l,i]))/np.maximum(area,1e-16)).max(2)
    return np.where(good,err,np.inf),badness


def _links(n,f):
    ring=[{} for _ in range(n)]
    for idx,(a,b,c) in enumerate(f.tolist()):
        ring[a][b]=c,idx
        ring[b][c]=a,idx
        ring[c][a]=b,idx
    return ring


def _offers(v,links,reserve,pins,limit):
    groups={}
    for i,r in enumerate(links):
        d=len(r)
        if d<3 or d>18 or pins[i]:continue
        j=next(iter(r))
        path=[]
        faces=[]
        for _ in r:
            path.append(j)
            j,h=r[j]
            faces.append(h)
        groups.setdefault(d,[]).append((i,path,faces))
    for d,items in sorted(groups.items()):
        count=1+240000//d**3
        for start in range(0,len(items),count):
            ids,path,faces=map(np.asarray,zip(*items[start:start+count]))
            err,shape=_cost(v[path]-v[ids,None])
            inherited=reserve[faces].max(1)[:,None]
            err+=inherited
            elig=(err<=limit)&np.isfinite(shape)
            for a in np.flatnonzero(elig.any(1)).tolist():
                i=int(ids[a])
                row=path[a].tolist()
                for k in np.argsort(np.where(elig[a],err[a]+1.e-11*shape[a],np.inf)).tolist():
                    if not elig[a,k]:continue
                    chosen=row[k:]+row[:k]
                    if any(x in links[chosen[0]] for x in chosen[2:-1]):continue
                    yield float(err[a,k]),float(shape[a,k]),i,chosen,faces[a]
                    break


def _charts(v,t,pins,limit):
    # Each proposal is priced by Euler before any runtime mesh is created.
    # Concatenated waves carry a conservative, additive correspondence bound.
    reserve=np.zeros(len(t))
    batches=[]
    for _ in range(20):
        links=_links(len(v),t)
        proposals=sorted(_offers(v,links,reserve,pins,limit))
        used=set()
        changed=set()
        batch=[]
        born=[]
        bounds=[]
        for error,_,i,path,faces in proposals:
            if i in used:continue
            root=path[0]
            chords=[(min(root,x),max(root,x)) for x in path[2:-1]]
            if changed.intersection(chords):continue
            changed.update(chords)
            used.update(path)
            batch.append((path,faces,error))
            born.extend((root,b,c) for b,c in zip(path[1:],path[2:]))
            bounds.extend([error]*(len(path)-2))
        if not batch:break
        batches.append(batch)
        if len(batch)<2:break
        keep=np.ones(len(t),bool)
        keep[np.concatenate([row[1] for row in batch])]=False
        t=np.concatenate((t[keep],np.asarray(born)))
        reserve=np.r_[reserve[keep],bounds]
    return batches


def _apply(v,t,batches,count):
    for batch in batches:
        if count==0:break
        jobs=batch[:count]
        keep=np.ones(len(t),bool)
        keep[np.concatenate([row[1] for row in jobs])]=False
        born=[(p[0],b,c) for p,_,_ in jobs for b,c in zip(p[1:],p[2:])]
        t=np.concatenate((t[keep],np.asarray(born)))
        count-=len(jobs)
    source.need(not count,'runtime chart count drift')
    return v,t


def _compact(v,t):
    ids,mapping=np.unique(t,return_inverse=True)
    return v[ids],mapping.reshape(-1,3)

def _warped(src,pts,fixed):
    n=pts.shape[0]*pts.shape[1]
    for _ in range(6):
        A,b=bands.constraints(src,pts,drift=1.5)
        A[:,fixed]=0
        A[:,n+np.array(fixed,int)]=0
        if np.max(np.abs(b))<.00945:break
        x=bands.feasibility(A,b,.00947,iters=180)
        r=np.linalg.norm(pts,axis=2)+x[:n].reshape(pts.shape[:2])
        ang=bands.angle(pts)+1.5*np.clip(x[n:],-.005,.005).reshape(pts.shape[:2])
        pts=r[:,:,None]*bands.vector(ang)
    return pts

def _radial(src,pts,fixed,margin):
    """Discount opposite-ray rows separately from the wall radius allowance."""
    A,b=bands.constraints(src,pts)
    A[:,fixed]=0
    scale=[]
    for _,z,r in src:
        for d in ([0,1,-1] if 0<z<1 else [0]):
            m=len(r)+pts.shape[1]*(1+int(d!=0))
            scale.extend([1.]*(2*m)+[margin/.0096]*m)
    weights=np.asarray(scale)
    x=bands.feasibility(A*weights[:,None],b*weights,.996*margin,iters=180)
    pred=float(np.max(np.abs((A@x+b)*weights)))
    return pts+x.reshape(pts.shape[:2])[...,None]*bands.vector(bands.angle(pts)),pred



def _paths(v,f,axis):
    """Maximal wall paths. A planar land decouples the two angular samplings."""
    p=np.roll(v,axis,1)
    rings=features.circles(p,f)
    if len(rings)<2:return
    owner=np.full(len(v),-1)
    for i,r in enumerate(rings):
        owner[r['loop']]=i
    pairs={}
    for face in np.flatnonzero((owner[f]>=0).all(1)).tolist():
        a=tuple(sorted(set(owner[f[face]].tolist())))
        if len(a)==2:pairs.setdefault(a,[]).append(face)
    graph=[set() for _ in rings]
    for (i,j),fs in pairs.items():
        a,b=rings[i],rings[j]
        if (len(a['loop'])+len(b['loop'])==len(fs) and abs(a['z']-b['z'])>.0002
            and np.linalg.norm(np.subtract(a['center'],b['center']))<.00015):
            graph[i].add(j)
            graph[j].add(i)
    done=set()
    for start,adj in enumerate(graph):
        if len(adj)!=1 or start in done:continue
        q=[start]
        done.add(start)
        for i in q:
            nxt=graph[i]-done
            if len(nxt)!=1:break
            j=next(iter(nxt))
            q.append(j)
            done.add(j)
        if len(q)<2 or len(graph[q[-1]])!=1:continue
        rows=[rings[j] for j in q]
        face_ids=np.concatenate([pairs[tuple(sorted((a,b)))] for a,b in zip(q,q[1:])])
        rim=np.concatenate([r['loop'] for r in rows])
        touch=np.isin(f,rim).any(1)
        touch[face_ids]=False
        # A side branch entering the wall is a hard pin, even at a tangent.
        forced=np.intersect1d(rim,f[touch&(np.ptp(p[f,2],axis=1)>.0001)])
        if len(forced)>8:continue
        if not np.all((np.isin(owner[f[touch]],q[1:-1])).sum(1)==0):continue
        yield p,rows,face_ids,forced


def _angular(v,f,rows,anchor,margin):
    """Fit a common number of rulings, retaining singular contact stations.

    The raw PL intersections, including both possible diagonals on the
    candidate wall, determine acceptance. A nominal arc only seeds the search.
    """
    ctr=np.mean([r['center'] for r in rows],axis=0)
    rad=max(r['radius'] for r in rows)
    smallest=min(len(r['loop']) for r in rows)
    low=max(9,int(np.ceil(np.pi/np.arccos(1-min(.99,min(.0146,1.92*margin)/rad)))))
    low+=1-low%2
    if low>=smallest:return
    starts=list(range(low,min(low+10,smallest),2))
    if margin<.005:starts=starts[1::2]
    if .005<=margin<.009:starts=list(range(low,min(low+14,smallest),2))
    src=bands.source_sections(v,f,rows,ctr,range(len(rows)-1),4)
    dense=bands.source_sections(v,f,rows,ctr,range(len(rows)-1),36)
    for n in starts:
        phase=.375 if len(anchor) else 0.
        pts=bands.initial(rows,n,phase=phase*bands.TAU/n)
        fixed=[]
        for i,row in enumerate(rows):
            for idx in np.intersect1d(row['loop'],anchor):
                position=v[idx,:2]-ctr
                j=round(bands.angle(position)*n/bands.TAU-phase)%n
                if i*n+j in fixed:break
                pts[i,j]=position
                fixed.append(i*n+j)
        if len(fixed)!=len(anchor):continue
        if margin<.005:
            # Match sag at uniform angular cells. Split the radial envelope,
            # then compare against the entire measured input, not the circle.
            radii=np.array([r['radius'] for r in rows])
            bias=.5*(1/np.cos(np.pi/n)-1)*radii
            target=(radii+bias)[:,None,None]*bands.vector(bands.angle(pts))
            target.reshape(-1,2)[fixed]=pts.reshape(-1,2)[fixed]
            pts=target
            pred=0.
        elif .005<=margin<.009:
            pts,pred=_radial(src,pts,fixed,margin)
        elif fixed:
            pts=_warped(src,pts,fixed)
            pred=0.
        else:
            pts,pred=bands.fit(src,pts,fix=fixed,tol=min(.0092,margin*.985))
        if pred>.00977 and margin>.009 and not fixed and pred<.013:
            pts=bands.adjust(src,pts,drift=1.5,tol=.00935,passes=4)
        elif pred>margin:continue
        tests=bands.evaluate(dense,pts)
        residual=max(tests[0][:2])
        if residual>.00978 or max(i[0] for i in tests)>margin:continue
        coords=[np.c_[xy+ctr,np.full(n,r['z'])] for xy,r in zip(pts,rows)]
        return coords,float(residual)


def _sweep(v,f,axis,p,rows,face_ids,anchor,margin):
    fit=_angular(p,f,rows,anchor,margin)
    if not fit:return
    coords,error=fit
    # Re-use the nearest distinct source slots solely to label retained knots.
    # The planar planner below shares them and refuses any inverted flange.
    reg=[]
    for r,x in zip(rows,coords):
        ring=np.asarray(r['loop'])
        d2=np.sum((p[ring,None]-x)**2,axis=2)
        picked=ring[d2.argmin(0)]
        if len(np.unique(picked))!=len(x):return
        dest=picked[d2.argmin(1)]
        if not np.array_equal(dest[d2.argmin(0)],picked):return
        reg.append((ring,picked,dest,np.roll(x,-axis,1)))
    i,j=rows[0]['loop'][:2]
    dirs=f[face_ids]
    flip=not ((dirs==i)&(np.roll(dirs,-1,1)==j)).any()
    n=len(coords[0])
    delta=sum(len(r['loop'])-n for r in rows)
    return reg,face_ids,flip,dict(axis=int((2-axis)%3),before=[len(r['loop']) for r in rows],
                                  after=n,delta_V=delta,pinned=len(anchor),profile_mm=error)


def _ruled(v,f,jobs):
    p=v.copy()
    target=np.arange(len(p))
    keep=np.ones(len(f),bool)
    extra=[]
    for reg,face_ids,flip,report in jobs:
        keep[face_ids]=False
        for rim,ids,dest,x in reg:
            p[ids]=x
            target[rim]=dest
        for a,b in zip(reg,reg[1:]):
            u,w=a[1],b[1]
            if 'span_mm' in report:
                u,r,w,s=u[:-1],u[1:],w[:-1],w[1:]
            else:
                r,s=np.roll(u,-1),np.roll(w,-1)
            for new in (np.c_[u,r,s],np.c_[u,s,w]):
                extra.append(new[:,::-1] if flip else new)
    g=target[f[keep]]
    valid=(g!=np.roll(g,1,1)).all(1)
    old=v[f[keep][valid]]
    new=p[g[valid]]
    def normals(q):
        return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    source.need((_dot(normals(old),normals(new))>0).all(),'flange inversion')
    return p,np.concatenate([g[valid]]+extra)


def _open(v,f,axis,protected):
    """Extract open constant-height extrusions, splitting at branches and corners."""
    p=np.roll(v,axis,axis=1)
    edges=np.concatenate([f[:,[j,(j+1)%3]] for j in range(3)])
    a,b=edges.T
    straight=(_dot(p[a,:2]-p[b,:2],p[a,:2]-p[b,:2])<1.e-10)&(p[a,2]+.0001<p[b,2])
    buckets={}
    for i,j in edges[straight].tolist():
        key=tuple(np.round(p[[i,j],2],4))
        buckets.setdefault(key,{})[i]=j
    neigh=_links(len(v),f)
    for sticks in buckets.values():
        if len(sticks)<5:continue
        nxt={}
        prev={}
        for i,a in sticks.items():
            for j in neigh[i]:
                if j not in sticks:continue
                b=sticks[j]
                if b not in neigh[a]:continue
                if neigh[i][j][0]==b and neigh[b][a][0]==i or neigh[i][j][0]==a and neigh[b][a][0]==j:
                    nxt[i]=j
                    prev[j]=i
        critical=set(sticks)-set(nxt).intersection(prev)
        for i,a in sticks.items():
            if protected[i] or protected[a]:critical.add(i)
            if i in critical:continue
            left,right=prev[i],nxt[i]
            allowed={left,right,sticks[left],sticks[right],i,a}
            u=p[i,:2]-p[left,:2]
            w=p[right,:2]-p[i,:2]
            if np.dot(u,w)<.94*np.linalg.norm(u)*np.linalg.norm(w):
                critical.add(i)
                continue
            if any(abs(p[j,2]-p[k,2])>.00001 for j in (i,a) for k in neigh[j] if k not in allowed):
                critical.add(i)
        for i in sorted(critical):
            if i not in nxt:continue
            q=[i]
            while q[-1] in nxt:
                q.append(nxt[q[-1]])
                if q[-1] in critical or len(q)>len(sticks):break
            if len(q)<5 or q[-1]==i:continue
            yield np.array((q,[sticks[j] for j in q]))


def _span(x,n,tolerance):
    """Arc length correspondence bounds the whole ruled strip in both directions.

    A free lateral offset at each new station is solved against every old and
    new knot. Between consecutive knots the difference is affine, so its norm
    cannot exceed the larger endpoint error. Both interfaces use these knots.
    """
    length=np.linalg.norm(np.diff(x,axis=0),axis=1)
    u=np.r_[0.,length.cumsum()]
    s=np.linspace(0,u[-1],n)
    base=np.c_[np.interp(s,u,x[:,0]),np.interp(s,u,x[:,1])]
    k=np.clip(np.searchsorted(s,u)-1,0,n-2)
    a=(u-s[k])/(s[k+1]-s[k])
    L=np.zeros((len(u),n))
    L[np.arange(len(u)),k]=1-a
    L[np.arange(len(u)),k+1]=a
    L=L[:,1:-1]
    # Least squares iteration with projection onto each displacement ball.
    drift=np.zeros((n-2,2))
    delta=x-(base[k]*(1-a[:,None])+base[k+1]*a[:,None])
    inv=1/np.maximum((L*L).sum(1),1e-12)
    for _ in range(40):
        err=delta-L@drift
        length=np.linalg.norm(err,axis=1)
        if length.max()<tolerance:
            y=base.copy()
            y[1:-1]+=drift
            return y,k+(a>.5),max(float(length.max()),float(np.linalg.norm(drift,axis=1).max()))
        correction=err*np.maximum(0,1-.995*tolerance/np.maximum(length,1.e-30))[:,None]
        drift+=L.T@(correction*(.45*inv)[:,None])
        drift*=np.minimum(1,tolerance/np.maximum(np.linalg.norm(drift,axis=1),1.e-30))[:,None]


def _rails(v,f,axis,st,margin):
    x=np.roll(v,axis,1)
    xy=x[st[0],:2]
    residual=np.linalg.norm(x[st[0],:2]-x[st[1],:2],axis=1).max()+np.ptp(x[st,2],axis=1).max()
    if residual>.00006:return
    m=len(xy)
    # Compare decreasing savings on a common arclength correspondence.
    for n in range(max(3,int(.5*m)),m):
        fit=_span(xy,n,margin-2*residual)
        if not fit:continue
        y,index,err=fit
        if len(np.unique(index))!=n:continue
        reg=[]
        for q in st:
            take=np.array([np.flatnonzero(index==j)[0] for j in range(n)])
            take[-1]=m-1
            take=q[take]
            coords=np.c_[y,np.full(n,x[q[0],2])]
            coords[0]=x[q[0]]
            coords[-1]=x[q[-1]]
            reg.append((q,take,take[index],np.roll(coords,-axis,1)))
        affected=np.isin(f,st).all(1)&(np.ptp(x[f,2],axis=1)>1.e-5)
        ids=np.flatnonzero(affected)
        if len(ids)!=2*(m-1):return
        return reg,ids,False,dict(axis=int((2-axis)%3),before=[m,m],after=n,
                                  delta_V=2*(m-n),pinned=4,span_mm=float(err+2*residual))


def _frame(v,f):
    """Frame the most frequent planar support and its transverse inertia axes."""
    a,b,c=v[f].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    area=np.linalg.norm(normal,axis=1)
    normal/=area[:,None]
    # A projective outer product groups parallel planes regardless of winding.
    _,inv,count=np.unique(np.round(normal[:,:,None]*normal[:,None],4).reshape(-1,9),
                          axis=0,return_inverse=True,return_counts=True)
    idx=inv.ravel()==np.argmax(count)
    z=normal[idx][0].copy()
    n=normal[idx]
    z=(np.where((n@z)[:,None]<0,-n,n)*area[idx,None]).sum(0)
    z/=np.linalg.norm(z)
    q=v-v.mean(0)
    xy=q-(q@z)[:,None]*z
    u=np.linalg.eigh(xy.T@xy)[1][:,-1]
    for k in np.argsort(-count):
        if count[k]<5:break
        n=normal[inv.ravel()==k]
        if abs(np.dot(n[0],z))>1.e-5:continue
        u=np.where((n@n[0])[:,None]<0,-n,n).mean(0)
        break
    u-=z*np.dot(z,u)
    u/=np.linalg.norm(u)
    j=np.argmax(np.abs(xy@u))
    if np.dot(u,q[j])<0:u=-u
    return np.stack([u,np.cross(z,u),z],axis=1)


def _compatible(p,f,jobs):
    # Check ordering only on affected interfaces. No candidate shell is built.
    reserved=np.zeros(len(f),bool)
    y=p.copy()
    mapping=np.arange(len(p))
    for reg,inds,_,_ in jobs:
        if reserved[inds].any():return False
        reserved[inds]=True
        for rim,ids,dest,x in reg:
            y[ids]=x
            mapping[rim]=dest
    touch=((mapping!=np.arange(len(p)))|(p!=y).any(1))[f].any(1)&~reserved
    old=f[touch]
    new=mapping[old]
    valid=(new!=np.roll(new,1,1)).all(1)
    def norm(q):
        return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    return (len(new)-int(valid.sum())+int(reserved.sum())==
            sum(2*r['delta_V']+2*(len(reg)-1)*(r['after']-int('span_mm' in r))
                for reg,_,_,r in jobs) and
            (_dot(norm(p[old[valid]]),norm(y[new[valid]]))>1.e-16).all())


def _budget(total,top,charts,jobs):
    """Balance the tier ratios on actual triangle counts with indivisible walls."""
    options={0:()}
    for i,(_,_,_,rec) in enumerate(jobs):
        for n,ids in tuple(options.items()):
            options.setdefault(n+rec['delta_V'],ids+(i,))
    bottom=total-2*(max(options)+charts)
    cap=min(top,total)
    mid=np.sqrt(cap*bottom) if bottom<cap else (total+bottom)/2
    levels=[]
    for cost,picks in options.items():
        low=max(1-cost,0)
        high=min(charts,(total-bottom)//2-1-cost)
        if high<low:continue
        n=max(low,min(high,round((total-mid)/2-cost)))
        num=total-2*(cost+n)
        levels.append((max(num/cap,bottom/num) if bottom<cap else 1.,abs(num-mid),num,picks,n))
    source.need(len(levels)>0,'no two distinct runtime budgets under the surface constraints')
    _,_,num,ids,n=min(levels)
    return [(num,ids,n),(bottom,tuple(range(len(jobs))),charts)]


def _plan(v,t,top_T,margin):
    v=np.asarray(v,dtype=float)
    t=np.asarray(t,dtype=int)
    source.need(int(top_T)>0,'nonpositive reference cost')
    basis=_frame(v,t)
    center=v.mean(0)
    p=(v-center)@basis
    jobs=[]
    pins=np.zeros(len(v),bool)
    rejected=[]
    def add(job):
        if job is None:return
        rim=np.concatenate([r[0] for r in job[0]])
        if pins[rim].any() or not _compatible(p,t,jobs+[job]):
            rejected.append('shared interface or flange order')
            return
        pins[rim]=True
        jobs.append(job)
    for axis in range(3):
        paths=list(_paths(p,t,axis))
        for x,rows,ids,anchor in paths:
            # Competing inside/outside envelopes cannot both spend a full wall
            # tolerance. Register the opposing interface as immutable, and
            # account for the slope of an incident bevel on the outer wall.
            radial=margin
            if margin<.009:
                other=[w for _,w,_,_ in paths if w is not rows and
                       np.linalg.norm(np.subtract(rows[0]['center'],w[0]['center']))<.0002 and
                       min(max(r['z'] for r in rows),max(r['z'] for r in w))>
                       max(min(r['z'] for r in rows),min(r['z'] for r in w))+.0001]
                if other:
                    if max(r['radius'] for w in other for r in w)>min(r['radius'] for r in rows):
                        pins[np.concatenate([r['loop'] for r in rows])]=True
                        continue
                    taper=max(abs((r['radius']-s['radius'])/(r['z']-s['z'])) for r,s in zip(rows,rows[1:]))
                    radial=.00975/np.hypot(1.,taper)
                else:radial=.0063
            try:add(_sweep(p,t,axis,x,rows,ids,anchor,radial))
            except (ValueError,ArithmeticError,IndexError,np.linalg.LinAlgError) as exc:
                rejected.append(str(exc))
    for axis in range(3):
        for st in _open(p,t,axis,pins):
            if st.shape[1]<=128:
                add(_rails(p,t,axis,st,margin if margin>.009 else .004))
            else:rejected.append('open rail over 128 stations')
    # All chart operations are on disjoint interiors from the rail interfaces.
    pins[t[pins[t].any(1)]]=True
    batches=_charts(p,t,pins,margin)
    count=sum(map(len,batches))
    levels=_budget(len(t),int(top_T),count,jobs)
    T=[x[0] for x in levels]
    targets=[3*min(int(top_T),len(t))//4,3*T[0]//4]
    details=[]
    for i,(expected,ids,n) in enumerate(levels):
        details.append(dict(T=int(expected),target_T=targets[i],gap_T=int(expected-targets[i]),
                            surfaces=list(ids),charts=n,retained_source_V=len(v)-n-
                            sum(sum(jobs[j][-1]['before']) for j in ids),
                            scope='triangular runtime surface only; wall, dimensions and export checked separately'))
    report=dict(T=T,target_T=targets,source_T=len(t),top_T=int(top_T),levels=details,
                frame=basis.tolist(),patch_limit_mm=margin,
                chart_waves=list(map(len,batches)),surface_choices=[r[-1] for r in jobs],
                rejected=rejected,method='shared rulings and common-refinement chart bounds')
    return report,(v,t,p,center,basis,jobs,batches,levels,details)


def plan(v,t,top_T):
    """Reserve displacement for two opposite ends and a slanted wall exit."""
    return _plan(v,t,top_T,.0063)


def emit(state):
    v,t,p,center,basis,jobs,batches,levels,details=state
    result=[]
    for (expected,ids,n),data in zip(levels,details):
        # Keep face ids of chart replacements stable by deferring wall swaps.
        reserved=np.zeros(len(t),bool)
        for j in ids:reserved[jobs[j][1]]=True
        q=t
        remap=np.arange(len(t))
        for batch in batches:
            k=min(n,len(batch))
            if not k:break
            keep=np.ones(len(q),bool)
            keep[np.concatenate([r[1] for r in batch[:k]])]=False
            source.need(not reserved[~keep].any(),'overlapping chart and wall')
            _,q=_apply(p,q,[batch],k)
            remap=np.r_[remap[keep],np.full(len(q)-int(keep.sum()),-1)]
            reserved=np.r_[reserved[keep],np.zeros(len(q)-int(keep.sum()),bool)]
            n-=k
        idx=np.zeros(len(t),int)
        idx[remap[reserved]]=np.flatnonzero(reserved)
        walls=[(jobs[j][0],idx[jobs[j][1]],*jobs[j][2:]) for j in ids]
        x,f=_ruled(p,q,walls)
        xyz=v.copy()
        moved=(x!=p).any(1)
        xyz[moved]=x[moved]@basis.T+center
        xyz,f=_compact(xyz,f)
        source.need(len(f)==expected,'runtime triangle budget drift')
        source.need(source.shell(xyz,f)['chi']==len(v)-len(t)//2,'runtime Euler characteristic changed')
        result.append((xyz,f,dict(data)))
    return result
