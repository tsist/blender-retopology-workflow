"""Tolerance-constrained axial bands. All fitting coordinates are in mm."""
import numpy as np
from .source import need

TAU = 2*np.pi


def angle(p):
    return np.arctan2(p[...,1],p[...,0]) % TAU


def vector(a):
    return np.stack((np.cos(a),np.sin(a)),axis=-1)


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def order(p):
    return p[np.argsort(angle(p))]


def radius(p, a):
    # A ray bracket is enough on star-shaped, counterclockwise sections.
    i = np.searchsorted(angle(p),a)
    l,r = p[i-1],p[i%len(p)]
    return cross(l,r)/cross(vector(a),r-l)


def section(v,f,rows,ctr,k,t):
    # Intersect original triangles, never a fitted circular proxy.
    ids=rows[k]['loop']
    ids2=rows[k+1]['loop']
    if t==0 or t==1:
        return order(v[ids if t==0 else ids2,:2]-ctr)
    both=f[np.isin(f,ids+ids2).all(axis=1)]
    edge=np.concatenate([both[:,[i,(i+1)%3]] for i in range(3)])
    edge=edge[np.isin(edge[:,0],ids)&np.isin(edge[:,1],ids2)]
    need(len(edge)==len(ids)+len(ids2),'non-annular interlevel tessellation')
    return order((1-t)*v[edge[:,0],:2]+t*v[edge[:,1],:2]-ctr)


def source_sections(v,f,rows,ctr,pairs,steps):
    return [(j,t,section(v,f,rows,ctr,i,t)) for j,i in enumerate(pairs)
            for t in np.linspace(0,1,steps+1)]


def errors(source,q):
    # Compare same-ray, opposite-ray and all source/candidate angular breakpoints.
    a = np.concatenate((angle(source),angle(q)))
    rays=np.concatenate((a,(a+np.pi)%TAU))
    err=radius(q,rays)-radius(source,rays)
    return float(np.abs(err).max()),float(np.abs(err.reshape(2,-1).sum(axis=0)).max())


def evaluate(samples, layers):
    out=[]
    for j,t,p in samples:
        a,b=layers[j],layers[j+1]
        q=a*(1-t)+b*t
        results=[errors(p,order(q))]
        if 0<t<1:
            for d in (1,-1):
                results.append(errors(p,order(np.r_[q,np.roll(a,d,axis=0)*(1-t)+b*t])))
        out.append((max(x[0] for x in results),max(x[1] for x in results),j,t))
    return sorted(out,key=lambda row:-max(row[:2]))


def initial(rows,count,phase=0,split=None):
    angles=np.arange(count)*TAU/count+phase
    if split is not None:
        angles=np.concatenate([.25*TAU*(i+np.arange(d)/d) for i,d in enumerate(split)])
    points=[]
    for row in rows:
        R=row['radius']
        bias=(.5*TAU)**2/3*(count**-2-len(row['loop'])**-2)
        points.append((R+R*bias)*vector(angles))
    return np.array(points)

def _intersections(z,rays):
    u=vector(rays)
    r=np.searchsorted(angle(z),rays)%len(z)
    l=(r-1)%len(z)
    edge=z[r]-z[l]
    den=cross(u,edge)
    s=cross(z[l],u)/den
    rad=cross(z[l],z[r])/den
    slope=rad*np.sum(edge*u,axis=1)/den
    return rad,slope,r,l,s,edge,den


def constraints(samples,layers,drift=0.):
    # Linearize on the angular breakpoints of both sections. The moving
    # candidate breakpoints drag their opposite rays with them. Independent
    # angular corrections let the two taper ends move relative to each other.
    count=layers.shape[1]
    base=np.arange(count)
    mats,vals=[],[]
    for j,t,p in samples:
        a,b=layers[j],layers[j+1]
        q=a*(1-t)+b*t
        for d in ((0,1,-1) if 0<t<1 else (0,)):
            z=q
            k=base
            m=base
            if d:
                z=np.r_[z,np.roll(a,d,axis=0)*(1-t)+b*t]
                k=np.r_[base,np.roll(base,d)]
                m=np.r_[base,base]
            o=np.argsort(angle(z))
            z,k,m=z[o],k[o],m[o]
            rays=np.r_[angle(z),angle(p)]
            rays=np.r_[rays,(rays+np.pi)%TAU]
            rq,sq,r,l,s,edge,den=_intersections(z,rays)
            rp,sp,*_=_intersections(p,rays)
            err=rq-rp
            D=np.zeros((len(rays),layers.shape[0]*(1+bool(drift))*count))
            row=np.arange(len(rays))
            for idx,h in ((l,1-s),(r,s)):
                D[row,k[idx]+j*count]+=h*(1-t)
                D[row,m[idx]+(j+1)*count]+=h*t
                if drift:
                    for rowi,ids,xy,w in ((j,k,a,1-t),(j+1,m,b,t)):
                        phi=-np.sum(xy[ids[idx]]*edge,axis=1)/den
                        D[row,ids[idx]+(rowi-layers.shape[0])*count]+=h*w*phi*drift
            if drift:
                for start in (0,len(rays)//2):
                    rr=np.arange(len(z))+start
                    for rowi,ids,xy,w in ((j,k,a,1-t),(j+1,m,b,t)):
                        scale=np.sum(xy[ids]*z,axis=1)/np.sum(z*z,axis=1)
                        D[rr,ids+(rowi-layers.shape[0])*count]+=w*scale*(sq[rr]-sp[rr])*drift
            mats.extend((D,D[:len(rays)//2]+D[len(rays)//2:]))
            vals.extend((err,err[:len(rays)//2]+err[len(rays)//2:]))
    return np.vstack(mats),np.concatenate(vals)


def feasibility(A,b,tol,iters=800):
    x=np.zeros(A.shape[1])
    active=np.abs(b)>tol-.004
    A,b=A[active],b[active]
    if not len(b):return x
    # Small sparse actions avoid threading cost of a dense matrix product.
    ri,ci=np.nonzero(A)
    val=A[ri,ci]
    denom=np.maximum(np.bincount(ri,weights=np.abs(val),minlength=len(b)),1e-10)
    for it in range(iters):
        err=b+np.bincount(ri,weights=val*x[ci],minlength=len(b))
        bad=np.abs(err)>tol
        if not bad.any():break
        weight=bad[ri]*val
        delta=(np.clip(err,-tol,tol)-err)/denom
        x+=np.bincount(ci,weights=weight*delta[ri],minlength=len(x))/np.maximum(np.bincount(ci,weights=np.abs(weight),minlength=len(x)),1e-10)
    return x


def fit(samples,pts,fix=(),tol=.0097):
    A,b=constraints(samples,pts)
    A[:,fix]=0
    x=feasibility(A,b,tol)
    result=pts+x.reshape(*pts.shape[:2],1)*vector(angle(pts))
    return result,float(np.max(np.abs(A@x+b)))

def adjust(samples,pts,drift=2.,tol=.00965,passes=5):
    n=pts.shape[0]*pts.shape[1]
    for it in range(passes):
        A,b=constraints(samples,pts,drift)
        if np.max(np.abs(b))<tol+.00001:
            break
        x=feasibility(A,b,tol,iters=220)
        r=np.linalg.norm(pts,axis=2)+x[:-n].reshape(pts.shape[:2])
        ang=angle(pts)+drift*np.clip(x[-n:],-.003,.003).reshape(pts.shape[:2])
        pts=r[:,:,None]*vector(ang)
    return pts


def _fit_rings(v,f,rows,ctr,foot,body):
    # Consecutive layers in each tool-working surface must share angular stations.
    # Preserve the shoulder and tangent-cross vertices, free all other radii.
    samples=source_sections(v,f,rows,ctr,[0],1)
    base,_=fit(samples,initial(rows[:2],foot),tol=.00962)
    outer_samples=source_sections(v,f,rows,ctr,[3],4)
    seed=initial(rows[3:5],body)
    outer,estimated=fit(outer_samples,seed,tol=.00965)
    if estimated>.0098:
        outer=seed
        validation=source_sections(v,f,rows,ctr,[3],48)
        best=(np.inf,None)
        for _ in range(5):
            outer=adjust(outer_samples,outer,drift=1.5,tol=.00968,passes=4)
            worst=evaluate(validation,outer)[0]
            score=max(worst[:2])
            if score<best[0]:
                best=(score,outer)
            if score<.00986:
                break
            outer_samples.append(validation[round(48*worst[-1])])
        outer=best[1]
    split=[(body+i)//4 for i in (3,2,1,0)]
    ids=np.cumsum([0]+split[:-1])
    bore=initial(rows[5:],body,split=split)
    shift=np.mean(np.arange(4)/4-ids/body)
    free=initial(rows[5:],body,phase=shift*TAU)
    # Blend regular angular stations with corner parameterization. Even at
    # the tangent finish both sectors may move, except at exact contact.
    blend=.65
    bore=np.linalg.norm(bore,axis=-1,keepdims=True)*vector(angle((1-blend)*bore+blend*free))
    end=v[rows[-1]['loop'],:2]-ctr
    bore[-1,ids]=end[np.argmax(vector(np.arange(4)*TAU/4)@end.T,axis=1)]
    bore_samples=source_sections(v,f,rows,ctr,[5,6,7],6)
    inner,_=fit(bore_samples,bore,ids+3*body,tol=.0095)
    # Both straight columns use a single angular lattice; the added loop
    # is editable without moving either end.
    rib=outer[0]
    xy=[base[0],base[0],rib,rib,outer[1],*inner]
    return [np.column_stack((p+ctr,np.full(len(p),r['z']))) for r,p in zip(rows,xy)],split


def _mesh(raw):
    layers=[]
    for i,p in enumerate(raw):
        layers.append(p)
        if i in (2,6):
            layers.append((p+raw[i+1])*.5)
    offsets=np.cumsum([0]+[len(p) for p in layers])
    quads=[]
    for j,(a,b) in enumerate(zip(layers,layers[1:])):
        m,n=len(a),len(b)
        need(m>=n and (m-n)%2==0 and (m-n)//2*4<=m,'unsupported annulus ratio')
        keep=np.arange(m)
        if m>n:
            # Disjoint convex ears collapse three shoulder segments into one.
            # Offset to distribute drift symmetrically at the next annulus.
            count=(m-n)//2
            cuts=np.floor((np.arange(count)+.5)*m/count).astype(int)-1
            for k in cuts:
                quads.append([int(offsets[j])+int(k)+i for i in range(4)])
            keep=np.delete(keep,np.r_[cuts+1,cuts+2])
        u=keep+offsets[j]
        w=np.arange(n)+offsets[j+1]
        quads.extend(np.array((u,np.roll(u,-1),np.roll(w,-1),w)).T.tolist())
    return layers,quads,list(range(2,len(layers)-1))


def _measure(v,f,rows,ctr,raw,steps=24):
    measured=[]
    for i,(a,b) in enumerate(zip(raw,raw[1:])):
        if a[0,2]==b[0,2]:
            continue
        samples=source_sections(v,f,rows,ctr,[i],steps)
        res=evaluate(samples,[a[:,:2]-ctr,b[:,:2]-ctr])
        measured.append(dict(layer=i,radius=max(r[0] for r in res),
                             diameter=max(r[1] for r in res),worst_t=res[0][-1]))
    return measured


def solve(v,f,rows,segments=None):
    """Design a stepped shoulder, tapered post and through bore, in mm.
    rows: nine source circles in continuous wall order from foot to bore.
    Returns closed cyclic sections (open only at mating edges), oriented
    quads indexing their concatenation, main section ids and measurements.
    """
    need(len(rows)==9, 'expected two lands, post bevel and double tapered bore')
    ctr=np.mean([r['center'] for r in rows],axis=0)
    need(max(np.linalg.norm(r['center']-ctr) for r in rows)<.0002,'axes do not coincide')
    need(rows[1]['z']==rows[2]['z'] and rows[4]['z']==rows[5]['z'],'non-planar shoulder or lip')
    # Start from a sampling estimate for a 0.01 mm two-sided tolerance.
    # Odd counts stagger opposite facets. Only real sections can admit a fit.
    def lower(radius):
        return int(np.ceil(np.pi/np.arccos(1-.014/radius)))
    def odd(n):
        return n+(1-n%2)
    foot=odd(lower(rows[0]['radius']))
    low=odd(lower(rows[2]['radius'])-1)
    options=range(low,min(low+6,foot+1),2) if segments is None else [segments]
    attempts=[]
    for body in options:
        need(8<=body<=foot and (foot-body)%2==0,'incompatible shoulder segments')
        raw,split=_fit_rings(v,f,rows,ctr,foot,body)
        stats=_measure(v,f,rows,ctr,raw,48)
        residual=max(max(r['radius'],r['diameter']) for r in stats)
        attempts.append(dict(segments=body,residual=residual))
        if residual<.00992:
            layers,quads,main=_mesh(raw)
            return layers,quads,main,dict(sectors=split,measured=stats,foot=foot,body=body,attempts=attempts)
    raise ValueError('axial sections outside tolerance: '+str(attempts))

def stacks(v,f,circuits):
    """Walk complete adjacent annuli between coaxial measured contours."""
    result=[]
    owner=np.full(len(v),-1,dtype=int)
    for i,r in enumerate(circuits):
        owner[r['loop']]=i
    counts={}
    for tri in owner[f].tolist():
        ids=tuple(sorted(set(tri)))
        if len(ids)==2 and min(ids)>=0:
            counts[ids]=counts.get(ids,0)+1
    links=[set() for _ in circuits]
    for (i,j),count in counts.items():
        a,b=circuits[i],circuits[j]
        if count==len(a['loop'])+len(b['loop']) and np.linalg.norm(np.subtract(a['center'],b['center']))<.0002:
            links[i].add(j)
            links[j].add(i)
    done=set()
    for i,adj in enumerate(links):
        if i in done or len(adj)!=1:
            continue
        path=[i]
        done.add(i)
        for k in path:
            nxt=links[k]-done
            if len(nxt)!=1:
                break
            path.extend(nxt)
            done.update(nxt)
        if len(path)==9:
            rows=[circuits[k] for k in path]
            if rows[0]['radius']<rows[-1]['radius']:
                rows.reverse()
            result.append(rows)
    return sorted(result,key=lambda x:tuple(x[0]['center']))
