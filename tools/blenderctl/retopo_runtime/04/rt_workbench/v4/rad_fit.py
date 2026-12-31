"""Constrained coaxial rails. Coordinates and tolerances in millimetres.

A shared row of unknowns for each constant-radius run, one row per
free taper end. A proposed integer allocation is conditioned jointly on
moving radial breakpoints and two-ended oblique intersections.
"""
import numpy as np
from ..regrid import bands as b, regions
from ..regrid.source import need
from ..v2 import chords

DRIFT=1.5

def groups(rows):
    """Identify all wall runs separated by horizontal lands."""
    out=[]
    j=0
    for i in range(len(rows)):
        if i+1==len(rows) or abs(rows[i]['z']-rows[i+1]['z'])<.00001:
            need(i>j,'consecutive planar lands')
            out.append(rows[j:i+1])
            j=i+1
    return out

def count(rows):
    # Odd lattices stagger opposing chord extrema. Tangencies have less
    # phase freedom, so reserve one extra sector for a pinned endpoint.
    radius=max(r['radius'] for r in rows)
    k=int(np.ceil(np.pi/np.arccos(1-min(.014/radius,.3))))
    return max(9,k+1-k%2)

def _rails(g,rows,ctr,n,pins):
    # Share a single angular curve along straight axial rulings.
    ids=[0]
    samples=[]
    source=[]
    for i,(l,h) in enumerate(zip(rows,rows[1:])):
        if abs(l['radius']-h['radius'])<.00008:
            ids.append(ids[-1])
            samples.append((i,0.,b.order(g.v[l['loop'],:2]-ctr)))
            samples.append((i,1.,b.order(g.v[h['loop'],:2]-ctr)))
        else:
            ids.append(ids[-1]+1)
            samples.extend((i,t,q) for _,t,q in b.source_sections(g.v,g.f,rows,ctr,[i],6))
    source=b.source_sections(g.v,g.f,rows,ctr,range(len(rows)-1),48)
    chosen=[ids.index(i) for i in range(ids[-1]+1)]
    fixed=np.array([],int)
    pts=b.initial([rows[j] for j in chosen],n)
    if len(pins):
        # Angular pin positions are the actual chain junctions; do not
        # infer their number or an orientation from a model name.
        order=b.order(pins)
        phi=np.unwrap(b.angle(order))
        steps=np.diff(np.r_[phi,phi[0]+b.TAU])/b.TAU*n
        parts=np.floor(steps).astype(int)
        rank=np.argsort(parts-steps,kind='stable')
        parts[rank[:n-int(parts.sum())]]+=1
        need(min(parts)>0,'terminal pin collision')
        fixed=np.cumsum([0,*parts[:-1]])
        phase=np.mean(phi-fixed*b.TAU/n)
        even=b.vector(np.arange(n)*(b.TAU/n)+phase)
        partial=b.vector(np.concatenate([a+np.arange(m)*h*b.TAU/n/m for a,h,m in zip(phi,steps,parts)]))
        theta=b.angle(.38*partial+.62*even)
        pts=np.linalg.norm(pts,axis=2)[:,:,None]*b.vector(theta)
        pts[-1,fixed]=order
    if not len(pins):
        if len(chosen)==1:
            raw=b.adjust(samples,b.initial(rows,n),drift=DRIFT,tol=.0096,passes=12)
            pts[:]=raw[:1]
        elif len(chosen)==2:
            # Only the tapered segment has distinct endpoint variables.
            i=ids.index(1)-1
            pts=b.adjust([(0,f,x) for j,f,x in samples if j==i],b.initial(rows[i:i+2],n),
                         drift=DRIFT,tol=.0096,passes=12)
    if len(pins) or len(chosen)>2:
        nn=len(pts)*n
        for _ in range(12):
            M,z=b.constraints(samples,pts[ids],DRIFT)
            if np.max(np.abs(z))<.00971:break
            active=np.abs(z)>.0056
            M=M[active];z=z[active]
            D=np.zeros((len(M),nn*2))
            for j,k in enumerate(ids):
                D[:,k*n:(k+1)*n]+=M[:,j*n:(j+1)*n]
                D[:,nn+k*n:nn+(k+1)*n]+=M[:,len(ids)*n+j*n:len(ids)*n+(j+1)*n]
            D[:,np.r_[fixed+nn-n,fixed+nn*2-n]]=0.
            step=b.feasibility(D,z,.00962,100)
            pts=_put(pts.reshape(-1,2),step,.012).reshape(pts.shape)
    keys=np.arange(pts.shape[0]*n).reshape(-1,n)[ids]
    return dict(x=pts.reshape(-1,2),keys=keys,fixed=fixed+len(pts)*n-n,
                rows=rows,samples=samples,dense=source)

def _put(X,step,limit):
    N=len(X)
    r=np.linalg.norm(X,axis=1)+step[:N]
    return r[:,None]*b.vector(b.angle(X)+np.clip(DRIFT*step[N:],-limit,limit))

def _on_wall(x,ctr,rows):
    z=x[2]
    r=np.linalg.norm(x[:2]-ctr)
    for g in rows:
        for a,c in zip(g,g[1:]):
            f=(z-a['z'])/(c['z']-a['z'])
            if -.0001<=f<=1.0001:
                radius=a['radius']*(1-f)+f*c['radius']
                if abs(r-radius)<max(.03,.85*radius*(np.pi/len(a['loop']))**2):
                    return True
    return False

def local(ctr,parts,probes):
    rows=[]
    for o,d,ref,i in probes:
        if not all(_on_wall(o+d*z,ctr,parts) for z in ref):continue
        rows.append((o,d,ref))
    return rows

def _grid(groups):
    indices=[];height=[];quads=[]
    for run in groups:
        q=run['nodes']
        z=[r['z'] for r in run['rows']]
        for j,ring in enumerate(q):
            off=len(height)
            indices.extend(ring)
            height.extend([z[j]]*len(ring))
            if j:
                h=np.arange(len(ring))+off
                k=np.roll(h,-1)
                quads.extend(np.column_stack((h-len(h),k-len(h),k,h)))
    return np.asarray(indices),np.asarray(height),np.asarray(quads)

def _walls(x,ctr,rows,grid):
    # Ray/triangle differential: dt / d(vertex) = barycentric * n / dot(n,d)
    if not rows:return [],[]
    refs,z,Q=grid
    P=np.column_stack((x[refs]+ctr,z))
    N=len(x)
    unit=b.vector(b.angle(x))
    tangent=x[:,::-1]*[-DRIFT,DRIFT]
    A=[];rhs=[]
    for shift in (0,1):
        tri=np.roll(Q,shift,axis=1)[:,[0,1,2,0,2,3]].reshape(-1,3)
        a,n,u,w,_=chords._planes(P,tri)
        for o,d,ref in rows:
            denom=n@d
            t=chords._dot(a-o,n)/np.where(abs(denom)>1.e-9,denom,1.)
            ids=np.flatnonzero((abs(denom)>.1)&((abs(t-ref[0])<.05)|(abs(t-ref[1])<.05)))
            delta=o+t[ids,None]*d-a[ids]
            c,h=chords._dot(u[ids],delta),chords._dot(w[ids],delta)
            weights=np.column_stack((1-c-h,c,h))
            hit=weights.min(1)>=-1.e-8
            ids=ids[hit]
            need(len(ids)>=2,'wall interval lost')
            loc=np.argmin(abs(t[ids,None]-ref),axis=0)
            ids=ids[loc]
            residual=t[ids]-ref
            need(np.max(abs(residual))<.05,'missing wall intersection')
            if max(abs(residual).max(),abs(np.diff(residual)[0]))<.0054:continue
            idx=refs[tri[ids]]
            grad=weights[hit][loc,:,None]*(n[ids,:2]/denom[ids,None])[:,None]
            m=np.zeros((2,N*2))
            for j,Y in enumerate([unit,tangent]):
                np.add.at(m,(np.arange(2)[:,None],idx+j*N),np.sum(Y[idx]*grad,axis=2))
            A.extend([m[0],m[1],m[1]-m[0]])
            rhs.extend([residual[0],residual[1],residual[1]-residual[0]])
    return A,rhs

def _matrix(X,runs,ctr,rows,grid):
    N=len(X)
    mats=[];errs=[]
    for run in runs:
        ids=run['nodes']
        M,z=b.constraints(run['samples'],X[ids],DRIFT)
        active=np.abs(z)>.0054
        if not active.any():continue
        M=M[active]
        D=np.zeros((len(M),N*2))
        for j,nodes in enumerate(ids):
            n=len(nodes)
            D[:,nodes]+=M[:,j*n:(j+1)*n]
            D[:,nodes+N]+=M[:,ids.size+j*n:ids.size+(j+1)*n]
        mats.append(D);errs.append(z[active])
    A,h=_walls(X,ctr,rows,grid)
    if A:mats.append(np.array(A));errs.append(np.array(h))
    if not mats:return np.zeros((1,N*2)),np.zeros(1),0.
    M,z=np.vstack(mats),np.concatenate(errs)
    pins=np.concatenate([a['pins'] for a in runs])
    M[:,np.r_[pins,pins+N]]=0.
    return M,z,float(np.max(np.abs(h),initial=0.))

def _project(A,c):
    shift=b.feasibility(A,c,.00966,350)
    active=np.abs(c)>.0075
    A=A[active];c=c[active]
    norm=np.maximum(chords._dot(A,A),1.e-20)
    for _ in range(35):
        bad=np.flatnonzero(abs(c+A@shift)>.00974)
        if not len(bad):break
        for i in bad:
            res=c[i]+A[i]@shift
            shift+=(max(-.0097,min(.0097,res))-res)*A[i]/norm[i]
    return shift

def fit(g,parts,ctr,counts,pins,probes,cache):
    runs=[]
    offset=0
    for i,(run,n) in enumerate(zip(parts,counts)):
        key=i,n
        if key not in cache:
            cache[key]=_rails(g,run,ctr,n,pins if i==len(parts)-1 else [])
        a=cache[key].copy()
        a.update(nodes=offset+a['keys'],pins=offset+a['fixed'],samples=list(a['samples']))
        offset+=len(a['x'])
        runs.append(a)
    X=np.vstack([a['x'] for a in runs])
    X0=X.copy()
    grid=_grid(runs)
    history=[]
    best=None
    for it in range(16):
        A,c,wall=_matrix(X,runs,ctr,probes,grid)
        peak=float(np.abs(c).max())
        history.append(dict(wall=wall,active=peak))
        if peak<.00987 or it==15 or it==0:
            errors=[]
            for run in runs:
                worst=b.evaluate(run['dense'],X[run['nodes']])[0]
                errors.append(float(max(worst[:2])))
                if errors[-1]>.00986:
                    i,t=worst[2:]
                    new=min((a for a in run['dense'] if a[0]==i),key=lambda a:abs(a[1]-t))
                    if not any(u==i and abs(w-t)<.00001 for u,w,p in run['samples']):run['samples'].append(new)
            history[-1]['profile']=errors
            loss=max(peak,*errors)
            if best is None or best[0]>loss:best=loss,X.copy(),errors,wall
            if loss<.00988:break
        X=_put(X,_project(A,c),.005)
    error,X,errors,wall=best
    paths=[]
    for r in runs:
        paths.append([np.column_stack((X[ids]+ctr,np.full(len(ids),spec['z']))) for ids,spec in zip(r['nodes'],r['rows'])])
    return paths,dict(error=error,profile=errors,wall=wall,samples=len(probes),history=history,
                     moved=int(np.count_nonzero(regions.dist(X,X0)>1.e-7)),shift=float(regions.dist(X,X0).max()))
