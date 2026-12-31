"""Coupled, orthogonal ruled skins and an annular bevel. No triangle conversion."""
import numpy as np
from ..regrid.regions import Partition
from ..regrid.source import need,shell
from ..regrid.construct import orient,quality


def _axis(v,f):
    a,b,c=v[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    val,vec=np.linalg.eigh(n.T@n)
    need(val[1]>val[2]*.01 and val[0]<val[1]*.001,'skin not ruled')
    return vec[:,0]


def _quarters(y,x,a,b):
    s=y@x
    left=np.flatnonzero((s<np.roll(s,1))&(s<np.roll(s,-1)))
    right=np.flatnonzero((s>np.roll(s,1))&(s>np.roll(s,-1)))
    need(len(left)==len(right)==2,'expected four longitudinal turns')
    left=left[np.argsort(y[left]@a)]
    right=right[np.argsort(y[right]@b)]
    need(min(s[right])-max(s[left])>.8*np.ptp(s),'not opposed')
    rows={}
    for i,k in enumerate(left):
        for d in [-1,1]:
            j=(k+d*np.arange(len(y)))%len(y)
            e=np.flatnonzero(np.isin(j,right))[0]
            need(e>=5,'under-resolved skin')
            rows[i,int(j[e]==right[1])]=y[j[:e+1]]
    need(len(rows)==4,'unexpected sector order')
    return rows


def _length(y):
    return np.r_[0,np.linalg.norm(np.diff(y,axis=0),axis=1).cumsum()]


def _sample(y,l,s):
    return np.column_stack([np.interp(s,l,c) for c in y.T])


def _phase(a,b):
    la,lb=_length(a),_length(b)
    # Orthogonal projections on continuous polylines, both ways.
    def foot(p,y,l):
        e=np.diff(y,axis=0)
        u=p[:,None]-y[None,:-1]
        t=np.clip((u*e).sum(2)/(e*e).sum(1),0,1)
        r=u-e*t[:,:,None]
        j=(r*r).sum(2).argmin(1)
        out=l[j]+t[np.arange(len(p)),j]*np.diff(l)[j]
        out[0]=0.
        out[-1]=l[-1]
        return np.maximum.accumulate(out)
    x=.5*(la+foot(a,b,lb))
    y=.5*(lb+foot(b,a,la))
    return x/x[-1],y/y[-1]


def _chart(v,t):
    g=Partition(v,t,0,18)
    caps=[i for i,paths in g.paths.items() if len(paths)==1]
    need(len(g.faces)==3 and len(caps)==2 and len(v)-len(t)//2==2,
         'expected two skins and one bevel')
    u,w=caps
    a,b=[_axis(v,t[g.faces[i]]) for i in caps]
    need(abs(a@b)<.08,'skins not orthogonal')
    x=np.cross(a,b)
    r,s=[v[g.paths[i][0][0][1][:-1]] for i in caps]
    if x@(s.mean(0)-r.mean(0))<0:
        x=-x
    A,B=[_quarters(y,x,a,b) for y in [r,s]]
    chart={(i,j):(y,B[i,j],*_phase(y,B[i,j])) for (i,j),y in A.items()}
    zone=next(i for i in g.faces if i not in caps)
    inner=np.setdiff1d(np.unique(t[g.faces[zone]]),
                       np.r_[g.paths[u][0][0][1],g.paths[w][0][0][1]])
    # Locate original bevel curvature supported away from the shared creases.
    # Reserve an internal strip only over the occupied subinterval.
    regions={}
    if len(inner):
        s=np.linspace(0,1,129)
        lines=np.stack([(_sample(a,x,s)+_sample(b,y,s))*.5 for a,b,x,y in chart.values()])
        for idx in inner:
            d=np.linalg.norm(lines-v[idx],axis=2)
            h,k=np.unravel_index(d.argmin(),d.shape)
            regions.setdefault(list(chart)[h],[]).append(s[k])
    return chart,regions


def _knots(c,z,m):
    """Station graph: optimize where a common count lands on each feature line.

    Each arc's vertices and the chosen geometric grid are admissible stations.
    A transition pays for the worst deviation of the complete intervening
    polyline, phase mismatch to the opposite rail and abrupt width changes.
    """
    count=7
    s=np.linspace(0,1,m+1)
    w=s[:,None]+np.linspace(-.70,.70,count)/m
    k=np.argsort(abs(s[:,None]-z),axis=1)[:,:3]
    w=np.hstack((w,np.clip(z[k],w[:,0:1],w[:,-1:])))
    w[0]=0
    w[-1]=1
    y=_sample(c,z,w.ravel()).reshape(len(w),-1,3)
    span=y[1:,None,:,:]-y[:-1,:,None,:]
    dev=np.zeros(span.shape[:-1])
    delta=np.zeros_like(span)
    # Scatter original knots to at most three neighboring graph layers.
    for off in [-1,0,1]:
        i=(z*m).astype(int)+off
        valid=(i>=0)&(i<m)
        ix=i[valid]
        p=c[valid,None,None]-y[ix,:,None]
        d=span[ix]
        t=((p*d).sum(-1)/np.maximum(1.e-18,(d*d).sum(-1))).clip(0,1)
        diff=p-d*t[...,None]
        inside=(w[ix,:,None]<z[valid,None,None])&(z[valid,None,None]<w[ix+1,None])
        err=np.linalg.norm(diff,axis=3)*inside
        np.maximum.at(dev,ix,err)
        win=(dev[ix]==err)&(err>0)
        a,b,h=np.nonzero(win)
        delta[ix[a],b,h]=diff[a,b,h]
    step=(w[1:,None,:]-w[:-1,:,None])*m
    cost=(dev/.014)**4+((.45*(w[1:]-s[1:,None])*m)**2)[:,None,:]+.16*(step-1)**2
    cost[step<.7]=np.inf
    prev=[]
    val=np.zeros(w.shape[1])
    for mat in cost:
        temp=val[:,None]+mat
        prev.append(temp.argmin(0))
        val=temp.min(0)
    path=[0]
    for pred in reversed(prev):
        path.append(pred[path[-1]])
    path=path[::-1]
    d=delta[np.arange(m),path[:-1],path[1:]]
    pts=y[np.arange(m+1),path]
    adjust=.33*(d[:-1]+d[1:])
    pts[1:-1]+=adjust/np.maximum(1,np.linalg.norm(adjust,axis=1)[:,None]/.0095)
    return pts


def _project(p,tri):
    # Exact point-to-triangle projection and its barycentric weights.
    a,b,c=np.moveaxis(tri,1,0)
    n=np.cross(b-a,c-a)
    d=(n*n).sum(1)
    def area(x,y):
        return (np.cross(x-p,y-p)*n).sum(1)/d
    w=np.column_stack((area(b,c),area(c,a),area(a,b)))
    j=np.flatnonzero(w.min(1)<0)
    if len(j):
        v=tri[j]
        e=np.roll(v,-1,axis=1)-v
        f=p[j,None]-v
        z=((e*f).sum(2)/(e*e).sum(2)).clip(0,1)
        rem=f-z[:,:,None]*e
        k=(rem*rem).sum(2).argmin(1)
        s=z[np.arange(len(j)),k]
        w[j]=0.
        w[j,k]=1-s
        w[j,(k+1)%3]=s
    return (w[:,:,None]*tri).sum(1),w


def _reconcile(v,t,p,q,rounds,*,high=False):
    """Bidirectional constraints on a fixed connectivity, including both splits."""
    from ..regrid.distance import TriangleIndex
    src=TriangleIndex(v,t)
    bary=np.array([[1.,0,0],[.5,.5,0],[1/3]*3])
    def probes(x,f):
        return (bary@x[f]).reshape(-1,3)
    if high:
        from ..regrid.distance import _weights
        raw=(_weights(6)@v[t]).reshape(-1,3)
        bary=np.array([[1.,0,0],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3])
    else:
        raw=probes(v,t)
    goal=.006 if high else .008
    rest=p.copy()
    best=(np.inf,p.copy())
    for _ in range(rounds+1):
        constraints=[]
        for diag in [0,1]:
            f=np.roll(q,diag,1)[:,[0,1,2,0,2,3]].reshape(-1,3)
            dest=TriangleIndex(p,f)
            a,i=dest.nearest(raw)
            k=np.where(a>goal)[0]
            hit=f[i[k]]
            near,w=_project(raw[k],p[hit])
            constraints.append((hit,w,raw[k]-near))
            cand=probes(p,f)
            b,i=src.nearest(cand)
            k=np.where(b>goal)[0]
            near,_=_project(cand[k],v[t[i[k]]])
            constraints.append((f[k//len(bary)],bary[k%len(bary)],near-cand[k]))
        ids,weights,vec=map(np.concatenate,zip(*constraints))
        if len(ids)==0:
            return p
        size=np.linalg.norm(vec,axis=1)
        score=size.max()
        if score<best[0] and quality(p,q)[0].min()>0:
            best=(score,p.copy())
        if score<goal+.0008:
            break
        move=np.zeros_like(p)
        axis=vec/size[:,None]
        for _ in range(6):
            violation=size-goal-((weights[:,:,None]*move[ids]).sum(1)*axis).sum(1)
            keep=violation>0
            power=np.maximum(violation,0.)**1.7
            force=axis*(power*violation/np.maximum(.5,(weights**2).sum(1)))[:,None]
            g=np.zeros_like(p)
            w=np.zeros(len(p))
            np.add.at(g,ids[keep],weights[keep,:,None]*force[keep,None])
            np.add.at(w,ids[keep],power[keep,None])
            move+=.84*g/np.maximum(1.e-12,w)[:,None]
            offset=p+move-rest
            move=rest-p+offset/np.maximum(1,np.linalg.norm(offset,axis=1)[:,None]/.022)
        p=p+move
    return best[1]


def _plan(v,t,n=None,*,split=False,fit=False,rounds=5,spine=True):
    chart,regions=_chart(v,t)
    capQ=min(4*len(v)//5-2,2*len(t)//5)
    def internal(m):
        rows={}
        if spine:
            for key,s in regions.items():
                r=m+(not split and key[0]!=key[1])
                rows[key]=(max(0,int(min(s)*r)-1),min(r,int(max(s)*r)+2))
        return rows,sum(end-start for start,end in rows.values())
    if n is None:
        n=(capQ+4)//12 if split else (capQ-2)//8
        while n>=5 and internal(n)[1]+(12*n-4 if split else 8*n+2)>capQ:
            n-=1
    strips,extra=internal(n)
    need(n>=5,'insufficient budget for four sectors')
    # The extra interval alternates. Each closed skin has an even boundary,
    # ending exactly on its tip, with no triangle or valence-two corner.
    counts={(i,j):n+(i!=j and not split) for i,j in chart}
    band=sum(counts.values())
    inside=2*n-1 if split else 0
    record=dict(Q=2*band-2+2*inside+extra,V=2*band+2*inside+extra,capQ=capQ,band=band+extra,
                bevel_interior=extra,skin=band//2-1+inside,
                split=split,fit=fit,
                sectors=[counts[k] for k in sorted(counts)])
    record['rounds']=rounds
    record['method']='orthogonal ruled skins with shared bevel stations'
    record['budget_ok']=record['Q']<=capQ
    return record,(record,chart,counts,v,t,strips)


def plan(v,t):
    return _plan(v,t,split=True)


def accuracy(v,t,step=.68):
    """A separate, unconstrained-cost fidelity study on the same four charts."""
    need(np.isfinite(step) and step>0,'invalid target pitch')
    chart,_=_chart(v,t)
    length=max(_length(c)[-1] for r in chart.values() for c in r[:2])
    n=int(np.ceil(length/step))
    # Both cap cut edges carry L/2 stations on either side of the tip.
    width=max(np.linalg.norm(c[-1]-c[0]) for r in chart.values() for c in r[:2])
    L=max(4,2*int(np.ceil(.5*width/(24*step))))
    H=max(4,int(np.ceil(max(np.linalg.norm(r[0][0]-r[1][0]) for r in chart.values())/(1.1*step))))
    need(n>3*L,'insufficient support for chart')
    band=4*n*H
    skin=(2*n-L)*L
    capQ=min(4*len(v)//5-2,2*len(t)//5)
    rec=dict(Q=2*skin+band,V=2*skin+band+2,capQ=capQ,band=band,skin=skin,
             pitch=step,skin_rows=L,bevel_rows=H,sectors=[n]*4)
    rec.update(method="fine projected strip grid",budget_ok=rec["Q"]<=capQ)
    return rec,(rec,chart,v,t)


def _fine(state):
    from ..regrid.distance import TriangleIndex
    rec,chart,v,t=state
    n,L,H=rec['sectors'][0],rec['skin_rows'],rec['bevel_rows']
    anchor=np.arange(n+1)/n
    # Pull the terminal cross-row corners to original feature turns, keeping
    # adjacent close stations in cyclic order.
    curves={}
    for k,(a,b,x,y) in chart.items():
        for h,(c,z) in enumerate([(a,x),(b[::-1],1-y[::-1])]):
            m=n-L//2
            u=np.where((z>.88)&(z<1-1.e-7))[0]
            need(len(u),'no terminal turn')
            knot=u[abs(z[u]-anchor[m]).argmin()]
            s=np.interp(anchor,[0,.83,anchor[m],1],[0,.83,z[knot],1])
            r=_sample(c,z,s)
            curves[k,h]=r[::-1] if h else r
    points=[]
    q=[]
    grid={}
    boundaries={}
    def add(a,idx):
        fill=idx<0
        idx[fill]=np.arange(len(points),len(points)+fill.sum())
        points.extend(a[fill])
        q.extend(np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],2).reshape(-1,4).tolist())
    support=TriangleIndex(v,t)
    def project(a):
        b=a.reshape(-1,3)
        ind=support.nearest(b)[1]
        return _project(b,v[t[ind]])[0].reshape(a.shape)
    for i,j in sorted(chart):
        u,w=curves[(i,j),0],curves[(i,j),1]
        z=np.linspace(0,1,H+1)[:,None]
        a=u[:,None]+z*(w-u)[:,None]
        a[:,1:-1]=project(a[:,1:-1])
        idx=np.full((n+1,H+1),-1,int)
        idx[0]=boundaries.get((0,i),-1)
        idx[-1]=boundaries.get((1,j),-1)
        add(a,idx)
        boundaries[0,i],boundaries[1,j]=idx[0],idx[-1]
        grid[i,j,0],grid[i,j,1]=idx[:,0],idx[:,-1]
    for h in range(2):
        for k in range(2):
            u=grid[k,k,h]
            w=grid[k,1-k,h] if h else grid[1-k,k,h]
            if h:
                u,w=u[::-1],w[::-1]
            if k:
                # The second half must use the same transverse order.
                u,w=w,u
            m=n-L//2
            idx=np.full((m+1,L+1),-1,int)
            idx[:,0],idx[:,-1]=u[:m+1],w[:m+1]
            idx[-1]=np.r_[u[m:],w[m:-1][::-1]]
            if k:
                idx[0]=start
            p=np.array(points)
            a,b=p[idx[:,0]],p[idx[:,-1]]
            z=np.linspace(0,1,L+1)[:,None]
            c=a[:,None]+z*(b-a)[:,None]
            c[-1]=p[idx[-1]]
            first=int(.8*m)
            for r in range(1,L):
                d=c[first:,r]
                l=_length(d)
                s=np.linspace(0,l[-1],len(l))
                weight=1-abs(2*r/L-1)
                c[first:,r]=_sample(d,l,(1-weight)*l+weight*s)
            c[:-1,1:-1]=project(c[:-1,1:-1])
            add(c,idx)
            start=idx[0]
    need(len(points)==rec['V'] and len(q)==rec['Q'],'fine preflight mismatch')
    p=np.array(points,'f').astype(float)
    q=orient(p,np.array(q,int))
    p=_reconcile(v,t,p,q,3,high=True).astype('f').astype(float)
    shell(p,q)
    need(quality(p,q)[0].min()>0,"non-convex skin or bevel")
    return p,q,[]


def emit(state):
    if 'pitch' in state[0]:
        return _fine(state)
    rec,chart,counts,v,t,strips=state
    p,q,ids,grid=[],[],{},{}
    for i,j in sorted(chart):
        a,b,x,y=chart[i,j]
        m=counts[i,j]
        s=np.linspace(0,1,m+1)
        curves=(_knots(a,x,m),_knots(b,y,m)) if rec["fit"] else (_sample(a,x,s),_sample(b,y,s))
        for h,c in enumerate(curves):
            if rec["fit"] and not rec["split"]:
                # Two radial chords cannot terminate in a straight input edge.
                # Use a fixed phase at the tip, with stable orientation.
                u=c[::-1] if h==0 else c
                r=_sample(a if h==0 else b,x if h==0 else y,s)
                if h==0:r=r[::-1]
                u[:4]=r[:4]
            row=[]
            for l,z in enumerate(c):
                key=(h,0,i) if l==0 else (h,1,j) if l==m else (h,i,j,l)
                if key not in ids:
                    ids[key]=len(p)
                    p.append(z)
                row.append(ids[key])
            grid[i,j,h]=np.array(row)
        u,w=grid[i,j,0],grid[i,j,1]
        if (i,j) not in strips:
            q.extend(zip(u[:-1],u[1:],w[1:],w[:-1]))
            continue
        from ..regrid.distance import TriangleIndex
        left,right=strips[i,j]
        need(right-left>=3,'bevel too short')
        for l in range(m):
            if l<left or l>=right:
                q.append((u[l],u[l+1],w[l+1],w[l]))
        u,w=u[left:right+1],w[left:right+1]
        # Stagger the internal row by half a step. Three-valent termination
        # points consume one extra top/bottom edge at opposite ends.
        up,down=np.asarray(p)[u],np.asarray(p)[w]
        mid=(up[1:]+up[:-1]+down[1:]+down[:-1])*.25
        mid[0]=.34*up[1]+.5*down[1]+.16*down[0]
        mid[-1]=.34*down[-2]+.5*up[-2]+.16*up[-1]
        idx=TriangleIndex(v,t).nearest(mid)[1]
        mid,_=_project(mid,v[t[idx]])
        row=np.arange(len(p),len(p)+len(mid))
        p.extend(mid)
        q.append((u[0],u[1],row[0],w[0]))
        q.extend(zip(u[1:-1],u[2:],row[1:],row[:-1]))
        q.extend(zip(w[:-2],w[1:-1],row[1:],row[:-1]))
        q.append((w[-2],w[-1],u[-1],row[-1]))
    for h in range(2):
        for k in range(2):
            u=grid[k,k,h]
            w=grid[k,1-k,h] if h else grid[1-k,k,h]
            if h:
                u,w=u[::-1],w[::-1]
            if not rec["split"]:
                q.extend(zip(u[:-1],u[1:],w[1:],w[:-1]))
                continue
            centers=(np.array(p)[u[:-1]]+np.array(p)[w[:-1]])*.5
            # Near the rounded tip paired stations collapse quadratically.
            # Recover usable longitudinal spacing for the final cross rails.
            # Keep their support inside the terminal sweep arc.
            last=min(len(centers)-1,max(3,int(.17*len(centers))))
            end=np.vstack([centers[-last-1:],p[u[-1]]])
            length=_length(end)
            s=np.linspace(0,length[-1],last+2)[1:-1]
            centers[-last:]=_sample(end,length,s)
            if k==0:
                start=len(p)
                p.append(centers[0])
            row=np.r_[start,np.arange(len(p),len(p)+len(centers)-1)]
            p.extend(centers[1:])
            for boundary in (u,w):
                q.extend(zip(boundary[:-2],boundary[1:-1],row[1:],row[:-1]))
            q.append((u[-2],u[-1],w[-2],row[-1]))
    need(len(p)==rec['V'] and len(q)==rec['Q'],'preflight mismatch')
    p=np.asarray(p,'f').astype(float)
    q=orient(p,np.array(q,int))
    if rec['rounds']:
        p=_reconcile(v,t,p,q,rec['rounds']).astype('f').astype(float)
    shell(p,q)
    need(quality(p,q)[0].min()>0,"non-convex skin or bevel")
    short=np.linalg.norm(p[q[:,0]]-p[q[:,2]],axis=1)>np.linalg.norm(p[q[:,1]]-p[q[:,3]],axis=1)
    q[short]=np.roll(q[short],1,1)
    return p,q,[]
