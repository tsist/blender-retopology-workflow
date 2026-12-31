"""Coupled contour stations for two opposed ruled caps and a closed fillet.

All coordinates are millimetres. The input remains a source surface throughout.
"""
import numpy as np
from ..v3 import walls
from ..regrid import distance,construct
from ..regrid.source import need,shell
from ..v2 import chords

def _norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))

def _tri(q):
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)

def _choice(src,p,q):
    # Rank both splits on their internal edges. The creased subdivision will
    # use the bilinear patch regardless of the tessellation of the base.
    xy=p[q]
    d=np.array([.25,.5,.75])[:,None]
    def cost(x):
        z=x[:,0:1]+d*(x[:,2:3]-x[:,0:1])
        return src.nearest(z.reshape(-1,3))[0].reshape(-1,3).max(1)
    turn=cost(xy)>cost(np.roll(xy,-1,1))
    q[turn]=np.roll(q[turn],-1,1)
    return int(turn.sum())

def _sample(u):
    xy=np.arange(1,u)/u
    x,y=np.meshgrid(xy,xy)
    a=np.array([x.ravel(),y.ravel()]).T
    return np.c_[(1-a[:,0])*(1-a[:,1]),a[:,0]*(1-a[:,1]),a[:,0]*a[:,1],(1-a[:,0])*a[:,1]]

def _closest_patch(raw,x):
    # Gauss-Newton in the clamped chart, with an initial affine projection.
    a,b,c,d=x.transpose(1,0,2)
    s=np.full(len(raw),.5)
    t=s.copy()
    def dot(a,b):
        return np.einsum('ij,ij->i',a,b)
    for _ in range(4):
        du=b-a+(a-b+c-d)*t[:,None]
        dv=d-a+(a-b+c-d)*s[:,None]
        delta=raw-a-s[:,None]*du-t[:,None]*(d-a)
        A,B,C=dot(du,du),dot(du,dv),dot(dv,dv)
        h,j=dot(delta,du),dot(delta,dv)
        det=np.maximum(A*C-B**2,1e-15)
        ds=np.clip((h*C-j*B)/det,-s,1-s)
        dt=np.clip((j-ds*B)/C,-t,1-t)
        ds=np.clip((h-dt*B)/A,-s,1-s)
        s+=ds
        t+=dt
    W=np.column_stack(((1-s)*(1-t),s*(1-t),s*t,(1-s)*t))
    return np.einsum('ij,ijk->ik',W,x),W

def _fit(v,t,p,q,rounds,rows=None):
    """Normal-cone projection. A station on a crease has a single vector
    variable shared by the ruled panel, its bevel and adjacent intervals.
    """
    src=distance.TriangleIndex(v,t)
    if rows is None:rows=chords.prepare(v,t)
    original=p.copy()
    history=[]
    B=distance._weights(4)
    raw=(B@v[t]).reshape(-1,3)
    st=np.vstack([_sample(4),np.eye(4),(.5*np.eye(4)+.5*np.roll(np.eye(4),1,axis=1)),
                  B[:,[0,1,2,2]]*[1,1,1,0],B[:,[0,0,1,2]]*[1,0,1,1]])
    st=np.unique(st,axis=0)
    best=None
    for i in range(rounds+1):
        switched=_choice(src,p,q)
        f=_tri(q)
        dst=distance.TriangleIndex(p,f)
        d,j=dst.nearest(raw)
        goal=.0031
        gauges=_gauges(rows,p,q,dst,.0068)
        k=np.flatnonzero(d>goal)
        faces=q[j[k]//2]
        near,w=walls._project(raw[k],p[f[j[k]]])
        weights=np.where((j[k]%2==0)[:,None], w[:,[0,1,2,2]]*[1,1,1,0],w[:,[0,0,1,2]]*[1,0,1,1])
        pts=(st@p[q]).reshape(-1,3)
        d2,l=src.nearest(pts)
        h=np.flatnonzero(d2>goal)
        foot,_=walls._project(pts[h],v[t[l[h]]])
        alt=q[j//2]
        cc,bw=_closest_patch(raw,p[alt])
        residual=raw-cc
        active=np.flatnonzero((_norm(residual)>goal)&(_norm(residual)<d+.01))
        ids=np.vstack((faces,q[h//len(st)],alt[active]))
        wt=np.vstack((weights,st[h%len(st)],bw[active]))
        diff=np.vstack((raw[k]-near,foot-pts[h],residual[active]))
        r=_norm(diff)
        peak=max(d.max(),d2.max())
        score=np.maximum(r-.005,0)
        walls_peak=max([0.]+[float(np.abs(z).max()) for _,_,z,_ in gauges])
        score=max(peak,walls_peak)+.25*_norm(score)
        if best is None or best[0]>score:
            best=score,p.copy(),q.copy()
        history.append([switched,float(peak),len(k),len(h),float(score)])
        if i==rounds or max(peak,walls_peak)<.0068:break
        # Jacobi updates on the current worst constraint of each face.
        axis=diff/r[:,None]
        sq=(wt*wt).sum(1)
        move=np.zeros_like(p)
        for _ in range(16):
            rem=r-goal-np.einsum('ij,ik,ijk->i',wt,axis,move[ids])
            keep=rem>.00001
            g=np.zeros_like(p)
            count=np.zeros(len(p))
            b=rem[keep]
            w=wt[keep]
            power=b**2
            delta=(b*power/sq[keep])[:,None]*axis[keep]
            mask=w>0
            j=ids[keep][mask]
            np.add.at(g,j,(delta[:,None,:]*w[:,:,None])[mask])
            np.add.at(count,j,(power[:,None]*np.ones_like(w))[mask])
            move+=.75*g/np.maximum(count[:,None],1e-18)
            _wall_step(move,gauges)
        p=p+move
        delta=p-original
        p=original+delta/np.maximum(1.,_norm(delta)[:,None]/.060)
    return best[1],best[2],history


def _thickness(v,t,src,chart,n,phase=None):
    """A step of two inserts one paired turn into the dual. Adjacent rows
    share the exact port count; incompatible transitions are unreachable.
    """
    def project(x):
        z=x.reshape(-1,3)
        return walls._project(z,v[t[src.nearest(z)[1]]])[0].reshape(x.shape)
    param=np.arange(n+1)/n if phase is None else phase
    pair=np.stack([np.stack([walls._sample(c,z,param) for c,z in zip(row[:2],row[2:])],1)
                   for _,row in sorted(chart.items())])
    s=np.linspace(0.,1.,9)
    line=pair[:,:,0:1]+(pair[:,:,1:2]-pair[:,:,0:1])*s[:,None]
    impact=_norm(project(line)-line).max(2)
    twist=pair[:,1:,0]-pair[:,:-1,0]-pair[:,1:,1]+pair[:,:-1,1]
    e=pair[:,:,1]-pair[:,:,0]
    d=pair[:,1:,0]-pair[:,:-1,0]
    axis=np.cross(e[:,1:],d)
    gap=abs((twist*axis).sum(2))/_norm(axis)*.25
    risk=impact.copy()
    risk[:,1:]=np.maximum(risk[:,1:],gap)
    risk[:,:-1]=np.maximum(risk[:,:-1],gap)
    risk=np.maximum.reduce([np.roll(risk,i,axis=1) for i in range(-2,3)])
    if phase is None:
        strain=np.clip(risk.max(0)/.008,1,6)**.61
        density=np.r_[0,np.cumsum(.5*(strain[1:]+strain[:-1]))]
        schedule=np.interp(np.linspace(0,density[-1],int(np.ceil(density[-1]))+1),density,param)
        # A narrow bevel can hide a change of ruling inside an adjacent
        # panel. Trace five internal rail paths and split any interval whose
        # common two-ended displacement budget is exhausted. Each split
        # advances every incident skin, so the fillet DP is solved anew.
        pressure=np.zeros(len(schedule)-1)
        for side in (0,1):
            for k in (0,1):
                r=chart[k,k]
                w=chart[k,1-k] if side else chart[1-k,k]
                a,b=[walls._sample(row[side],row[side+2],schedule) for row in (r,w)]
                ties=project(a[:,None]+(b-a)[:,None]*(np.arange(1,6)[:,None]/6))
                chord=ties[:-1,None]+np.diff(ties,axis=0)[:,None]*(np.arange(1,6)[:,None,None]/6)
                pressure=np.maximum(pressure,_norm(project(chord)-chord).max((1,2)))
        cut=(pressure>.0143)&(np.diff(schedule)>.68/n)
        cut[:4]=False
        cut[-4:]=False
        schedule=np.sort(np.r_[schedule,((schedule[1:]+schedule[:-1])*.5)[cut]])
        return _thickness(v,t,src,chart,len(schedule)-1,schedule),schedule
    extra=np.sqrt(impact/.004)+gap.mean()/.005
    target=np.maximum(np.maximum(1.,risk/.006),extra).clip(1.,11.)
    bound=1+2*int(np.ceil((target.max()-1)/2))
    choices=np.arange(1,bound+1,2)
    # Min-plus message passing around the cyclic fronts. Columns at
    # prescribed turns have the common narrowest rate.
    demand=(np.maximum(target[:,:,None]/choices-1,0)**2*32+choices)
    plans=[]
    for cost in demand:
        m=len(choices)
        energy=np.full((m,3),np.inf)
        energy[0,0]=0
        ancestors=[]
        for j,a in enumerate(cost):
            table=np.full((m,3),np.inf)
            prev=np.zeros((m,3,2),int)
            table[:,0]=np.minimum(energy[:,0],energy[:,1])
            prev[:,0,0]=np.arange(m)
            prev[:,0,1]=np.argmin(energy[:,:2],1)
            table[:,1]=energy[:,2]
            prev[:,1,0]=np.arange(m)
            prev[:,1,1]=2
            for k in range(m):
                for l in (k-1,k+1):
                    if 0<=l<m and table[k,2]>energy[l,0]+8.:
                        table[k,2]=energy[l,0]+8.
                        prev[k,2]=[l,0]
            if j in (0,1,n-1,n):table[1:]=np.inf
            ancestors.append(prev)
            energy=table+a[:,None]
        path=[]
        idx=(0,0)
        for prev in reversed(ancestors):
            path.append(int(choices[idx[0]]))
            idx=tuple(prev[idx])
        plans.append(path[::-1])
    return plans

def _density(charts):
    work=[]
    for a,b,x,y in charts.values():
        for c in a,b:
            u=np.diff(c,axis=0)
            d=_norm(u)
            need(d.min()>0,'zero support interval')
            u/=d[:,None]
            span=(d[1:]+d[:-1])*.5
            work.append(np.sqrt(_norm(np.diff(u,axis=0))*span/(8*.0047)).sum())
    return max(12,int(np.ceil(max(work))))

def _cuts(row,n,L,phase,floor):
    curves=[]
    for h,(r,z) in enumerate(zip(row[:2],row[2:])):
        if h:r,z=r[::-1],1-z[::-1]
        stop=n-L//2
        u=1-phase[::-1] if h else phase.copy()
        idx=np.flatnonzero((z>.80)&(z<1-1e-7))
        need(len(idx)>0 and .88<u[stop], "insufficient terminal arc")
        stopknot=idx[np.argmin(abs(z[idx]-u[stop]))]
        u=np.interp(u,[0,.88,u[stop],1],[0,.88,z[stopknot],1])
        need(np.diff(u).min()>1e-10, "terminal phase crossing")
        y=_align(r,z,u,stop,floor)
        curves.append(y[::-1] if h else y)
    return np.stack(curves,1)
def _align(r,z,u,stop,floor):
    # Feasible graph excludes windows with excessive pitch discontinuity.
    win=.32*np.minimum(np.diff(u,prepend=0),np.diff(u,append=1))
    win[stop-1:]=0
    w=np.column_stack((u[:,None]+win[:,None]*np.linspace(-1,1,7),np.clip(z[np.argmin(abs(z-u[:,None]),1)],u-win,u+win)))
    points=walls._sample(r,z,w.ravel()).reshape(len(w),-1,3)
    A=points[:-1,:,None]
    e=points[1:,None]-A
    length=_norm(e)
    maxdev=np.zeros(length.shape)
    for shift in (-1,0,1):
        k=np.searchsorted(u,z)-1+shift
        selected=np.flatnonzero((k>=0)&(k<len(u)-1))
        k=k[selected]
        x=r[selected,None,None]-A[k]
        alpha=(x*e[k]).sum(3)/np.maximum(1e-16,length[k]**2)
        inside=(z[selected,None,None]>w[k,:,None])&(z[selected,None,None]<w[k+1,None,:])
        np.maximum.at(maxdev,k,_norm(x-alpha[:,:,:,None]*e[k])*inside)
    radius=length/_norm(np.diff(points[:,3],axis=0))[:,None,None]
    cost=(maxdev/.006)**3+.24*(radius-1)**2+.06*((w[1:]-u[1:,None])/np.diff(u)[:,None])[:,None,:]**2
    cost[(radius<.8)|((length<floor) & (radius<.997))]=np.inf
    value=np.zeros(cost.shape[-1]);trace=[]
    for matrix in cost:
        trial=value[:,None]+matrix
        trace.append(trial.argmin(0))
        value=trial.min(0)
    path=[int(value.argmin())]
    for prev in trace[::-1]:path.append(int(prev[path[-1]]))
    return points[np.arange(len(w)),path[::-1]]

def plan(v,t):
    chart,_=walls._chart(v,t)
    n=_density(chart)
    return _plan(v,t,chart,n)

def _plan(v,t,chart,n):
    src=distance.TriangleIndex(v,t)
    cap=min(4*len(v)//5-2,2*len(t)//5)
    pitch=min(walls._length(a)[-1] for a,b,x,y in chart.values())/n
    # Recover the full span, including the two shoulders where the widths
    # exceed those at the ends. Reserve 5% aspect margin at shifted knots.
    samples=np.linspace(0,1,2*n+1)
    widest=0.
    for (i,j),row in chart.items():
        for side,other in enumerate((chart[1-i,j],chart[i,1-j])):
            a,b=[walls._sample(x[side],x[2+side],samples) for x in (row,other)]
            widest=max(widest,float(_norm(a-b).max()))
    L=int(max(2,2*np.ceil(widest/(19.*pitch))))
    need(n>=L*4 and n<550,'sweep density outside solver domain')
    plans,phase=_thickness(v,t,src,chart,n)
    n=len(phase)-1
    need(n*L<4100 and n<720,"sweep exceeds bounded workspace")
    band=sum(sum(row[1:]) for row in plans)
    skin=(2*n-L)*L
    Q=band+2*skin
    rec=dict(method='variable ribbon rates',capQ=cap,V=Q+2,Q=Q,band=band,skin=skin,
             within_budget=Q<=cap,pitch_floor=widest/(19.*L),phase=phase.tolist(),intervals=n,transverse=L,rates=plans,
             turns=sum(int(np.count_nonzero(np.diff(x))) for x in plans))
    rails=[_cuts(row,n,L,phase,rec["pitch_floor"]) for _,row in sorted(chart.items())]
    return rec,(rec,v,t,dict(zip(sorted(chart),rails)))

def _weave(rec,v,t,chart):
    src=distance.TriangleIndex(v,t)
    n,L=rec['intervals'],rec['transverse']
    points=[]
    patches=[]
    rails={}
    turns={}
    def index(a,row):
        z=row<0
        row[z]=np.arange(len(points),len(points)+int(z.sum()))
        points.extend(a[z])
        return row
    def project(a):
        b=a.reshape(-1,3)
        return walls._project(b,v[t[src.nearest(b)[1]]])[0].reshape(a.shape)
    # Solve each strip using the shared rail nodes. One new pair of
    # stations creates a convex ear offset into the wider side of the strip.
    for ((i,j),pair),rates in zip(sorted(chart.items()),rec['rates']):
        uid=np.full((n+1,2),-1,int)
        uid[0]=turns.get((0,i),-1)
        uid[-1]=turns.get((1,j),-1)
        index(pair,uid)
        turns[0,i]=uid[0]
        turns[1,j]=uid[-1]
        for side in (0,1):
            rails[i,j,side]=uid[:,side]
        links=[]
        pts=[]
        for k,h in enumerate(rates):
            a,b=pair[k]
            u=np.arange(h+1)/h
            x=a+u[:,None]*(b-a)
            for delta in (-1,1):
                z=k+delta
                if 0<=z<=n and rates[z]<h:
                    low=rates[z]
                    pivot=low//2
                    d=pivot+1
                    # Keep unbranched nodes at the positions of the low row.
                    u=np.insert(np.arange(low+1)/low,d,[ (pivot+.33)/low, (pivot+.67)/low ])
                    x=a+u[:,None]*(b-a)
                    ia,ib=pair[k-delta]
                    y=ia+u[:,None]*(ib-ia)
                    x[d:d+2]+=.40*(y[d:d+2]-x[d:d+2])
            ids=np.full(h+1,-1,int)
            ids[0],ids[-1]=uid[k]
            links.append(ids)
            pts.append(x[1:-1])
        if sum(map(len,pts)):
            xyz=project(np.vstack(pts))
            offset=0
            for ids in links:
                m=len(ids)-2
                index(xyz[offset:offset+m],ids[1:-1])
                offset+=m
        for u,w in zip(links,links[1:]):
            if len(u)!=len(w):
                high=u if len(u)>len(w) else w
                d=(min(len(u),len(w))-1)//2
                patches.append(high[d:d+4].tolist())
                small=np.delete(high,[d+1,d+2])
                if len(u)>len(w):u=small
                else:w=small
            patches.extend(zip(u[:-1],u[1:],w[1:],w[:-1]))
    for side in (0,1):
        for k in (0,1):
            u=rails[k,k,side]
            w=rails[k,1-k,side] if side else rails[1-k,k,side]
            if side:u,w=u[::-1],w[::-1]
            if k:u,w=w,u
            stop=n-L//2
            idx=np.full((stop+1,L+1),-1,int)
            idx[:,0],idx[:,-1]=u[:stop+1],w[:stop+1]
            idx[-1]=np.r_[u[stop:],w[stop:-1][::-1]]
            if k:idx[0]=prior
            p=np.asarray(points)
            a,b=p[idx[:,0]],p[idx[:,-1]]
            z=np.linspace(0,1,L+1)[:,None]
            x=a[:,None]+z*(b-a)[:,None]
            x[-1]=p[idx[-1]]
            first=int(.75*stop)
            for h in range(1,L):
                path=x[first:,h]
                d=walls._length(path)
                mix=1-abs(2*h/L-1)
                x[first:,h]=walls._sample(path,d,(1-mix)*d+mix*np.linspace(0,d[-1],len(d)))
            x[:-1,1:-1]=project(x[:-1,1:-1])
            index(x,idx)
            prior=idx[0]
            patches.extend(np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],-1).reshape(-1,4).tolist())
    p=np.asarray(points)
    q=construct.orient(p,np.asarray(patches,int))
    need(construct.quality(p,q)[0].min()>0,"non-convex initial strip primitive")
    need(len(p)==rec['V'] and len(q)==rec['Q'],'coupled budget drift')
    return p,q

def emit(state):
    rec,v,t,chart=state
    p,q=_weave(*state)
    p,q,history=_fit(v,t,p,q,8)
    rec['fit']=history
    p=p.astype('f').astype(float)
    shell(p,q)
    a,r=construct.quality(p,q)
    need(a.min()>0 and a.max()<180,'nonconvex fillet transition')
    return p,q,[]


def _gauges(rows,p,q,dst,tol):
    """Height along a ray changes with barycentric weight times n/(n.d).
    Couple both endpoints, including the creased bilinear limit patch.
    """
    if not rows:return []
    ref=np.stack([o+z[:,None]*d for o,d,z,_ in rows]).reshape(-1,3)
    d=np.repeat(np.array([x[1] for x in rows]),2,axis=0)
    face=dst.nearest(ref)[1]
    use=q[face//2]
    xyz=p[use]
    plane=_tri(q)[face]
    h,w=walls._project(ref,p[plane])
    W=np.where((face%2==0)[:,None],w[:,[0,1,2,2]]*[1,1,1,0],w[:,[0,0,1,2]]*[1,0,1,1])
    out=[]
    def push(y,b,n):
        den=(n*d).sum(1)
        g=n/np.where(abs(den)>.1,den,1.)[:,None]
        grad=g[:,None]*b[:,:,None]
        z=((y-ref)*g).sum(1)
        for l,r in ((1.,0.),(0.,1.),(1.,-1.)):
            val=l*z[::2]+r*z[1::2]
            jac=np.concatenate((l*grad[::2],r*grad[1::2]),1)
            out.append((use.reshape(-1,8),jac,val,tol))
    push(h,W,dst.normal[face])
    u=W[:,1]+W[:,2]
    v=W[:,2]+W[:,3]
    a,b,c,e=xyz.transpose(1,0,2)
    n=np.cross((b-a)+(c-b-e+a)*v[:,None],(e-a)+(c-b-e+a)*u[:,None])
    B=np.stack(((1-u)*(1-v),u*(1-v),u*v,(1-u)*v),1)
    push(np.einsum('ij,ijk->ik',B,xyz),B,n/_norm(n)[:,None])
    return out

def _wall_step(move,gauges):
    for ids,J,base,tol in gauges:
        delta=base+np.einsum('ijk,ijk->i',J,move[ids])
        hot=np.flatnonzero(abs(delta)>tol)
        for i in hot:
            d=base[i]+(J[i]*move[ids[i]]).sum()
            if abs(d)>tol:
                move[ids[i]]-=(d-np.clip(d,-tol,tol))*J[i]/np.maximum(1e-10,(J[i]**2).sum())
