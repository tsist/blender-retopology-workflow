"""Convex four-sided charts of a planar region, with fixed exterior ports.

A visible cut between any two ports makes even children only when its
segment count has the same parity as the boundary path. The cut may have
its own subdivisions; those are paid once, in *both* incident charts.
Only slit disks are searched. No triangulation is created or matched.
"""
import numpy as np
from ..regrid import paving as pv


def _choices(x):
    """Balanced, short, visible cross-cuts. Prefer near-normal takeoff."""
    n=len(x)
    # Sample all potential endpoints, with bounds on the number of crossings
    # tested per candidate. Order first, exact-test only selected segments.
    i,j=np.triu_indices(n,5)
    d=np.roll(x,-1,axis=0)-x
    h=np.linalg.norm(d,axis=1)
    t=d/h[:,None]
    before=np.roll(t,1,axis=0)
    reflex=pv._cross(before,t)<-1e-9
    b=np.minimum(j-i,n-j+i)
    selected=b>=max(5,n//6)
    i,j,b=i[selected],j[selected],b[selected]
    u=x[j]-x[i]
    r=np.linalg.norm(u,axis=1)
    u/=np.maximum(1.e-10,r[:,None])
    def leave(a,w):
        l=pv._cross(before[a],w)
        g=pv._cross(t[a],w)
        return np.where(reflex[a],np.maximum(l,g),np.minimum(l,g))
    angle=np.minimum(leave(i,u),leave(j,-u))
    # The adjacent widths determine the interface pitch and parity.
    scale=np.sqrt(h*np.roll(h,1))
    aspect=r/np.maximum(np.minimum(scale[i],scale[j]),1.e-9)
    count=np.where((j-i)%2,1,2)
    count+=2*((aspect/count>16)&(count<4)).astype(int)
    cost=(1+(.5*n/b)**1.7)*r/np.maximum(angle,.01)**.6
    cost*=1+.19*(count-1)+np.maximum(aspect/count-13,0.)*.06
    cost[angle<=1e-5]=np.inf
    for k in np.argsort(cost):
        if not np.isfinite(cost[k]):break
        a,c=int(i[k]),int(j[k])
        p=x[a];q=x[c]
        side=pv._cross(q-p,x-p)
        if np.any((np.abs(side)<1.e-9)&(((x-p)*(x-q)).sum(1)<-1.e-10)):continue
        if np.any((side*np.roll(side,-1)<-1.e-15)&(pv._cross(d,p-x)*pv._cross(d,q-x)<-1.e-15)):continue
        yield a,c,int(count[k])


def _blocks(points,loop,maxsize):
    """Return local cell plans; keep all new coordinates local until commit."""
    x=np.array([points[k] for k in loop])
    if len(x)>maxsize:
        for trial,(a,b,n) in enumerate(_choices(x)):
            if trial>=3:break
            split=len(points)
            cut=list(range(split,split+n-1))
            points.extend(x[a]+(x[b]-x[a])*np.arange(1,n)[:,None]/n)
            try:
                left=_blocks(points,loop[a:b+1]+cut[::-1],maxsize)
                right=_blocks(points,loop[b:]+loop[:a+1]+cut,maxsize)
                return left+right
            except ValueError:
                del points[split:]
    if len(loop)>168:
        raise ValueError('no bounded visible partition')
    cells=pv._dp(x)
    return np.asarray(loop)[cells].tolist()


def _loss(p):
    low,ratio=pv._shape(p)
    return np.where(low<1.e-5,1.e8,
                    np.minimum(5.e5,(ratio/18)**3+(.06/np.maximum(low,1.e-7))**2))


def _turn(xy,quad):
    """Replace poor adjacent cells by one- or two-pole hexagon charts.
    Two interior poles can accommodate adjacent flat or reflex vertices;
    a single pole with alternating spokes cannot do this. No new ports.
    """
    loss=_loss(xy[quad])
    if loss.max()<=550:return pv._resolve(xy,quad)
    owned={}
    pairs=[]
    for i,r in enumerate(quad.tolist()):
        for k in range(4):
            a,b=r[k-1],r[k]
            if (b,a) in owned:
                j,d=owned[b,a]
                if loss[i]+loss[j]>550:
                    ring=r[k:]+r[:k]+d
                    if len(set(ring))==6:pairs.append((i,j,ring))
            owned[a,b]=i,[r[(k+1)%4],r[(k+2)%4]]
    options=[]
    one=np.array([[0,1,2,6],[2,3,4,6],[4,5,0,6]])
    two=np.array([[0,1,6,5],[1,2,7,6],[2,3,4,7],[4,5,6,7]])
    # Parameters in the chart, independent of units or source shape.
    a,b,c=np.mgrid[.15:.85:5j,.15:.85:5j,.07:.42:4j].reshape(3,-1,1)
    for i,j,r in pairs:
        x=xy[r]
        best=loss[i]+loss[j]
        change=None
        for k in range(3):
            z=np.roll(x,-k,axis=0)
            # Full two-axis strip, evaluate alternative pole positions.
            u=z[1]+a*(z[5]-z[1])
            v=z[2]+b*(z[4]-z[2])
            p=np.stack([u+c*(v-u),v+c*(u-v)],axis=1)
            tests=[(two,p)]
            if k<2:
                pole=z[::2].mean(axis=0)
                fan=pole[None,:]+np.asarray([.0,.3,.6])[:,None,None]*(z[::2]-pole)
                tests.append((one,fan.reshape(-1,1,2)))
            for chart,ps in tests:
                pts=np.concatenate([np.broadcast_to(z,(len(ps),6,2)),ps],axis=1)
                costs=_loss(pts[:,chart]).sum(axis=1)+200.*ps.shape[1]
                idx=costs.argmin()
                if costs[idx]<best and costs[idx]<1.e8:
                    best=costs[idx]
                    change=(np.roll(r,-k),ps[idx],chart)
        if change is not None:
            options.append((float(loss[i]+loss[j]-best),i,j,change))
    points=list(xy);used=set();out=[]
    for _,i,j,(r,ps,chart) in sorted(options,key=lambda x:-x[0]):
        if i in used or j in used:continue
        used.update((i,j))
        ids=np.r_[r,np.arange(len(points),len(points)+len(ps))]
        points.extend(ps)
        out.extend(ids[chart])
    out.extend(q for i,q in enumerate(quad) if i not in used)
    return pv._resolve(np.asarray(points),np.asarray(out))


def _strips(xy,rings):
    """Exact ring correspondence or a dense straight rail against one span."""
    if len(rings)==2:
        a,b=rings
        if len(a)!=len(b):return
        b=b[::-1]
        d=np.linalg.norm(xy[a[0]]-xy[b],axis=1)
        for start in np.argsort(d)[:4]:
            c=np.roll(b,-start)
            yield xy,np.column_stack((a,np.roll(a,-1),np.roll(c,-1),c))
    if len(rings)!=1 or len(xy)<8:return
    d=np.roll(xy,-1,axis=0)-xy
    turn=pv._cross(np.roll(d,1,axis=0),d)
    if (turn<-1.e-9).any() or (turn>1.e-9).sum()!=4:return
    # Three unsplit edges and one subdivided edge. A single inner rail
    # absorbs the pitch mismatch while keeping the whole long edge intact.
    first=np.flatnonzero((turn>1.e-9)&(np.roll(turn,-1)<=1.e-9))
    if len(first)!=1:return
    ids=np.roll(rings[0],-first[0]);x=xy[ids]
    n=len(x)-3
    y=x[n+1]
    z=x[n+2]
    for depth in (.22,.40):
        t=np.linalg.norm(x[1:n]-x[0],axis=1)/np.linalg.norm(x[n]-x[0])
        u=t[:,None]
        # Median point along each transverse line. Each projected cell is
        # validated below, including those of the convex closing lens.
        h=4*depth*u*(1-u)
        p=np.vstack((xy,(1-h)*(z+u*(y-z))+h*x[1:n]))
        seq=np.r_[ids[n+2],np.arange(len(xy),len(p)),ids[n+1]]
        cells=np.column_stack((ids[:n],ids[1:n+1],seq[1:],seq[:-1])).tolist()
        for k in range((n-1)//2):
            cells.append([seq[k],seq[k+1],seq[n-k-1],seq[n-k]])
        yield p,np.array(cells)


def plan(loops):
    """Return a boundary-preserving 2D chart and local quad indices."""
    n=sum(map(len,loops))
    if not loops or min(map(len,loops))<3 or n%2:
        raise ValueError('cap needs complete contours and even total length')
    xy=np.vstack(loops).astype(float)
    rings=np.split(np.arange(n),np.cumsum(list(map(len,loops)))[:-1])
    expected=pv._domain(xy,rings)
    best=None
    for p,q in _strips(xy,rings):
        try:pv._validate(p,q,n,rings,expected)
        except ValueError:continue
        low,ratio=pv._shape(p[q])
        score=len(q)+.3*(ratio>20).sum()+1.5*(low<.05234).sum()+.06*ratio.max()
        if best is None or score<best[0]:best=score,p,q
        if len(p)==n and ratio.max()<=20 and low.min()>.05234:return p,q
    seq=pv._bridge(xy,rings)
    error='infeasible chart'
    for block in (True,False):
        if not block and len(seq)>680:break
        if not block and len(seq)>220:
            # Whole-disk DP on mostly convex boundaries is too expensive.
            if pv._visible(xy[seq]).mean()>.28:break
        points=list(xy)
        try:
            q=(np.asarray(_blocks(points,seq,54),int) if block
               else np.asarray(seq)[pv._dp(xy[seq])])
            p,q=_turn(np.asarray(points),q)
            pv._validate(p,q,n,rings,expected)
            low,ratio=pv._shape(p[q])
            score=len(q)+.3*(ratio>20).sum()+1.5*(low<.05234).sum()+.06*ratio.max()
            if best is None or score<best[0]:best=score,p,q
            if len(seq)<=54 or (len(p)-n<=n*.025 and ratio.max()<=20 and low.min()>.05234):break
        except ValueError as exc:
            error=str(exc)
    if best is None:raise ValueError(error)
    return best[1:]
