"""Parity routing and convex free-domain fills; sections own their common vertices."""
from heapq import heappop,heappush
import numpy as np
from .regions import dist
from .source import need
from .paving import pave,_shape


def area(x):
    return .5*(x[:,0]@np.roll(x[:,1],-1)-x[:,1]@np.roll(x[:,0],-1))


def route(g,mode=0):
    free=set(g.faces)-set(g.labels)
    odd={i for i in free if sum(map(len,g.loops(i)))%2}
    split=set()
    g.aprons={}
    def add(u):
        odd.symmetric_difference_update(u[:2])
        split.symmetric_difference_update([u])
    # Triangular planes need three real corners on their opposite chain.
    fixed=set()
    for i in sorted(free):
        if len(g.loops(i))==1 and len(g.loops(i)[0])==3:
            for u in g.edges[i]:
                if u not in g.target and u not in fixed and g.other(i,u) in free:
                    fixed.add(u)
                    add(u)
    for i in sorted(free):
        arcs=[u for u in g.edges[i] if g.labels.get(g.other(i,u))=='channel' and len(g.get(u))>4]
        if len(arcs)==1 and len(g.edges[i])==6:
            arc=arcs[0]
            if i in odd:
                # Keep the central landing balanced. Carry parity to the opposite edge.
                a=g.get(arc)
                opposite=max((u for u in g.edges[i] if u not in g.target and g.other(i,u) in free),
                             key=lambda u:dist(g.get(u).mean(0),a.mean(0)),default=None)
                if opposite is not None:
                    add(opposite)
                    fixed.add(opposite)
            g.aprons[i]=arc
    # Prefer long editable straight boundaries, keeping tangency caps out of through routes.
    while odd:
        paths=[]
        for a in sorted(odd):
            closed=set()
            heap=[(0,a,())]
            while heap:
                cost,i,path=heappop(heap)
                if i in closed:continue
                closed.add(i)
                if i!=a and i in odd:
                    paths.append((cost,path))
                    break
                if i!=a and i in g.tangent:continue
                for u in g.edges[i]:
                    j=g.other(i,u)
                    if j not in free or j in closed or u in fixed or u in g.target or len(g.arcs[u])!=2:continue
                    p,q=g.get(u)
                    length=dist(p,q)
                    penalty=1+min(5.,.55/length)
                    if i in g.aprons or j in g.aprons:penalty+=8
                    if mode: penalty+=abs(np.sin(length*(mode+1)))*.7
                    heappush(heap,(cost+penalty,j,path+(u,)))
        need(paths,'odd disconnected set of planar contours')
        for u in min(paths)[1]:
            add(u)
    for u in sorted(split):
        a,b=g.get(u)
        mid=.5*(a+b)
        for k in u[:2]:
            if k in g.tangent:
                arc=g.get(g.tangent[k])
                corner,tip=(b,a) if dist(a,arc).min()<dist(b,arc).min() else (a,b)
                mid=.72*corner+.28*tip
        g.share(u,[a,mid,b])
    g.logs['splits']=[list(u[:2]) for u in sorted(split)]


def wedge(poly,n):
    """A reflex chain bounded by two tangents. The opposite chain is an
    inscribed fan, optimised for its smallest angle and worst edge ratio."""
    # The CCW boundary starts at the first arc point. One split, if any, follows the arc.
    a=poly[:n+1]
    k=poly[-1]
    step=len(poly)-n-2
    need(step in (0,1),'incompatible wedge')
    u=a-k
    theta=np.unwrap(np.arctan2(u[:,1],u[:,0]))
    t=np.linspace(0,1,n+1)[1:-1]
    amp,fac,powr=np.meshgrid(np.linspace(.04,1,17), np.linspace(.37,.985,15),[.7,1.,1.25,1.55,2],indexing='ij')
    t1=t**powr.ravel()[:,None]
    t2=(1-t)**powr.ravel()[:,None]
    blend=t1/(t1+t2)
    scale=amp.ravel()[:,None]
    angles=theta[1:-1]+scale*(theta[0]+blend*(theta[-1]-theta[0])-theta[1:-1])
    radius=np.linalg.norm(u,axis=1).min()*fac.ravel()
    inner=k+radius[:,None,None]*np.stack([np.cos(angles),np.sin(angles)],axis=2)
    count=len(poly)
    ids=np.arange(count,count+n-1)
    ring=[count-1]+list(ids)+[n+1]
    quads=[[i,i+1,ring[i+1],ring[i]] for i in range(n)]
    core=ring[:-1] if not step else ring
    quads.extend([[core[0],core[j],core[j+1],core[j+2]] for j in range(1,len(core)-1,2)])
    xy=np.concatenate((np.broadcast_to(poly,(len(inner),)+poly.shape),inner),axis=1)
    chosen=np.array(quads)
    turn,ratio=_shape(xy[:,chosen])
    scores=turn.min(axis=1)/np.sqrt(ratio.max(axis=1))
    need(scores.max()>0,'no convex tangent fan')
    best=xy[np.argmax(scores)]
    return best,chosen


def plane(g,i,collars=False):
    loops=g.loops(i)
    normal=g.normal[i]
    u=np.eye(3)[np.argmin(abs(normal))]
    x=np.cross(u,normal)
    x/=np.linalg.norm(x)
    axes=np.array([x,np.cross(normal,x)]).T
    org=loops[0][0]
    if i in g.aprons:
        from .saddle import _transition
        from .ruled import walk
        from .layout import weld
        u=g.aprons[i]
        a=g.get(u)
        r=next(r for path in g.paths[i] for t,r in path if t==u)
        if r!=g.arcs[u]:a=a[::-1]
        P=loops[0]
        P=np.roll(P,-np.argmin(dist(P,a[0])),axis=0)
        back=P[len(a):][::-1]
        ctr=(a[0]+a[-1])*.5
        best=None
        for s in (1.8,2.,2.3,2.6):
            try:
                spans=len(back)-1
                if (len(a)-1)%spans==0:
                    stride=(len(a)-1)//spans
                    collar=ctr+(a[::stride]-ctr)*s
                    p,q=weld([_transition(a,collar,axes),walk([collar,back])])
                else:
                    collar=ctr+(a-ctr)*s
                    fill=_transition(collar,back,axes)
                    p,q=weld([walk([a,collar]),fill])
                ang,ratio=_shape(p[q]@axes)
                if np.min(ang)<=.001:continue
                cost=ratio.max()+.3/ang.min()
                if best is None or cost<best[0]:best=(cost,p,q,collar)
            except ValueError:continue
        if best is not None:
            # Publish collar endpoints before the neighbouring planar fills.
            _,pts,cells,collar=best
            for corner,ext,mid in zip(a[[0,-1]],back[[0,-1]],collar[[0,-1]]):
                matches=[u for u in g.edges[i] if len(g.get(u))==2 and
                         max(dist(g.get(u),corner).min(),dist(g.get(u),ext).min())<1.e-5]
                need(len(matches)==1,'collar reaches a split port')
                g.share(matches[0],[corner,mid,ext])
            return pts,cells
    if i in g.tangent:
        a=g.get(g.tangent[i])
        arc=next(r for path in g.paths[i] for t,r in path if t==g.tangent[i])
        if arc!=g.arcs[g.tangent[i]]:a=a[::-1]
        P=loops[0]
        P=np.roll(P,-np.argmin(dist(P,a[0])),axis=0)
        hand=1
        if len(P)>len(a)+1 and np.linalg.norm(np.cross(P[-2]-P[-1],P[0]-P[-1]))<1.e-6:
            P=np.roll(P[::-1],len(a),axis=0)
            hand=-1
        origin=P[0]
        basis=axes*np.array([hand,1.])
        xy,q=wedge((P-origin)@basis,len(a)-1)
        p=origin+xy@basis.T
        p[:len(P)]=P
        if hand==-1:q=q[:,[0,3,2,1]]
        return p,q
    loops=sorted(loops,key=lambda p:-area((p-org)@axes))
    plane_loops=[(p-org)@axes for p in loops]
    need(area(plane_loops[0])>0 and all(area(r)<0 for r in plane_loops[1:]),'inconsistent winding on plane')
    if len(loops)==1 and len(loops[0])==6 and len(g.arcs[g.edges[i][0]])==2 and len(g.edges[i])==3:
        p=loops[0]
        return np.vstack([p,p.mean(axis=0)]),np.array([[j,(j+1)%6,6,(j-1)%6] for j in (0,2,4)])
    sleeve=None
    if collars and len(loops)>1:
        for j,row in enumerate(loops[1:],1):
            if len(row)<8:continue
            if not any(g.labels.get(g.other(i,u))=='stepped-bore' and len(g.get(u))==len(row)+1
                       for u in g.edges[i]):
                continue
            ring=plane_loops[j]
            center=(ring.min(0)+ring.max(0))*.5
            r=np.median(dist(ring,center))
            outside=np.vstack([s for k,s in enumerate(plane_loops) if k!=j])
            radius=min(2.00*r,.66*dist(outside,center).min())
            need(radius>1.3*r,'no circumferential clearance')
            plane_loops[j]=center+(ring-center)*(radius/dist(ring,center))[:,None]
            sleeve=(j,ring)
            break
    xy,q=pave(plane_loops)
    cover=xy[q]
    used=sum(area(r) for r in plane_loops)
    need(abs(used-sum(area(cell) for cell in cover))<max(abs(used),1.)*1e-7,'domain area discrepancy')
    if sleeve:
        j,ring=sleeve
        ids=np.arange(len(ring))+sum(map(len,loops[:j]))
        ext=np.arange(len(ring))+len(xy)
        xy=np.vstack([xy,xy[ids]])
        xy[ids]=ring
        translate=np.arange(len(xy))
        translate[ids]=ext
        q=np.vstack([translate[q],np.stack([ids,np.roll(ids,-1),np.roll(ext,-1),ext],1)])
    p=org+xy@axes.T
    raw=np.vstack(loops)
    p[:len(raw)]=raw
    return p,q
