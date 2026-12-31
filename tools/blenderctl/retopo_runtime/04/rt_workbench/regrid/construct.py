"""Whole-object producer. All regions are joined once. No post-weld repair."""
import numpy as np
from .source import need,shell,reduced
from .regions import Partition,dist,perimeter
from .layout import recognize,weld
from .domains import route,plane


def orient(p,q):
    edges={}
    signs={}
    adj=[[] for _ in q]
    for i,row in enumerate(q.tolist()):
        for a,b in zip(row,row[1:]+row[:1]):
            u=(min(a,b),max(a,b))
            need(u not in signs,'non-manifold seam')
            if u in edges:
                j,s=edges.pop(u)
                flip=s==(a<b)
                adj[i].append((j,flip))
                adj[j].append((i,flip))
                signs[u]=True
            else:edges[u]=i,a<b
    need(not edges,f'{len(edges)} open seams {[(e,i) for e,(i,s) in list(edges.items())[:8]]}')
    state={0:False}
    queue=[0]
    for i in queue:
        for j,turn in adj[i]:
            s=state[i]^turn
            if j not in state:
                state[j]=s
                queue.append(j)
            else:need(state[j]==s,'non-orientable surface')
    need(len(state)==len(q),'multiple components')
    flips=np.array([state[i] for i in range(len(q))])
    q[flips]=q[flips][:,[0,3,2,1]]
    a,b,c,d=np.moveaxis(p[q]-p.mean(axis=0),1,0)
    if (a*np.cross(c-a,d-b)).sum()<0:
        return q[:,[0,3,2,1]]
    return q


def quality(p,q):
    cells=p[q]
    e=np.roll(cells,-1,1)-cells
    n=np.cross(e,np.roll(e,-1,1))
    axis=n.mean(1)
    axis/=np.maximum(np.linalg.norm(axis,axis=1)[:,None],1.e-15)
    turns=(n*axis[:,None]).sum(axis=2)
    dot=(e*np.roll(e,-1,1)).sum(axis=2)
    angles=np.degrees(np.arctan2(turns,-dot))
    length=np.linalg.norm(e,axis=2)
    ratio=length.max(1)/np.maximum(length.min(1),1.e-15)
    return angles,ratio


def complete(g):
    elements=[]
    bill=[]
    for zones,(x,q) in g.patches.items():
        elements.append((x,q))
        boundary=perimeter(q.tolist())
        b=sum(map(len,boundary))
        interior=len(x)-b
        edges={tuple(sorted((a,b))) for face in q.tolist() for a,b in zip(face,face[1:]+face[:1])}
        chi=len(x)-len(edges)+len(q)
        need(b/2-chi+interior==len(q),'Euler area accounting')
        bill.append(dict(regions=list(zones),kind=g.labels[zones[0]],source=sum(len(g.faces[i]) for i in zones),
                         boundary=b,interior=interior,chi=chi,quads=len(q)))
    need(sum(r['source'] for r in bill)==len(g.f),'uncovered regions')
    p,q=weld(elements)
    p=p.astype('f').astype(float)
    q=orient(p,q)
    stats=shell(p,q)
    need(g.debit==stats['F'],'account mismatch')
    a,r=quality(p,q)
    bad=np.where(a.min(1)<=0)[0]
    need(not len(bad),f'invalid turns {bad[:20].tolist()}')
    main=[[int(np.argmin(dist(p,x))) for x in row] for row in g.groups]
    edges={tuple(sorted((a,b))) for face in q.tolist() for a,b in zip(face,face[1:]+face[:1])}
    degree=np.bincount(np.array(sorted(edges)).ravel())
    for loop in main:
        need((degree[loop]==4).all() and len(set(loop))==len(loop) and
             all(tuple(sorted(e)) in edges for e in zip(loop,loop[1:]+loop[:1])), 'broken main loop')
    return p,q,main,dict(stats=stats,pieces=bill,chains=len(g.arcs),budget=g.limit,
                         min_angle=float(a.min()),max_angle=float(a.max()),max_ratio=float(r.max()),
                         sharp=int(sum(a.min(1)<3)),long=int(sum(r>20)),flat=int(sum(a.max(1)>177)),
                         peak_valence=int(degree.max()),details=g.logs)


def fill(g,mode=0,improve=True):
    route(g,mode)
    for i in g.aprons:
        p,q=plane(g,i)
        g.reserve([i],p,q,'apron')
    # Endpoint propagation changes the parity of adjoining planar domains.
    route(g,mode)
    from .allocate import bids
    planes={}
    available=g.limit-g.debit
    for i in g.faces:
        if i not in g.labels:
            p,q=plane(g,i)
            available-=len(q)
            need(available>=0,'plane reserve exhausted')
            planes[i]=(p,q)
    if improve:
        for i in list(planes):
            if not any(g.labels.get(k)=='stepped-bore' for k in g.links[i]) or len(g.paths[i])<=1:
                continue
            # Reserve an editable collar if it protects the bore from long radial faces.
            try:
                alt=plane(g,i,collars=True)
            except ValueError:continue
            cost=len(alt[1])-len(planes[i][1])
            a,b=quality(*planes[i])
            x,y=quality(*alt)
            if 0<cost<=available and x.min()>0 and sum(y>20)<sum(b>20):
                g.logs.setdefault("collars",[]).append(dict(domain=i,added=cost,old=int(sum(b>20)),new=int(sum(y>20))))
                planes[i]=alt
                available-=cost
    bids(g,planes,available,improve)
    return complete(g)


def build(v,f,source):
    g=Partition(v,f,source['ceiling'])
    recognize(g)
    need(g.debit_floor()<=g.limit,'interface lower bound exceeds budget')
    candidate=fill(g)
    reduced(source,candidate[-1]['stats'])
    return candidate
