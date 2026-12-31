"""Continuous chart atlas. All distances in mm. No intermediate decimator.

Regions carry original support samples until topology, common knot vectors,
chart parity and the cost of all poles are fixed. A region can have holes.
"""
from collections import defaultdict, Counter, deque
import numpy as np
from ..regrid import paving, construct

def edge(a,b):
    return (a,b) if a<b else (b,a)

def _fit(x):
    y=x-x.mean(0)
    n=np.linalg.eigh(y.T@y)[1][:,0]
    return float(np.ptp(y@n)),n

def domains(v,t,tolerance):
    """Grow connected graph surfaces, bounding the entire height envelope.
    A common projection must retain consistent orientation on the source.
    """
    a,b,c=np.moveaxis(v[t],1,0)
    axes=np.cross(b-a,c-a)
    normals=axes/np.linalg.norm(axes,axis=1)[:,None]
    pairs={}
    arcs=[]
    verts=[]
    parent=list(range(len(t)))
    for i,row in enumerate(t.tolist()):
        verts.append(set(row))
        for a,b in zip(row,row[1:]+row[:1]):
            j=pairs.pop((b,a),None)
            if j is None:pairs[a,b]=i
            else:arcs.append((i,j,a,b))
    if pairs:raise ValueError("chart requires closed oriented shell")
    links=np.array(arcs)
    i,j,a,b=links.T
    align=np.sum(normals[i]*normals[j],axis=1)
    d=np.linalg.norm(v[a]-v[b],axis=1)
    order=np.argsort((np.maximum(0.,1-align)+1.e-11)/np.maximum(d,1.e-9)**2,kind='stable')
    groups=[[i] for i in parent]
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    denied=set()
    for k in order.tolist():
        if align[k]<.86:continue
        x,y,_,_=arcs[k]
        x,y=find(x),find(y)
        if x==y or edge(x,y) in denied:continue
        if len(verts[x])<len(verts[y]):x,y=y,x
        u=verts[x]|verts[y]
        width,n=_fit(v[sorted(u)])
        if width>tolerance:
            denied.add(edge(x,y))
            continue
        g=groups[x]+groups[y]
        if np.min(normals[g]@(n if normals[g[0]]@n>0 else -n))<.85:
            denied.add(edge(x,y))
            continue
        parent[y]=x
        groups[x]=g
        verts[x]=u
    walls=defaultdict(dict)
    incidence=defaultdict(set)
    for x,y,a,b in arcs:
        x,y=find(x),find(y)
        if x==y:continue
        if a in walls[x] or b in walls[y]:raise ValueError('singular projected boundary')
        walls[x][a]=b
        walls[y][b]=a
        incidence[a].add(b)
        incidence[b].add(a)
    patches=[]
    for i,w in sorted(walls.items()):
        loops=[]
        while w:
            a=next(iter(w))
            ring=[a]
            b=w.pop(a)
            while b!=a:
                ring.append(b)
                b=w.pop(b)
            loops.append(ring)
        n=axes[groups[i]].sum(0)
        n/=np.linalg.norm(n)
        patches.append((n,loops))
    return patches,incidence

def _stations(v,ring,fixed,slack):
    # Symmetric chain recursion: each proposed chord is tested against
    # ALL source knots with monotone projection, not just the last vertex.
    keep=[i for i,a in enumerate(ring) if a in fixed]
    if len(keep)<2:
        i=keep[0] if keep else ring.index(min(ring))
        j=int(np.argmax(np.linalg.norm(v[ring]-v[ring[i]],axis=1)))
        keep=sorted([i,j])
    out=set(keep)
    spans=list(zip(keep,keep[1:]+[keep[0]+len(ring)]))
    while spans:
        a,b=spans.pop()
        if a+1==b:continue
        row=(ring+ring)[a:b+1]
        p=v[row]-v[row[0]]
        d=p[-1]
        u=p@d/max(d@d,1.e-20)
        err=np.linalg.norm(p-u[:,None]*d,axis=1)
        if err.max()<=slack and np.min(np.diff(u))>0:continue
        j=int(err.argmax()) if err.max()>slack else len(row)//2
        if not 0<j<len(row)-1:raise ValueError('collapsed arc')
        spans.extend([(a,a+j),(a+j,b)])
        out.add((a+j)%len(ring))
    return {ring[i] for i in out}

def junctions(v,patches,inc,slack):
    fixed={a for a,s in inc.items() if len(s)!=2}
    shared=set(fixed)
    for n,loops in patches:
        for ring in loops:
            shared.update(_stations(v,ring,fixed,slack))
    result=[]
    for n,loops in patches:
        rings=[[a for a in ring if a in shared] for ring in loops]
        if min(map(len,rings))<3:raise ValueError('lost boundary')
        result.append((n,rings))
    return result,shared

def _ports(patches):
    owners=defaultdict(list)
    charts=[]
    for i,(n,rings) in enumerate(patches):
        chords=[edge(a,b) for r in rings for a,b in zip(r,r[1:]+r[:1])]
        for u in chords:owners[u].append(i)
        charts.append(chords)
    if any(len(x)!=2 or x[0]==x[1] for x in owners.values()):
        raise ValueError("non-binary chart interface")
    return owners,charts

def balance(v,owners,charts,fixed):
    """Minimum corrections on paths of a chart dual. Match parity defects
    with nearest defects; the result is feasible, not necessarily optimal.
    """
    split=set(fixed)
    graph=[[] for row in charts]
    for e,(i,j) in owners.items():
        if e not in fixed:
            a,b=e
            d=v[a]-v[b]
            w=-float(d@d)
            graph[i].append((w,j,e))
            graph[j].append((w,i,e))
    for rows in graph:rows.sort()
    targets={i for i,c in enumerate(charts) if (len(c)+sum(e in fixed for e in c))%2}
    for i in sorted(targets,key=lambda i:len(graph[i])):
        if i not in targets:continue
        targets.remove(i)
        parent={i:None}
        queue=deque([i])
        goal=None
        while queue and goal is None:
            k=queue.popleft()
            for w,j,e in graph[k]:
                if j in parent:continue
                parent[j]=k,e
                if j in targets:
                    goal=j
                    break
                queue.append(j)
        if goal is None:raise ValueError('incompatible chart component')
        targets.remove(goal)
        while goal!=i:
            goal,e=parent[goal]
            split.symmetric_difference_update([e])
    return split

def pole(lengths):
    n=len(lengths)
    if n<3:return None
    # Two initial widths determine the cyclic recurrence.
    best=None
    for a in range(1,min(lengths[-1],lengths[1])):
        for b in range(1,min(lengths[0],lengths[2])):
            x=[a,b]
            for i in range(1,n-1):x.append(lengths[i]-x[-2])
            if min(x)<1 or x[-1]+b!=lengths[0] or x[-2]+a!=lengths[-1]:continue
            item=sum(x[i-1]*x[i] for i in range(n)),x
            if best is None or item<best:best=item
    return best

def _basis(v,n,rings):
    u=np.eye(3)[np.argmin(abs(n))]
    u=u-(u@n)*n
    u/=np.linalg.norm(u)
    return np.array([u,np.cross(n,u)])

def _chart(v,n,rings,split,moved):
    axes=_basis(v,n,rings)
    origin=v[rings[0][0]]
    bound=[]
    for ring in rings:
        keys=[]
        for a,b in zip(ring,ring[1:]+ring[:1]):
            keys.append(a)
            u=edge(a,b)
            if u in split:keys.append(u)
        p=np.array([v[a] if isinstance(a,int) else moved.get(a,v[list(a)].mean(0)) for a in keys])
        x=(p-origin)@axes.T
        area=float(paving._cross(x,np.roll(x,-1,0)).sum())
        bound.append((area,keys,x))
    bound.sort(key=lambda z:-z[0])
    keys=sum([x[1] for x in bound],[])
    loops=[x[2] for x in bound]
    count=len(keys)
    if count%2:raise ValueError('unbalanced face')
    # Corner-star chart with positive Jacobians. This covers smooth
    # sector junctions as well as genuine trihedral and pentagonal caps.
    if len(loops)==1:
        x=loops[0]
        shape=len(rings[0])
        if count==4:
            q=np.array([[0,1,2,3]])
            if paving._shape(x[q])[0].min()>1.e-6:return keys,[],q
        if shape*2==count:
            h=x[::2].mean(0)
            xy=np.vstack([x,h])
            q=np.array([[(i-1)%count,i,i+1,count] for i in range(0,count,2)])
            if paving._shape(xy[q])[0].min()>1.e-6:
                return keys,[v[rings[0]].mean(0)],q
        if shape==4 and count==6:
            for i in [0,1]:
                q=np.array([[(j+i)%6 for j in range(k,k+4)] for k in [0,3]])
                if paving._shape(x[q])[0].min()>.001:return keys,[],q
    if count>72 or len(loops)>1:
        from . import caps
        xy,q=caps.plan(loops)
    else:
        xy,q=paving.pave(loops)
    avg=np.mean((v[sum(rings,[])]-origin)@n)
    return keys,xy[count:]@axes+origin+avg*n,q

def _ports_at_turns(v,cells,moved):
    # A curved interface can meet the same two neighbors on both sides
    # of a knot. It needs an interior outgoing rail in at least one chart.
    uses=Counter()
    for keys,inner,q in cells:
        for key,num in zip(keys,np.bincount(q.ravel())):uses[key]+=int(num)
    missing={k for k,n in uses.items() if n==2}
    cost=0
    if not missing:return cost
    for i,(keys,inner,q) in enumerate(cells):
        if not missing.intersection(keys):continue
        a=[v[x] if isinstance(x,int) else moved.get(x,v[list(x)].mean(0)) for x in keys]+list(inner)
        ops=[]
        for j,row in enumerate(q):
            unresolved=missing.intersection(keys[k] for k in row if k<len(keys))
            if not unresolved:continue
            pts=np.array([a[k] for k in row])
            start=len(a)
            a.extend(.6*pts+.4*pts.mean(0))
            r=np.arange(start,start+4)
            ops.extend(np.column_stack((row,np.roll(row,-1),np.roll(r,-1),r)))
            q=q.copy()
            q[j]=r
            missing-=unresolved
            cost+=4
        if ops:cells[i]=keys,a[len(keys):],np.vstack([q,ops])
    if missing:raise ValueError("unresolved curved port")
    return cost

def plan(v,t,tolerance=.0066,slack=.0027,*,ceiling=2.5,cross=.0091):
    chi=len(v)-len(t)//2
    cap=min(4*len(v)//5-chi,2*len(t)//5)
    patches,inc=domains(v,t,tolerance)
    patches,shared=junctions(v,patches,inc,slack)
    owners,charts=_ports(patches)
    fixed={a for row in charts if len(row)==3 for a in row}
    if len(patches)==len(t) and len(t)>8:raise ValueError("no continuous chart")
    from . import junction
    blocks,covered,drop,wheels,moved=junction.arrange(v,patches,owners,charts,cross)
    lower=len(shared)+len(fixed)-len(drop)+len(blocks)+sum(len(row)==3 for row in charts)-len(covered)-chi
    if lower>ceiling*cap:
        raise ValueError(f"junction lower bound {lower}Q exceeds {cap}Q (study ceiling {ceiling:g}x)")
    cache={}
    for trial in range(4):
        split=balance(v,owners,charts,fixed)
        cells=[(a,b,c[:,::-1]) for a,b,c in blocks]
        stalled=[]
        for i,(n,rings) in enumerate(patches):
            if i in covered:continue
            stamp=i,tuple(k in split for k in charts[i])
            try:
                if stamp not in cache:cache[stamp]=_chart(v,n,rings,split,moved)
                cells.append(cache[stamp])
            except (ValueError,RuntimeError) as exc:
                if all(a in fixed for a in charts[i]) or trial==3:
                    raise ValueError('chart %s edges %d: %s'%(i,len(charts[i]),exc)) from exc
                stalled.extend(charts[i])
        if not stalled:break
        fixed.update(stalled)
    turn_cost=_ports_at_turns(v,cells,moved)
    split-=drop
    inner=sum(len(x[1]) for x in cells)
    V=len(shared)+len(split)+inner
    Q=sum(len(x[2]) for x in cells)
    if V-Q!=chi:raise ValueError('chart complex Euler mismatch')
    rec=dict(turn_cost=turn_cost,floorQ=lower,crossings=len(blocks)-wheels,wheel_sectors=wheels,V=V,Q=Q,capQ=cap,excess=Q-cap,domains=len(cells),arc_points=len(shared),
             added_shared=len(split),inner=inner,chart_sizes=dict(Counter(map(len,charts))),
             envelope=tolerance,slack=slack,balance_rounds=trial+1)
    return rec,(rec,v,shared,split,cells,moved)

def emit(state):
    rec,v,shared,split,cells,moved=state
    ids={a:i for i,a in enumerate([*sorted(shared),*sorted(split)])}
    points=[v[a] if isinstance(a,int) else moved.get(a,v[list(a)].mean(0)) for a in ids]
    quads=[]
    for keys,inner,q in cells:
        z=np.array([ids[a] for a in keys]+list(range(len(points),len(points)+len(inner))))
        points.extend(inner)
        quads.append(z[q])
    p=np.array(points)
    q=np.vstack(quads)
    if len(p)!=rec['V'] or len(q)!=rec['Q']:raise ValueError("budget drift")
    # The plan already contains every interior vertex. Improve only a
    # violating corner at float precision, never displace entire charts.
    from ..game.condition import project_corners
    q=construct.orient(p,q)
    p=p.astype('f').astype(float)
    a,_=construct.quality(p,q)
    if a.min()<.04 or a.max()>179.96:
        p=project_corners(p,q,delta=.00010,radius=.00072)
    return p,q,[]
