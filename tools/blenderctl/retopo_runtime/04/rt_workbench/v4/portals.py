"""Shared chart graph with dynamic interface elimination and position constraints.

All geometry comes from original support surfaces in millimetres. A candidate
erases a segment of the original chart graph. It simultaneously constrains
the incident vertex displacements and changes both sheets' parity problem.
No triangular decimator or prior complete control mesh is used.
"""
from collections import Counter,defaultdict
import numpy as np
from ..v3 import atlas
from ..regrid import construct
from ..regrid.source import need

def _norm(x):
    return np.linalg.norm(x,axis=-1)

def _dot(x,y):
    return np.einsum('...i,...i->...',x,y)

def _admissible(v,quads,bound,radius):
    """Original hinge AC, replacement diagonal BD. Equalizing the residual
    at the projected crossing bounds both triangle interpolants when the
    corner motion is a translation. For nonuniform displacement, enforce
    the stronger Euclidean norm bound at the same affine crossing, so the
    source and deformed triangle fans have matching outer and centre knots.
    """
    a,b,c,d=v[quads].transpose(1,0,2)
    u=c-a
    w=d-b
    z=b-a
    uu,uw,ww=_dot(u,u),_dot(u,w),_dot(w,w)
    h=np.cross(u,w)
    det=np.maximum(_dot(h,h),1.e-27)
    f=(_dot(z,u)*ww-_dot(z,w)*uw)/det
    g=(_dot(z,u)*uw-_dot(z,w)*uu)/det
    offset=z+w*g[:,None]-u*f[:,None]
    gap=_norm(offset)
    angles,rat=construct.quality(v,quads)
    corner=np.minimum(angles.min(1),180.-angles.max(1))
    room=(1-g)*radius[quads[:,1]]+g*radius[quads[:,3]]
    valid=(corner>3.1)&(rat<20.)&(f>.01)&(g>.01)&(f<.99)&(g<.99)&(gap<=bound+room)
    return valid,g,offset,gap,corner,rat

def _constrain(v,quads,g,offset,bound,radius,iterations=18):
    """Joint convex-ball projection with a single displacement per junction.
    Move all corners initially, then repair conflicting constraints, keeping
    only complete transactions that pass a new float32 crossing test.
    """
    x=np.zeros_like(v)
    if not len(quads):return x,np.empty(0,bool)
    visits=np.bincount(quads.ravel(),minlength=len(v))
    np.add.at(x,quads,-.5*offset[:,None,:])
    x/=np.maximum(1,visits)[:,None]
    def clip(ids):
        x[ids]*=np.minimum(1.,radius[ids]/np.maximum(1e-20,_norm(x[ids])))[:,None]
    clip(np.flatnonzero(visits))
    pair=quads[:,1::2]
    weights=np.column_stack((1-g,g))
    grad=weights/(weights**2).sum(1)[:,None]
    def residual(x):
        return offset+np.einsum('ni,nij->nj',weights,x[pair])
    for _ in range(iterations):
        err=_norm(residual(x))-bound
        ids=np.flatnonzero(err>1.e-7)
        if not len(ids):break
        for i in ids:
            j=pair[i]
            r=offset[i]+weights[i]@x[j]
            size=float(np.sqrt(r@r))
            if size>bound:
                x[j]-=(1.-bound/size)*grad[i,:,None]*r
                clip(j)
    real=(v+x).astype('f').astype(float)-v
    good=_norm(residual(real))<=bound+2.e-5
    # Allow no face to consume a neighbour's turn margin.
    a,r=construct.quality(v+real,quads)
    good&=(a.min(1)>2.8)&(a.max(1)<177.2)&(r<20.1)
    return x,good

def _match(links,counts,forbid):
    """Augmenting paths change existing interfaces en bloc. Neither
    incident chart is committed while looking for an alternate path.
    """
    adj=defaultdict(dict)
    mate={}
    for k,(a,b,c,d,i,j) in enumerate(links):
        if k in forbid:continue
        adj[i][j]=adj[j][i]=k
        if i not in mate and j not in mate:mate[i]=j;mate[j]=i
    for root in sorted(adj,key=lambda i:len(adj[i])):
        if root in mate:continue
        parent={root:None}
        frontier=[root]
        for i in frontier:
            for j in adj[i]:
                if j in parent:continue
                parent[j]=i
                if j not in mate:
                    while j is not None:
                        u=parent[j]
                        nxt=mate.get(u)
                        mate[j]=u;mate[u]=j
                        j=nxt
                    break
                other=mate[j]
                if other in parent:continue
                parent[other]=j
                frontier.append(other)
            else:continue
            break
    degree=counts.copy()
    selected=[]
    for k in sorted(adj[i][j] for i,j in mate.items() if i<j):
        a,b,c,d,i,j=links[k]
        if min(degree[a],degree[c])<4:continue
        selected.append(k)
        degree[a]-=1;degree[c]-=1
    return np.asarray(selected,int)

def _cross(v,patches,owners,charts,bound,radius):
    turns={}
    for i,row in enumerate(charts):
        if len(row)==3:
            a,b,c=patches[i][1][0]
            turns[a,b]=c,i
            turns[b,c]=a,i
            turns[c,a]=b,i
    degree=Counter(x for e in owners for x in e)
    records=[]
    for (a,c),(d,j) in turns.items():
        if a>c or (c,a) not in turns:continue
        b,i=turns[c,a]
        if b==d or atlas.edge(b,d) in owners:continue
        records.append((a,b,c,d,i,j))
    log=dict(hinges=len(records),removed=0)
    if not records:return patches,v,log
    card=np.asarray(records)
    ok,g,offset,gap,margin,ratio=_admissible(v,card[:,:4],bound,radius)
    loss=gap/bound+.2*np.log(ratio)+3./np.maximum(.2,margin)
    idx=ok.nonzero()[0]
    idx=idx[np.argsort(loss[idx],kind='stable')]
    card,g,offset=card[idx],g[idx],offset[idx]
    links=card.tolist()
    blocked=set()
    update=np.zeros_like(v)
    for cycle in range(3):
        picks=_match(links,degree,blocked)
        if not len(picks):return patches,v,log
        update,good=_constrain(v,card[picks,:4],g[picks],offset[picks],bound,radius)
        blocked.update(picks[~good].tolist())
        picks=picks[good]
        if good.all():break
    used=set()
    result=[]
    active=set()
    for k in picks:
        a,b,c,d,i,j=links[k]
        n=patches[i][0]+patches[j][0]
        result.append((n/_norm(n),[[a,b,c,d]]))
        used.update([i,j])
        active.update([a,b,c,d])
    result.extend(x for i,x in enumerate(patches) if i not in used)
    p=v.copy()
    ix=sorted(active)
    p[ix]+=update[ix]
    log.update(offers=len(idx),conflicts=len(blocked),removed=len(picks),
               require_motion=int(sum(gap[idx[picks]]>bound)),moved=int(sum(_norm(p-v)>1.e-7)),
               shift=float(_norm(p-v).max()))
    return result,p,log


def _route(v,patches,owners,charts,fixed):
    """Toggle closed dual cycles to improve routed segment parity.
    Score every incident chart including the cost of terminal rays."""
    split=atlas.balance(v,owners,charts,fixed)
    stars=defaultdict(list)
    for i,(n,loops) in enumerate(patches):
        for ring in loops:
            for j,k in enumerate(ring):
                stars[k].append((i,{atlas.edge(ring[j-1],k),atlas.edge(k,ring[(j+1)%len(ring)])}))
    active=[split.intersection(row) for row in charts]
    def cost(i,cuts):
        row=charts[i]
        if len(row)!=4:return len(cuts)
        if len(cuts)==4:return 6
        if len(cuts)==2:
            a,b=cuts
            return 2 if abs(row.index(a)-row.index(b))==2 else 4
        return 0
    def gain(st):
        return sum(cost(i,active[i])-cost(i,active[i]^c) for i,c in st)
    def take(st):
        if gain(st)<=0:return False
        touched=set()
        for i,s in st:
            active[i]^=s
            touched.update(s)
        split.symmetric_difference_update(touched)
        return True
    free={a:st for a,st in stars.items() if not any(s&fixed for _,s in st)}
    count=0
    for _ in range(4):
        n=0
        for score,a in sorted([(gain(st),a) for a,st in free.items()],reverse=True):
            if score<=0:break
            n+=take(free[a])
        count+=n
        if not n:break
    return split,count

def protect(v,t):
    # The principal directions of the incident normals provide generic
    # section directions. Reserve half the dimensional allowance per wall.
    # Exact parallel supports have no transverse intersection here.
    a,b,c=v[t].transpose(1,0,2)
    e=np.cross(b-a,c-a)
    n=e/np.linalg.norm(e,axis=1)[:,None]
    axes=np.linalg.eigh(n.T@n)[1]
    cos=np.abs(n@axes)
    projection=np.where(cos>.01,cos,1.).min(1)
    return float(.005/np.sqrt(np.mean(1./projection**2)))

def plan(v,t,*,envelope=.0058,slack=.0028,move=.0086,tight=False,merge=True,route=True,bridge=True,relay=True):
    chi=len(v)-len(t)//2
    cap=min(4*len(v)//5-chi,2*len(t)//5)
    original=v
    patches,inc=atlas.domains(v,t,envelope)
    from . import port_domains as pg
    delta=protect(v,t)
    radius=pg.weights(v,t,np.full(len(v),min(move,delta),dtype=float))
    patches,shared,frozen=pg.trim(v,patches,inc,slack,radius)
    owners,charts=atlas._ports(patches)
    initial=sum(len(r)==3 for r in charts)
    initial_fixed={e for row in charts if len(row)==3 for e in row}

    log={}
    if merge:
        patches,v,log=_cross(v,patches,owners,charts,min(.00895,delta) if tight else .00895,radius)
    owners,charts=atlas._ports(patches)
    fixed={e for row in charts if len(row)==3 for e in row}
    taint=pg.risky(v,patches,owners)
    cache={}
    if bridge and move:
        blocks,covered,dropped,moved,tuned=pg.bridges(v,original,patches,charts,owners,min(.0086,delta if tight else 2*delta))
    else:blocks,covered,dropped,moved,tuned=[],set(),set(),{},0
    for trial in range(5):
        if route:split,cycles=_route(v,patches,owners,charts,fixed)
        else:split,cycles=atlas.balance(v,owners,charts,fixed),0
        cells=list(blocks)
        stalled=[]
        for i,(n,rings) in enumerate(patches):
            if i in covered:continue
            stamp=i,tuple(k in split for k in charts[i])
            try:
                if stamp not in cache:cache[stamp]=atlas._chart(v,n,rings,split,moved)
                cell=cache[stamp]
                if trial==0 and taint and pg.danger(i,cell[0],cell[2],owners,taint) and not all(e in fixed for e in charts[i]):
                    stalled.extend(charts[i])
                if len(charts[i])==3 and len(cell[1])==1 and moved and any(e in moved for e in charts[i]):
                    keys,inner,q=cell
                    x=np.asarray([moved.get(e,v[list(e)].mean(0)) for e in keys[1::2]]).mean(0)
                    cell=(keys,[x],q)
                if trial==0 and len(charts[i])<=12 and len(cell[1]) and not all(e in fixed for e in charts[i]):
                    pts=np.array([v[e] if isinstance(e,int) else moved.get(e,v[list(e)].mean(0)) for e in cell[0]]+list(cell[1]))
                    ang=construct.quality(pts,cell[2])[0]
                    if ang.min()<0 or ang.max()>179.95:stalled.extend(charts[i])
                cells.append(cell)
            except (ValueError,RuntimeError) as exc:
                if all(e in fixed for e in charts[i]) or trial==4:
                    raise ValueError(f'chart {i} span {len(charts[i])} failed: {exc}') from exc
                stalled.extend(charts[i])
        if not stalled:break
        fixed.update(stalled)
    split-=dropped
    changes=pg.relay(v,original,patches,owners,charts,split,covered,moved,cells,min(.0069,delta)) if relay and move else {}
    turn=atlas._ports_at_turns(v,cells,moved)
    inner=sum(len(x[1]) for x in cells)
    V=len(shared)+len(split)+inner
    Q=sum(len(x[2]) for x in cells)
    need(V-Q==chi,'domain charge')
    rec=dict(Q=Q,V=V,capQ=cap,excess=Q-cap,eligible=Q<=cap,inner=inner,added_shared=len(split),
             arc_points=len(shared),turn_cost=turn,domains=len(cells),cycles=cycles,
             three_before=initial,three_after=sum(len(r)==3 for r in charts),
             locked_before=len(initial_fixed),locked_after=len(fixed),
             support_mm=delta,relay=changes,bridges=len(blocks),tuned=tuned,frozen=frozen,rounds=trial+1,elimination=log)
    return rec,(rec,v,shared,split,cells,moved,original,t,move)

def emit(state):
    p,q,_=atlas.emit(state[:6])
    angles=construct.quality(p,q)[0]
    bad=angles.min(1)<=0
    if bad.any():
        from ..game.condition import project_corners
        ring=np.isin(q,q[bad]).any(1)
        second=np.isin(q,q[ring]).any(1)
        p=project_corners(p,q[second],delta=.000045,radius=.00065)
    if state[-1]:
        from . import port_fit
        p,state[0]["adjustment"]=port_fit.fit(state[-3],state[-2],p,q)
    from ..v3.float_guard import guard
    return guard(p,q),q,[]
