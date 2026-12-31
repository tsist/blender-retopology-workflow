"""Domain protection, shared-curve sampling and alternate residual connections."""
from collections import defaultdict
import numpy as np
from ..v3 import atlas
from ..regrid import construct
from ..regrid.source import need

def trim(v,patches,inc,slack,radius):
    """Measure whole support strips before removing any knot. Keep both
    incidences of every fine contour on a narrow or self-pinching chart.
    """
    compressed,shared=atlas.junctions(v,patches,inc,slack)
    frozen=set()
    for (n,rings),(_,test) in zip(patches,compressed):
        if len(rings)!=1:continue
        r=rings[0]
        if len(r)<4:continue
        x=v[r]-v[r[0]]
        d=np.roll(x,-1,axis=0)
        area=abs(np.sum(np.cross(x,d),0)@n)
        length=np.linalg.norm(d-x,axis=1).sum()
        width=area/max(length,1.e-12)
        # A local move on a straight rail can turn the infinitesimal
        # projected ear into a long fold. Transport it as a rigid line:
        # no displacement if its endpoints are shared by other charts.
        if len(r)>=5:
            tangent=d-x
            length_ray=np.linalg.norm(tangent,axis=1)
            unit=tangent/np.maximum(length_ray,1.e-18)[:,None]
            straight=np.sum(unit*np.roll(unit,1,axis=0),axis=1)>.999999999
            if straight.any():
                ids=np.nonzero(straight)[0]
                radius[np.asarray(r)[(ids[:,None]+[-1,0,1])%len(r)]]=0.
        if width<.026:
            frozen.update(r)
            shared.update(r)
        elif np.any(radius[r]):
            radius[r]=np.minimum(radius[r],width*.07)
    radius[sorted(frozen)]=0.
    a=[(n,[[i for i in r if i in shared] for r in rings]) for n,rings in patches]
    return a,shared,len(frozen)

def _height(v,tri):
    x=v[tri]
    cr=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
    return np.linalg.norm(cr,axis=1)/np.maximum(np.linalg.norm(np.roll(x,1,1)-x,axis=-1).max(1),1.e-12)

def weights(v,t,r):
    local=_height(v,t)
    # Do not move a thin junction through its neighbouring support.
    np.minimum.at(r,t.ravel(),np.repeat(local*.08,3))
    return r

def danger(i,keys,q,owners,taint):
    """Reject a face diagonal shortcut across a non-straight seam when
    both legs appear on the same other chart. Such a diagonal produces
    overlap in a coplanar adjoining sheet even if the quad is convex."""
    if len(keys)>24:return False
    for row in q.tolist():
        for k,b in enumerate(row):
            a,c=row[k-1],row[(k+1)%4]
            if max(a,b,c)>=len(keys):continue
            a,b,c=keys[a],keys[b],keys[c]
            if not all(isinstance(x,int) for x in [a,b,c]):continue
            e=atlas.edge(a,b);f=atlas.edge(b,c)
            if e not in owners or f not in owners:continue
            u,w=owners[e],owners[f]
            if i in u and i in w and sum(u)==sum(w) and (i,b) in taint:return True
    return False

def risky(v,patches,owners):
    triples=[]
    for i,(n,rings) in enumerate(patches):
        for r in rings:
            if len(r)<4 or len(r)>24:continue
            for j,b in enumerate(r):
                a,c=r[j-1],r[(j+1)%len(r)]
                if sum(owners[atlas.edge(a,b)])==sum(owners[atlas.edge(b,c)]) and len(patches[sum(owners[atlas.edge(a,b)])-i][1][0])>12:
                    triples.append((i,a,b,c))
    if not triples:return set()
    z=np.asarray(triples)
    x=v[z[:,1:]]
    a,b,c=x.transpose(1,0,2)
    u=b-a;w=c-b
    near=np.einsum('ij,ij->i',u,w)>.99*np.linalg.norm(u,axis=1)*np.linalg.norm(w,axis=1)
    return set(map(tuple,z[near][:,[0,2]].tolist()))


def _bridge(x,r):
    """Parameterize a 4-valent crossing, with continuous wedge radii r.
    Point order is A, AB, B, CB, C, CD, D, AD, AC.
    """
    a,b,c,d=x.transpose(1,0,2)
    return np.stack((a,a+r*(b-a),b,c+r*(b-c),c,c+r*(d-c),d,a+r*(d-a),(a+c)*.5),axis=1)

def bridges(v,raw,patches,charts,owners,limit):
    """Remove pairs of residual 3-poles across a curved hinge. The
    cross-point is on AC; the new BD arcs meet the *same* parametric
    location on both sides. Wedge transverse width is proportional to
    the radius. Bound it jointly by the original hinge's gap and the
    amount of motion used by the surrounding charts.
    """
    twins={}
    for i,(n,rings) in enumerate(patches):
        if len(charts[i])==3:
            a,b,c=rings[0]
            twins[a,b]=c,i;twins[b,c]=a,i;twins[c,a]=b,i
    rows=[]
    for (a,c),(d,j) in twins.items():
        if a<c and (c,a) in twins:
            b,i=twins[c,a]
            rows.append((a,b,c,d,i,j))
    if not rows:return [],set(),set(),{},0
    ar=np.asarray(rows)[:,:4]
    a,b,c,d=raw[ar].transpose(1,0,2)
    n=np.cross(c-a,d-b)
    gap=np.abs(np.einsum('ij,ij->i',n,b-a))/np.maximum(np.linalg.norm(n,axis=1),1.e-18)
    reserve=np.linalg.norm((v-raw)[ar],axis=-1).max(1)
    fraction=np.minimum(.5,(limit-reserve)/np.maximum(gap,1.e-9))
    xy=_bridge(v[ar],fraction[:,None])
    conn=np.array([[0,1,8,7],[2,3,8,1],[4,5,8,3],[6,7,8,5]])
    ids=(np.arange(len(ar))[:,None,None]*9+conn).reshape(-1,4)
    angles,rat=construct.quality(xy.reshape(-1,3),ids)
    shape=np.minimum(angles.min(1),180-angles.max(1)).reshape(-1,4).min(1)
    ratio=rat.reshape(-1,4).max(1)
    ok=(shape>3.1)&(ratio<20)&(fraction>=.18)
    priority=fraction+shape*.011-.045*ratio
    taken=set();cut=set();blocks=[];moved={};static=set()
    active=0
    for k in np.argsort(-priority,kind='stable').tolist():
        if not ok[k]:continue
        a,b,c,d,i,j=rows[k]
        if i in taken or j in taken:continue
        keys=[a,atlas.edge(a,b),b,atlas.edge(b,c),c,atlas.edge(c,d),d,atlas.edge(a,d)]
        edges=keys[1::2]
        if any(e in moved for e in edges):continue
        if fraction[k]<.5:
            if any(e in static or any(len(charts[h])!=3 for h in owners[e]) for e in edges):continue
            for m in (1,3,5,7):moved[keys[m]]=xy[k,m]
            active+=1
        else:static.update(edges)
        taken.update([i,j])
        cut.add(atlas.edge(a,c))
        blocks.append((keys,[xy[k,-1]],conn.copy()))
    return blocks,taken,cut,moved,active


def _jog(v,raw,a,b,c,ni,nj,limit):
    """Replace the AB crease between two charts by a curved segment with
    a *shared* off-edge knot. Stay inside the geometric error corridor.
    """
    u=v[b]-v[a]
    length=float(np.sqrt(u@u))
    if length<1.e-5 or ni@nj<.65:return
    u=u/length
    d=v[c]-v[a]
    span=d-(d@u)*u
    width=np.linalg.norm(span)
    if width<.04*length:return
    # The bisector minimizes the worst normal component on the two sheets.
    x=np.cross(nj,u)
    if span@x>0:x=-x
    x=x-span/width
    x/=np.linalg.norm(x)
    drift=max(abs(x@ni),abs(x@nj))
    mid=.5*(v[a]+v[b])
    spent=np.linalg.norm(mid-.5*(raw[a]+raw[b]))
    step=min(.08*length,.17*width,(limit-spent)/max(1e-12,drift))
    if step<.016*length:return
    return mid+x*step

def _stats(v,cell,moved):
    keys,inner,q=cell
    pts=np.asarray([v[e] if isinstance(e,int) else moved.get(e,v[list(e)].mean(0)) for e in keys]+list(inner))
    ang,ratio=construct.quality(pts.astype('f').astype(float),q)
    margin=np.minimum(ang.min(1),180-ang.max(1))
    d={k:int(n) for k,n in zip(keys,np.bincount(q.ravel()))}
    return d,len(q),int(sum(margin<3)),int(sum(ratio>20)),float(margin.min())

def relay(v,raw,patches,owners,charts,split,covered,moved,cells,limit=.0069):
    """Each update flips a closed cycle on the *dual* graph, changes
    parity on every incident arc twice, moves each remaining splitter
    into its neighbour and re-solves every affected polygon. Price all
    interior points and ports before committing the new graph.
    """
    from collections import Counter,ChainMap
    stars=defaultdict(list)
    index={}
    for i,(n,rings) in enumerate(patches):
        if i not in covered:index[i]=len(covered)//2+len(index)
        for r in rings:
            for k,a in enumerate(r):
                stars[a].append((i,atlas.edge(a,r[k-1]),atlas.edge(a,r[(k+1)%len(r)])))
    degree=Counter()
    for keys,inner,q in cells:
        degree.update(dict(zip(keys,np.bincount(q.ravel()).tolist())))
    candidates=[]
    for a,row in stars.items():
        if any(i in covered or len(charts[i])>14 for i,*_ in row):continue
        tri=[i for i,*_ in row if len(charts[i])==3]
        if not tri:continue
        jog={}
        outer=set()
        for i in tri:
            u=next(e for e in charts[i] if a not in e)
            j=sum(owners[u])-i
            if j in covered or j in tri or len(charts[j])>25 or u in moved:break
            dest=_jog(v,raw,*u,a,patches[i][0],patches[j][0],limit)
            if dest is None:break
            jog[u]=dest
            outer.add(j)
        else:
            ring={e for i,b,c in row for e in (b,c)}
            touched={i for i,*_ in row}|outer
            gain=len(tri)+2*len(ring&split)-len(ring)
            if gain>0 and not any(k in moved for k in ring):
                candidates.append((gain,a,ring,jog,touched))
    steps=reduced=freed=0
    busy=set()
    info={}
    for gain,a,ring,jog,touched in sorted(candidates,key=lambda a:(-a[0],a[1])):
        if touched&busy:continue
        if not all(u in split and u not in moved for u in jog):continue
        delta=Counter();old_cost=new_cost=bad=long=0
        changed={}
        choices=ChainMap(jog,moved)
        valid=True
        for i in sorted(touched):
            cuts={u for u in charts[i] if (u in split)!=(u in ring)}
            if i not in info:info[i]=_stats(v,cells[index[i]],moved)
            prev,oc,ob,ol,om=info[i]
            try:
                cell=atlas._chart(v,*patches[i],cuts,choices)
            except (ValueError,RuntimeError,ArithmeticError,IndexError):
                valid=False
                break
            current,nc,nb,nl,nm=_stats(v,cell,choices)
            if nm<min(om,2.7) or nm<=.01 or (len(charts[i])==3 and len(cuts)==1 and nc!=1):
                valid=False
                break
            delta.update(current);delta.subtract(prev)
            old_cost+=oc;new_cost+=nc;bad+=nb-ob;long+=nl-ol
            changed[i]=cell
        if not valid or bad>0 or long>0 or new_cost>=old_cost:continue
        if any(degree[k]+n in [1,2] for k,n in delta.items()):continue
        if any(degree[k]+n>max(6,degree[k]) for k,n in delta.items()):continue
        if sum(len(changed[i][1])-len(cells[index[i]][1]) for i in changed)+len(ring)-2*len(ring&split)!=new_cost-old_cost:continue
        for i in changed:cells[index[i]]=changed[i]
        steps+=1;reduced+=old_cost-new_cost;freed+=len(jog)
        moved.update(jog)
        split.symmetric_difference_update(ring)
        busy.update(touched);degree.update(delta)
    return dict(proposed=len(candidates),accepted=steps,released=freed,saved=reduced)
