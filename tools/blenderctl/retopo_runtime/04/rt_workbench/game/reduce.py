"""Geometry-only reduction of closed, oriented triangle shells in millimetres.

Batch quadric contractions, explicit crease polylines, face and link tests.
Cluster ancestry is retained until a two-way error audit accepts a batch
sequence.  This error test is sampled, not a continuous Hausdorff proof.
"""
import math
import numpy as np

from ..regrid import source, distance, intersect


def _dot(a,b):
    return np.einsum('...i,...i->...',a,b)


def _length(a):
    return np.sqrt(_dot(a,a))


def _unit(a):
    return a/np.maximum(_length(a)[...,None],1e-30)


def _adjacency(v,f):
    # Two oppositely wound triangles per edge, checked by source.shell.
    a,b,c=v[f].transpose(1,0,2)
    normal=_unit(np.cross(b-a,c-a))
    ids=np.sort(np.concatenate([f[:,[i,(i+1)%3]] for i in range(3)]),axis=1)
    order=np.lexsort(ids.T)
    l,r=order[::2],order[1::2]
    return ids[l],normal,l%len(f),r%len(f)


def _features(v,edges,n,l,r):
    # Propagate the original creases, not new fold angles after a collapse.
    sharp=edges[_dot(n[l],n[r])<math.cos(math.radians(25))]
    links=[[] for _ in v]
    for a,b in sharp.tolist():
        links[a].append(b)
        links[b].append(a)
    rank=np.zeros(len(v),int)
    for i,adj in enumerate(links):
        if not adj:
            continue
        rank[i]=2
        if len(adj)==2:
            x,y=v[adj]-v[i]
            if x@y<-.8660254*math.sqrt((x@x)*(y@y)):
                rank[i]=1
    return sharp,rank


def _quadrics(v,f,n):
    # Accumulate in a translated frame for mechanical models far from the origin.
    plane=np.column_stack((n,-_dot(v[f[:,0]],n)))
    q=plane[:,:,None]*plane[:,None,:]
    Q=np.zeros((len(v),4,4))
    for i in range(3):
        np.add.at(Q,f[:,i],q)
    return Q


def _to_line(x,a,b):
    d=b-a
    t=np.clip(_dot(x-a,d)/np.maximum(_dot(d,d),1e-30),0,1)
    return _length(x-a-t[:,None]*d)


def _candidates(p,Q,edge,crease,rank,locked,tol):
    a,b=edge.T
    def code(x):
        return x[:,0]*len(p)+x[:,1]
    curve=(rank[a]!=0)&(rank[b]!=0)
    # Two creases can merge only along their existing original chain.
    valid=~locked[a]&~locked[b]&~((rank[a]==2)&(rank[b]==2))
    valid&=~curve|np.isin(code(edge),code(crease))
    edge=edge[valid]
    a,b=edge.T
    A,B=p[a],p[b]
    length=_length(B-A)
    q=Q[a]+Q[b]
    mid=(A+B)*.5
    H=q[:,:3,:3]
    rhs=-(q[:,:3,3]+np.einsum('ijk,ik->ij',H,mid))
    delta=np.linalg.solve(H+1e-8*np.eye(3),rhs[...,None])[...,0]
    opt=mid+delta
    opt[_length(delta)>length*.6]=mid[_length(delta)>length*.6]
    curve=(rank[a]==1)&(rank[b]==1)
    # Reuse the curvature estimate as an additional candidate.
    # Measure both adjacent chord errors explicitly before accepting it.
    cn=np.zeros(len(p),int)
    for i in (0,1):
        np.add.at(cn,crease[:,i],crease[:,1-i])
    left,right=p[cn[a[curve]]-b[curve]],p[cn[b[curve]]-a[curve]]
    bend=_unit(A[curve]-left)-_unit(right-B[curve])
    arc=mid.copy()
    arc[curve]+=bend*(length[curve,None]/12)
    score=np.full(len(edge),np.inf)
    point=mid.copy()
    # Endpoints are important for runs of planar triangles adjacent to a crease.
    for x in (A.copy(),B.copy(),mid,opt,arc):
        x[rank[a]>rank[b]]=A[rank[a]>rank[b]]
        x[rank[b]>rank[a]]=B[rank[b]>rank[a]]
        h=np.column_stack((x,np.ones(len(x))))
        cost=np.sqrt(np.maximum(np.einsum('ij,ijk,ik->i',h,q,h),0))
        # A sharp chain is tested as a curve, not just as averaged planes.
        if np.any(curve):
            z,u,w=x[curve],A[curve],B[curve]
            err=np.maximum.reduce((_to_line(z,u,w),_to_line(u,left,z),_to_line(w,z,right)))
            cost[curve]=np.maximum(cost[curve]*.23,err)
        choose=cost<score
        score[choose]=cost[choose]
        point[choose]=x[choose]
    # Low cost planar edges first. Short ties improve tessellation in open fields.
    ok=score<tol*.995
    key=score+length*.0003*tol
    ids=np.flatnonzero(ok)
    ids=ids[np.argsort(key[ids],kind='stable')]
    return edge[ids],point[ids]


def _rails(p,f,edge,crease,rank,locked,tol,goal):
    """Jointly shorten regular neighbouring crease rails.

    Over a run P,A,B,Q approximate P--A--B--Q by P'--M'--Q'.
    For a small constant turn u and segment length s, the sag at A
    and B is s*sin(u)/3. Move the three surviving points outward by
    half this amount. Coarsen matching rails in phase across their wall.
    """
    remap=np.arange(len(p))
    chain=[set() for _ in p]
    links=[set() for _ in p]
    for a,b in crease.tolist():
        chain[a].add(b); chain[b].add(a)
    for a,b in edge.tolist():
        links[a].add(b); links[b].add(a)
    a,b=crease[((rank[crease]==1)&~locked[crease]).all(axis=1)].T
    if not len(a) or not goal:
        return p,remap
    l=np.array([(chain[i]-{j}).pop() for i,j in zip(a,b)])
    r=np.array([(chain[j]-{i}).pop() for i,j in zip(a,b)])
    prev,A,B,nxt=p[l],p[a],p[b],p[r]
    L,M,R=A-prev,B-A,nxt-B
    d1,d2,d3=map(_unit,[L,M,R])
    scale=_length(M)
    offset=(d1-d3)*(scale[:,None]/12)
    # Only commit regular, gently curving runs away from junctions.
    ok=(_length(offset)>tol*.53)&(_length(offset)<tol*.995)
    ok&=(_length(d1-2*d2+d3)<.24*_length(d1-d3))
    ok&=(abs(_length(L)/scale-1)<.035)&(abs(_length(R)/scale-1)<.035)
    ok&=(rank[l]==1)&(rank[r]==1)&~locked[l]&~locked[r]
    k=np.flatnonzero(ok)
    if not len(k):
        return p,remap
    # Index edges in both directions and gather equivalent parallel strips.
    lookup={(int(a[i]),int(b[i])):i for i in k}
    lookup.update({(y,x):i for (x,y),i in list(lookup.items())})
    connected={i:set() for i in k}
    for i in k:
        for m in links[a[i]]-chain[a[i]]:
            for n in chain[m]&links[b[i]]:
                j=lookup.get((m,n))
                if j is None or abs(d2[i]@d2[j])<.9994:
                    continue
                if abs((p[m]-A[i])@d2[i])>scale[i]*.18:
                    continue
                connected[i].add(j)
                connected[j].add(i)
    groups=[]
    seen=set()
    for i in k:
        if i in seen:
            continue
        group=[i]
        seen.add(i)
        for j in group:
            for u in sorted(connected[j]-seen):
                seen.add(u)
                group.append(u)
        groups.append(group)
    # A selected edge excludes the preceding and following crease vertices.
    groups.sort(key=lambda g:-len(g))
    taken=set()
    survivor=set()
    chosen=[]
    for g in groups:
        if len(chosen)+len(g)>goal:
            continue
        if any(a[i] in survivor or b[i] in survivor or l[i] in taken or r[i] in taken
               or len(links[a[i]]&links[b[i]])!=2 for i in g):
            continue
        if len({x for i in g for x in (a[i],b[i])})!=2*len(g):
            continue
        chosen.extend(g)
        taken.update(a[g],b[g])
        survivor.update(a[g],b[g],l[g],r[g])
    if not chosen:
        return p,remap
    # Test the actual simplified surface normals before committing. Drop
    # contractions involved in a fold or degenerate scrap of the original fan.
    before=p[f]
    normals=_unit(np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0]))
    for _ in range(4):
        new=p.copy()
        remap=np.arange(len(p))
        ma,mb,ml,mr=a[chosen],b[chosen],l[chosen],r[chosen]
        remap[mb]=ma
        new[ma]=(p[ma]+p[mb])*.5+offset[chosen]
        for ids in [ml,mr]:
            u,w=np.array([sorted(chain[i]) for i in ids]).T
            # Rotate the offset into the neighbouring vertex frame.
            correction=_unit(p[ids]-p[u])+_unit(p[ids]-p[w])
            # Bound the offset near a junction or nonuniform sampling change.
            new[ids]=p[ids]+_unit(correction)*_length(offset[chosen])[:,None]
        updated=remap[f]
        live=(updated!=np.roll(updated,1,axis=1)).all(1)
        u,v,w=new[updated].transpose(1,0,2)
        normal=np.cross(v-u,w-u)
        bad=live&((_dot(_unit(normal),normals)<.65)|(_length(normal)<1e-9))
        if not bad.any():
            # The link test above applies to each individual contraction.
            # Across rails, a group can still pinch a thin handle, or remove
            # the last independent edges around a low-valence corner. Require
            # a closed shell with exactly two lost triangles per contraction.
            keep,indices=np.unique(updated[live],return_inverse=True)
            if len(keep)!=len(p)-len(ma) or live.sum()!=len(f)-2*len(ma):
                break
            try:
                source.shell(new[keep],indices.reshape(-1,3))
            except ValueError:
                break
            return new,remap
        ban=set(f[bad].ravel())
        chosen=[i for i in chosen if not ({l[i],a[i],b[i],r[i]}&ban)]
        if not chosen:
            break
    return p,np.arange(len(p))


def _contract(p,f,Q,crease,rank,locked,tol,goal):
    parent=np.arange(len(p))
    deaths=0
    batches=[]
    parent0=np.arange(len(p))
    edge,_,_,_=_adjacency(p,f)
    original=p
    p,parent=_rails(p,f,edge,crease,rank,locked,tol,goal)
    b=np.flatnonzero(parent!=parent0)
    if len(b):
        a=parent[b]
        locked=locked|(_length(p-original)>1e-12)
        Q[a]+=Q[b]
        f=parent[f]
        f=f[(f!=np.roll(f,1,axis=1)).all(axis=1)]
        crease=np.sort(parent[crease],axis=1)
        crease=crease[crease[:,0]!=crease[:,1]]
        deaths=len(b)
        batches.append(len(b))
    while deaths<goal:
        edge,n,_,_=_adjacency(p,f)
        choices,where=_candidates(p,Q,edge,crease,rank,locked,tol)
        if not len(choices):
            break
        graph=[set() for _ in p]
        for a,b in edge.tolist():
            graph[a].add(b)
            graph[b].add(a)
        stars=[set() for _ in p]
        for j,row in enumerate(f.tolist()):
            for a in row:
                stars[a].add(j)
        batch=[]
        busy=set()
        for i,(a,b) in enumerate(choices.tolist()):
            if a in busy or b in busy:
                continue
            common=graph[a]&graph[b]
            if len(common)!=2 or any(len(graph[k])<=3 for k in common):
                continue
            batch.append(i)
            busy.update(graph[a],graph[b])
        if not batch:
            break
        # Validate every surviving triangle in affected stars, in parallel.
        picked=choices[batch]
        positions=where[batch]
        ids=[]; owners=[]
        for j,(a,b) in enumerate(picked.tolist()):
            star=stars[a]^stars[b]
            ids.extend(star)
            owners.extend([j]*len(star))
        owner=np.asarray(owners)
        test=p.copy()
        test[picked[:,0]]=test[picked[:,1]]=positions
        u,v,w=test[f[ids]].transpose(1,0,2)
        normal=np.cross(v-u,w-u)
        area=_length(normal)
        unsafe=(_dot(normal,n[ids])<.65*area)|(area<1e-9)
        good=np.ones(len(batch),bool)
        good[owner[unsafe]]=False
        take=np.flatnonzero(good)[:goal-deaths]
        if not len(take):
            break
        a,b=picked[take].T
        remap=np.arange(len(p))
        remap[b]=a
        p[a]=positions[take]
        Q[a]+=Q[b]
        rank[a]=np.maximum(rank[a],rank[b])
        f=remap[f]
        f=f[(f!=np.roll(f,1,axis=1)).all(axis=1)]
        parent=remap[parent]
        crease=np.sort(remap[crease],axis=1)
        crease=crease[crease[:,0]!=crease[:,1]]
        deaths+=len(a)
        batches.append(len(a))
    live,inv=np.unique(f,return_inverse=True)
    return p[live],inv.reshape(-1,3),np.searchsorted(live,parent),batches


def simplify(v,f,tol=.01,ratio=.8,*,protect=()):
    """Return vertices, oriented triangles and measured diagnostic data.

    ratio is a requested retained fraction of BOTH input points and triangles.
    Topology and the sampled millimetre limit take precedence over ratio.
    protect is a list of original vertex indices (e.g. fit-critical rings).
    The result is a triangle mesh. A downstream quad conversion or export
    needs an independent audit, including actual diameters and editability.
    """
    v=np.asarray(v,dtype=np.float64)
    f=np.asarray(f)
    if f.dtype.kind not in 'iu':
        raise ValueError('integer triangle indices required')
    f=f.astype(np.int64,copy=False)
    if not (0<ratio<=1 and math.isfinite(tol) and tol>0 and f.ndim==2 and f.shape[1]==3):
        raise ValueError('positive finite tolerance, retained ratio (0,1] and triangles required')
    before=source.shell(v,f)
    origin=v.mean(axis=0)
    x=v-origin
    edge,n,l,r=_adjacency(x,f)
    crease,rank=_features(x,edge,n,l,r)
    Q=_quadrics(x,f,n)
    goal=max(len(v)-math.floor(len(v)*ratio),math.ceil((len(f)-math.floor(len(f)*ratio))/2))
    locked=np.zeros(len(v),bool)
    indices=np.asarray(list(protect))
    if indices.size:
        if indices.dtype.kind not in 'iu' or indices.ndim!=1 or indices.min()<0 or indices.max()>=len(v):
            raise ValueError('protect must be source vertex indices')
        locked[indices]=True
    trials=[]
    for iteration in range(8):
        p,t,lineage,batches=_contract(x.copy(),f,Q.copy(),crease,rank.copy(),locked,tol,goal)
        p+=origin
        # Exact retention of untouched coordinates, including protected pins.
        stay=(p[lineage]==x+origin).all(axis=1)
        p[lineage[stay]]=v[stay]
        after=source.shell(p,t)
        if after['chi']!=before['chi']:
            raise ValueError('Euler characteristic changed')
        audit=intersect.audit(p,t)
        stats=distance.surface(v,f,p,t,steps=4,per_face=True,refine=48)
        peak=max(stats[d]['max_mm'] for d in ('forward','reverse'))
        # Check a denser stencil before accepting any near-limit result,
        # including triangles whose worst point is not on an edge midpoint.
        if tol*.7<peak<=tol*.996 and not audit['hits']:
            stats=distance.surface(v,f,p,t,steps=8,per_face=True,refine=96)
        failed=set()
        for pair in audit['pairs']:
            failed.update(t[pair].ravel().tolist())
        for direction,tri in [('forward',lineage[f]),('reverse',t)]:
            errors=np.asarray(stats[direction].pop('face_mm'))
            failed.update(tri[errors>tol*.996].ravel().tolist())
        trials.append(dict(T=len(t),batches=batches,forward=stats['forward']['max_mm'],
                           reverse=stats['reverse']['max_mm'],contacts=audit['hits'],
                           rejected_clusters=len(failed)))
        if not failed:
            break
        locked|=np.isin(lineage,list(failed))
        if iteration==6:
            locked[:]=True
    if failed:
        raise ValueError('unsafe source geometry')
    report=dict(algorithm='constrained quadric + crease chord balance',tol_mm=float(tol),
                requested_ratio=float(ratio),before=before,after=after,
                achieved=bool(len(v)-len(p)>=goal),trials=trials,
                protected=int(indices.size),locked_corners=int((rank==2).sum()),sharp_edges=len(crease),surface=stats)
    return p,t,report
