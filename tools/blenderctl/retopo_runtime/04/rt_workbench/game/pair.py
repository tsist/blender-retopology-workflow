"""Surface-preserving triangle matching and parity closure in millimetres."""

import numpy as np


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _length(a):
    return np.sqrt(_dot(a, a))


def _pairs(v, f, tol):
    """Rank convex pairs. Both diagonals must fit; preserve distinct creases."""
    rows = np.stack((f, np.roll(f, -1, 1), np.roll(f, 1, 1)), 2).reshape(-1, 3)
    edges = {(a, b): i for i, (a, b, _) in enumerate(rows.tolist())}
    if len(edges) != len(rows):
        raise ValueError('repeated directed triangle edge')
    twins = np.array([edges.get((b, a), -1) for a, b, _ in rows.tolist()])
    if twins.min() < 0:
        raise ValueError('open triangle edge')
    i = np.where(np.arange(len(rows)) < twins)[0]
    j = twins[i]
    q = np.column_stack((rows[i, 0], rows[j, 2], rows[i, 1], rows[i, 2]))
    p = v[q]
    e = np.roll(p, -1, 1) - p
    lengths = _length(e)
    n = np.cross(e, np.roll(e, -1, 1))
    normals = n / np.maximum(_length(n)[..., None], 1e-20)
    axis = n.sum(1)
    axis /= np.maximum(_length(axis)[:, None], 1e-20)
    angles = _dot(n, axis[:, None]) / np.maximum(lengths*np.roll(lengths, -1, 1), 1e-20)
    bend = _dot(normals[:, 0], normals[:, 2])

    # Project along the normal common to both diagonals. The two
    # triangulations differ most at their projected crossing.
    warp = np.abs(_dot(p[:, 1] - p[:, 0], axis))
    ratio = lengths.max(1) / np.maximum(lengths.min(1), 1e-20)
    valid = (angles.min(1)>.01) & (bend>np.cos(np.deg2rad(28.))) & (warp <= .95*tol)
    cost = -np.log(np.maximum(angles.min(1),1e-20)) + .3*np.log(ratio) + warp / tol
    return i[valid]//3, j[valid]//3, q[valid], cost[valid]


def _match(v, f, tol):
    """Grow alternating paths from each unpaired face, repair greedy dead ends."""
    a, b, quads, cost = _pairs(v,f,tol)
    links = [{} for _ in f]
    mate = [-1]*len(f)
    for k in np.argsort(cost,kind='stable').tolist():
        i,j = int(a[k]),int(b[k])
        links[i][j] = links[j][i] = k
        if mate[i] == mate[j] == -1:
            mate[i],mate[j] = j,i
    initial = mate.count(-1)
    for root in range(len(f)):
        if mate[root] != -1 or not links[root]:
            continue
        parent = {root: -1}
        queue = [root]
        for i in queue:
            for j in links[i]:
                if j in parent:
                    continue
                parent[j] = i
                if mate[j] == -1:
                    while j != -1:
                        t = parent[j]
                        mate[t], mate[j], j = j, t, mate[t]
                    break
                parent[mate[j]] = j
                queue.append(mate[j])
            else:
                continue
            break
    # Two diagonal deletions at an almost flat four-valent point can
    # leave a digon link. Restore the worst incident merge, then route.
    degree = np.bincount(f.ravel())
    removals = []
    for i,j in enumerate(mate):
        if i < j:
            k=links[i][j]
            x,y=quads[k,::2]
            degree[x]-=1
            degree[y]-=1
            removals.append((cost[k],x,y,i,j))
    for _,x,y,i,j in sorted(removals,reverse=True):
        if min(degree[x],degree[y])<3:
            mate[i]=mate[j]=-1
            degree[x]+=1
            degree[y]+=1
    cells = [quads[links[i][j]].tolist() for i,j in enumerate(mate) if i<j]
    cells += [f[i].tolist() for i,j in enumerate(mate) if j==-1]
    return cells,dict(initial_singles=initial,singles=mate.count(-1),pairs=len(f)-len(cells))


def _route(cells):
    """Close parity by weighted dual paths. Start singles in 3-split state.

    Expensive traversal of a triangle changes its three splits to one.
    This preserves connectivity and works across isolated odd islands.
    """
    import heapq
    opposite = {(a,b): i for i,face in enumerate(cells)
                for a,b in zip(face,face[1:]+face[:1])}
    adj = [[opposite[b,a] for a,b in zip(face,face[1:]+face[:1])] for face in cells]
    cuts = [set(j for j in adj[i] if len(cells[j])==3 or len(face)==3)
            for i,face in enumerate(cells)]
    odd = {i for i,x in enumerate(cuts) if (len(cells[i])+len(x))%2}
    initial = len(odd)
    for root in sorted(odd):
        if root not in odd:continue
        odd.remove(root)
        todo = [(0,root)]
        parent = {root:-1}
        best = {root:0}
        while todo:
            d,i = heapq.heappop(todo)
            if d > best[i]:continue
            if i in odd:break
            for j in adj[i]:
                if j == parent[i]:continue
                step = 20 if len(cells[j])==3 else 1
                if len(cells[i])==4:
                    new = cuts[i]^{j}
                    if i != root:new ^= {parent[i]}
                    if len(new)==2 and abs(adj[i].index(min(new))-adj[i].index(max(new)))!=2:
                        step+=2
                if d+step < best.get(j,1<<60):
                    best[j]=d+step
                    parent[j]=i
                    heapq.heappush(todo,(d+step,j))
        if i not in odd:raise ValueError('unreachable odd cell')
        odd.remove(i)
        while i != root:
            j=parent[i]
            cuts[i]^={j}
            cuts[j]^={i}
            i=j
    return adj,cuts,initial


def _shorten(v,cells,adj,cuts,tol):
    """Shorten the T-join by elementary cycles in the dual graph.

    A one-cut triangle can borrow a little area from its coplanar quad
    neighbour. Never bend a hard edge to obtain a topological fourth corner.
    """
    from collections import defaultdict
    choices = []
    stars = defaultdict(list)
    for i,face in enumerate(cells):
        for k,a in enumerate(face):
            j=adj[i][k]
            stars[a].append((i,{adj[i][k-1],j}))
            if len(face)==3 and len(cells[j])==4:
                choices.append((i,j,a,face[k-2],face[k-1],*cells[j]))
    can = {}
    if choices:
        z=np.asarray(choices)
        a,b,c=v[z[:,2:5]].transpose(1,0,2)
        x=v[z[:,5:]]
        mid=(a+b)/2
        toward=x.mean(1)-mid
        axis=np.cross(b-a,c-a)
        axis/=np.maximum(_length(axis)[:,None],1.e-20)
        drift=np.abs(_dot(x-mid[:,None],axis[:,None])).max(1)
        # Limit the inward jog to a fraction of the supporting edge.
        weight=np.minimum(.35,.22*_length(b-a)/np.maximum(_length(toward),1e-20))
        candidate=mid+toward*weight[:,None]
        e=np.stack((candidate-a,b-candidate,c-b,a-c),1)
        n=np.roll(e,-1,1)
        turn=_dot(np.cross(e,n),axis[:,None])/np.maximum(_length(e)*_length(n),1.e-20)
        valid=(drift<.01*tol)&(turn.min(1)>.035)
        can={(int(z[k,0]),int(z[k,1])):candidate[k] for k in np.where(valid)[0]}

    def cost(i,s):
        if len(cells[i])==3:
            if len(s)==3:return 5
            if (i,next(iter(s))) in can:return 1
            return 9
        if not s:return 0
        if len(s)==4:return 6
        j,k=s
        return 2 if abs(adj[i].index(j)-adj[i].index(k))==2 else 4
    def gain(star):
        return sum(cost(i,cuts[i])-cost(i,cuts[i]^both) for i,both in star)
    saved = 0
    for _ in range(4):
        ranked=[(gain(star),a) for a,star in stars.items()]
        change=0
        for score,a in sorted(ranked,reverse=True):
            if score<=0:break
            star=stars[a]
            actual=gain(star)
            if actual>0:
                for i,both in star:cuts[i]^=both
                change+=actual
        if not change:break
        saved+=change
    # The symmetric difference of two incident vertex cycles can bypass a
    # local minimum in which either single change would require a kite.
    def rim(a,b):
        touched = dict(stars[a])
        for i,two in stars[b]:
            touched[i]=touched.get(i,set())^two
        return [(i,s) for i,s in touched.items() if s]
    ranked=[]
    for face in cells:
        for a,b in zip(face,face[1:]+face[:1]):
            if a>=b:continue
            score=gain(rim(a,b))
            if score>0:ranked.append((score,a,b))
    for score,a,b in sorted(ranked,reverse=True):
        path=rim(a,b)
        actual=gain(path)
        if actual>0:
            for i,mask in path:cuts[i]^=mask
            saved+=actual

    jogs={}
    for i,j in can:
        if cuts[i]=={j}:
            face=cells[i]
            k=adj[i].index(j)
            edge=tuple(sorted((face[k],face[(k+1)%3])))
            jogs[edge]=can[i,j]
    return jogs,saved//2



def _divide(v,cells,adj,cuts,jogs):
    """Face-local templates with one midpoint shared by both incident cells."""
    p = list(v)
    mid = {}
    q = []
    forms = {}
    def add(x):
        p.append(x)
        return len(p)-1
    for i,face in enumerate(cells):
        mask = [k for k,j in enumerate(adj[i]) if j in cuts[i]]
        form = (len(face),len(mask))
        if not mask:
            q.append(face)
            continue
        def split(k):
            a,b = face[k%len(face)],face[(k+1)%len(face)]
            edge = min(a,b),max(a,b)
            if edge not in mid:mid[edge] = add(jogs.get(edge,(p[a]+p[b])/2))
            return mid[edge]
        if len(mask)==len(face):
            center = add(v[face].mean(0))
            for k,a in enumerate(face):
                q.append([a,split(k),center,split(k-1)])
        elif form==(4,2):
            x,y = mask
            if y-x==3:x,y=y,x
            a,b,c,d = face[x:]+face[:x]
            m,n = split(x),split(y)
            if y-x==2:
                q.extend([[a,m,n,d],[m,b,c,n]])
                form = 'opposite'
            else:
                t=add((p[m]+p[n]+p[d])/3)
                q.extend([[m,b,n,t],[n,c,d,t],[d,a,m,t]])
                form = 'adjacent'
        elif form==(3,1):
            # A collinear boundary station cannot be the corner of a quad.
            # Use a convex inner kite and four trapezoids within the triangle.
            x=mask[0]
            a,b,c = face[x:]+face[:x]
            m=split(x)
            border=[a,m,b,c]
            if (min(a,b),max(a,b)) in jogs:
                q.append(border)
                forms['jog']=forms.get('jog',0)+1
                continue
            center=(p[m]+p[c])/2
            inner=[add(.58*p[j]+.42*center) for j in border]
            p[inner[1]]=.80*p[m]+.20*center
            q.append(inner)
            for k,h in enumerate(inner):
                q.append([border[k-1],border[k],h,inner[k-1]])
        else:
            raise ValueError('invalid parity template')
        forms[str(form)] = forms.get(str(form),0)+1
    return np.array(p), np.array(q), forms


def _lawson(v,f,tol):
    """Flip near-coplanar diagonals when the worst triangle improves."""
    f=f.copy()
    limit=min(1.e-6,tol*.001)
    total=0
    for _ in range(12):
        a,b,q,_=_pairs(v,f,limit)
        if not len(a):break
        p=v[q]
        def aspect(x):
            s=_length(np.roll(x,-1,1)-x)
            n=_length(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]))
            return n/np.maximum((s*s).sum(1),1.e-20)
        def shape(j):
            return np.minimum(aspect(p[:,[j,(j+1)%4,(j+2)%4]]),
                              aspect(p[:,[j,(j+2)%4,(j+3)%4]]))
        old=shape(0)
        gain=shape(1)-1.01*old
        legal=np.where(gain>1.e-10)[0]
        if not len(legal):break
        used=set()
        edges={(i,j) for face in f.tolist() for i,j in zip(face,face[1:]+face[:1])}
        accepted=[]
        for k in legal[np.argsort(-gain[legal],kind='stable')].tolist():
            i,j=a[k],b[k]
            x,y=q[k,1],q[k,3]
            if i not in used and j not in used and (x,y) not in edges:
                used.update((i,j))
                edges.update(((x,y),(y,x)))
                accepted.append(k)
        if not accepted:break
        f[a[accepted]]=q[accepted][:,[1,2,3]]
        f[b[accepted]]=q[accepted][:,[1,3,0]]
        total+=len(accepted)
    return f,total



def _trial(v,f,tol):
    from ..regrid.construct import quality
    cells,report = _match(v,f,tol)
    adj,cuts,report['odd'] = _route(cells)
    jogs,report['cycle_savings'] = _shorten(v,cells,adj,cuts,tol)
    for retry in range(2):
        p,q,report['templates'] = _divide(v,cells,adj,cuts,jogs)
        report['seam_points']=sum(map(len,cuts))//2
        report['interior_points']=len(p)-len(v)-report['seam_points']
        report['kite_points']=4*report['templates'].get('(3, 1)',0)
        angles,ratio=quality(p.astype('f').astype(float),q)
        if np.isfinite(angles).all() and angles.min()>0:
            bad=(angles.min(1)<3)|(angles.max(1)>177)
            long=int((ratio>20).sum())
            report.update(restore_jogs=bool(retry),points=len(p),quads=len(q),
                          long=long,extreme=int(bad.sum()))
            return p,q,report
        if not jogs:break
        # Simultaneous jogs can pinch the shared neighbour. Restore the
        # straight stations and insert kites; parity is unchanged.
        report['cycle_savings']-=4*len(jogs)
        jogs={}
    raise ValueError('non-convex quad at host precision')


def quadrangulate(v,f,tol=.01):
    """Quadrangulate a checked oriented single triangle shell in millimetres.

    tol controls candidate selection, not an acceptance certificate. Check
    final Blender tessellation, contacts and geometry against the original.
    Both constructions retain the input vertices and can add new ones.
    """
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('positive tolerance in mm required')
    v,f = np.asarray(v,float),np.asarray(f,dtype=int)
    p,q,r=_trial(v,f,tol)
    g,count=_lawson(v,f,tol)
    def penalty(s):
        return s['points']+.6*s['long']+.25*s['extreme']
    options=[dict(flips=0,points=len(p),long=r['long'],extreme=r['extreme'])]
    r['flips']=0
    if count:
        try:
            w,h,other=_trial(v,g,tol)
        except ValueError as exc:
            options.append(dict(flips=count,error=str(exc)))
        else:
            options.append(dict(flips=count,points=len(w),long=other['long'],extreme=other['extreme']))
            if penalty(other)<penalty(r):
                p,q,r=w,h,other
                r['flips']=count
    r.update(constructed=options,tol_mm=float(tol),added=len(p)-len(v))
    return p,q,r
