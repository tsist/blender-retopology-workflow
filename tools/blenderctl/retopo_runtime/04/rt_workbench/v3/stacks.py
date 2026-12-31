"""Plan branched horizontal lands, stepped annuli and coupled open rails in mm.

Only isolated chart stencils are evaluated by the planner. Circular loops
are unconnected section samples until emit(). No whole-shell triangles,
welding, or global smoothing participate in the budget.
"""
import numpy as np
from ..regrid import regions,features,bands,layout,ruled,saddle,domains,construct,distance,allocate
from ..regrid.source import need,shell
from ..game import rails,planar
from ..v2 import stations

def _spacing(src,dst,pitch,wall,index,margin=.00974):
    """Alternate supporting-line errors on both rails with minimum widths."""
    p=dst[:,:2].copy()
    a=src[:,:2]
    sections=[]
    for h in np.unique(wall[:,2]):
        z=wall[wall[:,2]==h,:2]
        s=(z-a[0])@(a[-1]-a[0]); sections.append(z[np.argsort(s)])
    for it in range(8):
        mat=[]; residual=[]
        for x,y in [(x,p) for x in sections]+[(p,y) for y in sections if len(y)==len(a)]:

            edge=np.diff(y,axis=0)
            s=np.linalg.norm(edge,axis=1)
            u=edge/s[:,None]
            normal=u[:,::-1]*[1,-1]
            delta=x[:,None]-y[:-1]
            param=np.clip((delta*u).sum(2)/s,0,1)
            ix=np.argmin(np.linalg.norm(delta-param[:,:,None]*edge,axis=2),axis=1)
            for j,k in enumerate(ix):
                h=param[j,k]
                r=x[j]-y[k]-edge[k]*h
                d=np.linalg.norm(r)
                direction=r/d if d>1.e-8 else normal[k]
                row=np.zeros_like(p)
                if x is p:row[j]=direction
                else:row[k:k+2]=np.array([h-1,-h])[:,None]*direction
                mat.append(row);residual.append(d)

        Z=np.unique(wall[:,2]); H=np.c_[np.repeat(p,len(Z),0),np.tile(Z,len(p))]
        base=index.nearest(H)[0]
        for ix in np.where(base>margin-.001)[0]:
            row=np.zeros_like(p)
            row[ix//len(Z)]=(index.nearest(H[ix]+np.eye(3)[:2]*1.e-6)[0]-base[ix])/1.e-6
            mat.append(row);residual.append(base[ix])
        for i,d in enumerate(np.diff(p,axis=0)):
            s=np.linalg.norm(d)
            row=np.zeros_like(p)
            row[i:i+2]=np.array([[-1],[1]])*d/s
            if s>pitch+.02:continue
            mat.append(row);residual.append(s-pitch-margin)
        M=np.array(mat)
        M[:,[0,-1]]=0
        step=bands.feasibility(M.reshape(len(M),-1),np.array(residual),margin,500)
        p+=step.reshape(-1,2)
        if abs(step).max()<1.e-6:break
    return np.column_stack((p,dst[:,2]))

def _wall(g,k,i):
    """A wall and its chamfer share the same number of chords and wall rail."""
    mid=g.chain(k,i)
    lower=max((u for u in g.edges[i] if u!=mid),key=lambda u:len(g.raw(u)))
    upper=max((u for u in g.edges[k] if u!=mid),key=lambda u:len(g.raw(u)))
    b=g.raw(mid)
    a,c=(ruled.join(b,g.raw(u)) for u in (lower,upper))
    need(len(b)==len(c) and np.max(regions.dist(c-b,c[0]-b[0]))<.0001,'unmatched chamfer')
    source=g.f[g.faces[k]]
    wall=g.v[np.unique(source)]
    stride=np.linalg.norm(c[0]-b[0])
    choices=[]
    for n in range(max(2,int((len(b)-3)*.65)),len(b)-2):
        try:
            A=rails._fit(a,n)
            B=rails._fit(b,n,(g.v,source))
        except ValueError:
            continue
        before=float(stride/regions.dist(B[1:],B[:-1]).min())
        trial=[B]
        if before>19.78:
            trial.insert(0,_spacing(b,B,stride/19.78,wall,distance.TriangleIndex(g.v,source)))
        for D in trial:
            E=D+c[0]-b[0]
            p,q=ruled.walk([A,D,E])
            peak=0.
            for shift in (0,1):
                err=distance.surface(g.v,g.f[g.faces[i]+g.faces[k]],p,rails._tri(p,np.roll(q,shift,1)),steps=10,refine=16)
                peak=max(peak,err['forward']['max_mm'],err['reverse']['max_mm'])
            if peak>.00990:continue
            ang,r=construct.quality(p,q)
            if ang.min()<3 or ang.max()>177:continue
            choices.append(((int(sum(r>20)),n,float(r.max())),A,D,E,peak,before))
        if choices and min(x[0][0] for x in choices)==0:break
    need(choices,'no common full-height wall rail')
    (bad,n,ratio),A,D,E,peak,before=min(choices,key=lambda x:x[0])
    g.consume(i,*ruled.walk([A,D]),'recess-bevel')
    g.consume(k,*ruled.walk([D,E]),'recess-wall')
    g.logs.setdefault('walls',[]).append(dict(regions=[i,k],spans=n+2,peak=peak,
                  original_ratio=before,ratio=ratio,long=bad))

def _annulus(g,rows,precision):
    """Select a lip transition only if its buffer breaks even over the bore."""
    zones=[]
    center=np.mean([r['center'] for r in rows],axis=0)
    for a,b in zip(rows,rows[1:]):
        ids=set(a['loop'])|set(b['loop'])
        matches=[i for i in g.faces if set(np.unique(g.f[g.faces[i]]))==ids]
        need(len(matches)==1,'incomplete axial chart')
        zones+=matches
    need(len(rows)==9 and rows[1]['z']==rows[2]['z'] and rows[4]['z']==rows[5]['z'],
         'expected two planar lands on a stepped annulus')
    def odd(n):
        return n+1-n%2
    def resolution(row):
        return int(np.ceil(np.pi/np.arccos(1-.014/row['radius'])))
    foot=odd(resolution(rows[0]))
    start=odd(resolution(rows[2])-1)
    for outer in range(start,min(foot+1,start+6),2):
        raw,_=bands._fit_rings(g.v,g.f,rows,center,foot,outer)
        costs=bands._measure(g.v,g.f,rows,center,raw,48)
        err=max(max(m['radius'],m['diameter']) for m in costs)
        if err<.00992:break
    else:raise ValueError('no radial/diameter-constrained axial plan')
    ring=raw[:3]+[(raw[2]+raw[3])*.5]+raw[3:5]
    low=raw[5:]
    buffer=[]
    # Each column has four actual cross sections and an editable mid-loop.
    # A complete outer-width buffer protects the 4-valent land.
    inner=odd(int((outer*4-1)//5)-1)
    delta=(outer-inner)*5-outer
    choice=dict(equal=2*foot+9*outer,split=2*foot+5*outer+5*inner)
    if not precision and delta>0 and inner>=12:
        alt,e=stations._fit(g,rows,center,inner)
        if e<.00994:
            middle,rot=stations._bridge(ring[-1],alt[0],center)
            buffer=[middle]
            low=[np.roll(p,rot,axis=0) for p in alt]
            err=max(e,max(max(m['radius'],m['diameter']) for m in costs if m['layer']<5))
    low.insert(2,(low[1]+low[2])*.5)
    circuit=ring+buffer+low
    for path in g.paths[zones[0]]:
        if path[0][1][0] in rows[0]['loop']:
            need(len(path)==1,'branched foot aperture')
            g.share(path[0][0],ring[0])
    stations._lower(g,zones,rows,low)
    for u in g.edges[zones[-1]]:
        if g.other(zones[-1],u) not in zones:
            g.tangent[g.other(zones[-1],u)]=u
    for i in zones:g.labels[i]='stepped-annulus'
    g.groups.extend(ring[2:]+low[:-1])
    # Split the ledger at each actual source curve and each editable loop.
    spans=list(map(len,circuit))
    g.logs.setdefault('posts',[]).append(dict(regions=zones,segments=spans,
             alternatives=choice,error=err,buffer=bool(buffer),
             strips=[(m+n)//2 for m,n in zip(spans,spans[1:])]))
    return tuple(zones),circuit

def _curves(g,precision):
    """Route connected, nonplanar chart islands to their local stencil."""
    pending=set(g.faces)-set(g.labels)-set(g.normal)
    while pending:
        family=[min(pending,key=lambda j:(len(g.links[j]&pending),j))]
        pending.remove(family[0])
        for i in family:
            group=g.links[i]&pending
            pending-=group
            family.extend(sorted(group))
        if len(family)==1:
            i=family[0]
            if len(g.paths[i])>1:
                if precision:layout.stepped(g,i)
                else:_stepped(g,i)
            elif len(g.edges[i])!=4:raise ValueError('unresolved curved chart')
            elif min(len(g.raw(u)) for u in g.edges[i])==2:ruled.shoulder(g,i)
            else:ruled.slot(g,i)
        elif len(family)==2:
            i,k=sorted(family,key=lambda j:np.mean(g.v[g.f[g.faces[j]],2]))
            if any(sum(len(g.raw(u))==3 for u in g.edges[j])>=2 for j in family):
                layout.lip(g,i,k)
            else:_wall(g,k,i)
        elif len(family)==3:
            mid,=[i for i in family if len(g.links[i]&set(family))==2]
            ends=sorted(set(family)-{mid},key=lambda i:np.mean(g.v[g.f[g.faces[i]],0]))
            caps=[]
            for i in ends:
                choices=[j for j in g.links[mid]&g.links[i] if j in g.normal and abs(g.normal[j][2])<.001]
                need(len(choices)==1,'ambiguous seat plane')
                caps+=choices
            ids=[ends[0],mid,ends[1],*caps]
            for i,(p,q) in zip(ids,saddle.solve(g.v,g.f,[g.faces[j] for j in ids]),strict=True):
                if i in caps:
                    p=np.array(p,float)
                    for k in np.unique(g.f[g.faces[i]]):
                        if k in g.controls:p[regions.dist(p,g.v[k])<1.e-6]=g.controls[k]
                g.consume(i,p,q,'intersection')
        else:raise ValueError('unresolved curved island')

def _corridors(g,pitch):
    """Propagate a shared pair of long straight rails to BOTH plate faces."""
    free=set(g.faces)-set(g.labels)
    used=set()
    for i in sorted(free):
        if i in used or len(g.paths[i])!=1 or len(g.edges[i])!=6:continue
        straight=[u for u in g.edges[i] if u not in g.target and g.other(i,u) in free and len(g.raw(u))==2]
        if len(straight)<2:continue
        u,w=sorted(straight,key=lambda u:-np.linalg.norm(np.diff(g.get(u),axis=0)))[:2]
        a=g.get(u)
        b=ruled.join(a,g.get(w))
        sizes=regions.dist(a[1],a[0]),regions.dist(b[1],b[0])
        h=regions.dist(a,b).max()
        if min(sizes)<5*h or min(sizes)<pitch*2:continue
        if (a[1]-a[0])@(b[1]-b[0])<.99999*np.prod(sizes):continue
        count=int(np.ceil(max(sizes)/pitch))
        count+=1-count%2
        for key,r in ((u,a),(w,b)):
            g.share(key,np.linspace(r[0],r[1],count+1))
        used.add(i)
        g.logs.setdefault('corridors',[]).append(dict(region=i,segments=count,neighbors=[g.other(i,u),g.other(i,w)]))

def _subdivision_constraints(ctrl,layers):
    """First split of the creased bilinear rail including the middle-edge samples."""
    m=layers.shape[1]
    arc=np.eye(m)
    S=np.stack((arc,.5*(arc+np.roll(arc,-1,axis=0))),1).reshape(-1,m)
    A=np.array([[1.,0.],[.5,.5],[0.,1.]])
    interp=np.kron(A,S)
    extended=(interp@layers.reshape(-1,2)).reshape(3,2*m,2)
    data=[(int(z>=.5),2*z-int(z>=.5),src) for _,z,src in ctrl if 0<z<1]
    M,b=bands.constraints(data,extended,1.5)
    # Pull differential radius and polar angle back to the initial rails.
    raw=layers.reshape(-1,2)
    unit=bands.vector(bands.angle(raw))
    new=extended.reshape(-1,2)
    ortho=bands.vector(bands.angle(new))
    R=raw[:,::-1]*[-1,1]
    G=new[:,::-1]*[-1,1]/np.sum(new**2,axis=1,keepdims=True)
    transform=np.block([[interp*(ortho@unit.T),interp*(ortho@R.T)*1.5],
                        [interp*(G@unit.T)/1.5,interp*(G@R.T)]])
    active=np.abs(b)>.0085
    return M[active]@transform,b[active]

def _pocket(g,i,counts):
    v,t=g.v,g.f[g.faces[i]]
    top=max(g.paths[i],key=len)
    base=min(g.paths[i],key=len)[0][0]
    low=float(np.mean(g.raw(base)[:,2]))
    arcs=[r for u,r in top if len(r)>2]
    levels=sorted({float(v[r[0],2]) for r in arcs})
    end=levels[0]
    source=next(c for c in features.circles(v,g.f) if set(c['loop'])==set(g.arcs[base]))
    center=np.array(source['center'])
    orig=v[np.concatenate([r[:-1] for r in arcs]),:2]-center
    goal=sum(counts)
    phase=[]
    for r,count in zip(arcs,counts):
        a=np.unwrap(bands.angle(v[r,:2]-center))
        phase.extend(np.linspace(a[0],a[-1],count+1)[:-1])
    radii=np.full(goal,source['radius']+.5*source['radius']*np.pi**2*(1/goal**2-1/len(orig)**2))
    fixed=np.cumsum([0]+counts[:-1])
    ring=radii[:,None]*bands.vector(np.array(phase))
    ring[fixed]=orig[np.cumsum([0]+[len(r)-1 for r in arcs[:-1]])]
    layers=np.stack((ring,ring))
    edges=np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]))
    mask=(abs(v[edges[:,0],2]-low)<1.e-5)&(v[edges[:,1],2]>=end-1.e-5)
    X,Y=v[edges[mask],:2].transpose(1,0,2)-center
    Y=X+(Y-X)*((end-low)/(v[edges[mask,1],2]-low))[:,None]
    def samples(s):
        arr=[(0,j,bands.order((1-j)*X+j*Y)) for j in np.linspace(0,1,s+1)[1:]]
        return [(0,0.,bands.order(v[g.arcs[base][:-1],:2]-center)),*arr,(0,1.,bands.order(orig))]
    ctrl=samples(8)
    dense=samples(48)
    best=(1e3,None)
    for j in range(16):
        M,b=bands.constraints(ctrl,layers,1.5)
        extra,shift=_subdivision_constraints(ctrl,layers)
        M=np.vstack((M,extra));b=np.r_[b,shift]
        M[:,np.r_[goal+fixed,goal*3+fixed]]=0
        step=bands.feasibility(M,b,.00972,120)
        rad=np.linalg.norm(layers,axis=2)+step[:2*goal].reshape(2,-1)
        ang=bands.angle(layers)+np.clip(1.5*step[2*goal:],-.009,.009).reshape(2,-1)
        layers=rad[:,:,None]*bands.vector(ang)
        layers[-1,fixed]=ring[fixed]
        score=bands.evaluate(dense,layers)[0]
        if max(score[:2])<best[0]:best=(max(score[:2]),layers.copy())
        if best[0]<.00986 and np.abs(shift).max(initial=0)<.00986:break
        if 0<score[-1]<1 and all(abs(z[1]-score[-1])>.000001 for z in ctrl):
            ctrl.append(dense[int(round(score[-1]*48))])
    layers=best[1]
    entire=[]
    for j,(arc,n) in enumerate(zip(arcs,counts)):
        ids=np.arange(fixed[j],fixed[j]+n+1)%goal
        p=[np.column_stack((layers[ix,ids]+center,np.full(n+1,z))) for ix,z in enumerate((low,end))]
        if v[arc[0],2]>end:
            p.append(p[-1].copy())
            p[-1][:,2]=v[arc[0],2]
        entire.append(ruled.walk(p))
    return best[0],layout.weld(entire)

def _stepped(g,i):
    # A closed lower rail meets two pairs of ledges. The actual corners,
    # not fitted circle samples, are shared with adjacent landing planes.
    top=max(g.paths[i],key=len)
    arcs=[g.v[r] for u,r in top if len(r)>2]
    base=min(g.paths[i],key=len)
    need(len(base)==1,'open stepped socket')
    low=base[0][0]
    ref=next((c for c in features.circles(g.v,g.f) if set(c['loop'])==set(g.arcs[low])),None)
    need(ref is not None,'missing measured socket')
    attempts=[]
    if len(arcs)==4 and len({float(x[0,2]) for x in arcs})==2:
        lengths=np.array([np.linalg.norm(np.diff(x,axis=0),axis=1).sum() for x in arcs])
        start=max(9,int(np.pi/np.arccos(1-min(.5,.01/ref['radius']))))
        start-=1-start%2
        for n in range(start,min(start+6,len(ref['loop'])+1),2):
            demand=n*lengths/lengths.sum()
            part=np.rint(demand).astype(int)
            j=int(np.argmax(np.where(demand<demand.mean(),np.arange(len(arcs)),-1)))
            part[j]+=n-part.sum()
            if part.min()<3:continue
            counts=part.tolist()
            error,(p,q)=_pocket(g,i,counts)
            trial=dict(segments=counts,peak=error)
            attempts.append(trial)
            if error>.00991:continue
            peak=0.
            for d in (0,1):
                check=distance.surface(g.v,g.f[g.faces[i]],p,rails._tri(p,np.roll(q,d,1)),steps=12,refine=64)
                peak=max(peak,check['forward']['max_mm'],check['reverse']['max_mm'])
            trial['surface']=peak
            if peak>.00991:continue
            g.consume(i,p,q,'stepped-bore')
            g.logs.setdefault('pockets',[]).append(dict(region=i,chosen=n,attempts=attempts))
            return
    layout.stepped(g,i)
    g.logs.setdefault('pockets',[]).append(dict(region=i,chosen='retained',attempts=attempts))

def _entry(g,ids,interior,kind,spans=None):
    """Euler charge from oriented shared chains, independent of stencil faces."""
    ports=[u for i in ids for u in g.edges[i] if g.other(i,u) not in ids]
    seg=[len(g.get(u))-1 for u in ports] if spans is None else spans
    src=g.f[sum((g.faces[i] for i in ids),[])]
    # A triangulated domain has E=(3F+B)/2 including the cut edges.
    raw=sum(len(g.arcs[u])-1 for u in ports)
    chi=len(np.unique(src))-(len(src)+raw)//2
    B=sum(seg)
    need(not B%2,'odd Euler chart')
    return dict(regions=list(ids),kind=kind,arcs=[list(a) for a in ports],
                spans=seg,boundary=B,interior=interior,chi=chi,Q=B//2+interior-chi)

def _stencil(g,i,collar):
    """Partial outer collar: reserve spokes only on the wide side of a bore."""
    from ..regrid.paving import pave
    loops=g.loops(i)
    n=g.normal[i]
    d=np.cross(np.eye(3)[np.argmin(abs(n))],n)
    d/=np.linalg.norm(d)
    basis=np.stack((d,np.cross(n,d)),axis=1)
    org=loops[0][0]
    paths=sorted(loops,key=lambda p:-domains.area((p-org)@basis))
    flat=[(p-org)@basis for p in paths]
    hole=max(range(1,len(paths)),key=lambda j:len(paths[j]))
    row=flat[hole]
    center=(row.max(0)+row.min(0))*.5
    r=regions.dist(row,center)
    need(r.max()/r.min()<1.1,'irregular opening')
    direction=(row-center)/r[:,None]
    npts=len(row)
    remote=np.vstack([p for j,p in enumerate(flat) if j!=hole])
    gap=regions.dist(remote,center).min()
    rad=min(2.5*np.median(r),.83*gap)
    need(rad>r.max()*1.3,'no radial clearance')
    # For each sector inspect actual first ray hits of the other boundaries.
    reach=np.full(npts,np.inf)
    for j,p in enumerate(flat):
        if j==hole:continue
        edge=np.roll(p,-1,axis=0)-p
        den=bands.cross(direction[:,None],edge)
        den=np.where(abs(den)<1.e-10,np.nan,den)
        s=bands.cross(p-center,edge)/den
        u=bands.cross(p-center,direction[:,None])/den
        reach=np.minimum(reach,np.min(np.where((u>=0)&(u<=1)&(s>0),s,np.inf),axis=1))
    count=2*int(collar*npts*.5)
    need(2<=count<npts-1,'invalid sector')
    best=int(np.argmax([np.log(np.roll(reach,-i)[:count+1]).sum() for i in range(npts)]))
    ids=(best+np.arange(count+1))%npts
    # Circular hole winding is clockwise. Replacing part of its exposed
    # boundary by an outward sector preserves the domain parity.
    arc=center+direction[ids]*rad
    rim=np.roll(row,-best,axis=0)
    flat[hole]=np.vstack((rim[0],arc,rim[count:]))
    xy,q=pave(flat)
    shift=sum(map(len,flat[:hole]))
    inner=np.r_[shift,np.arange(1,count)+len(xy)-1,shift+count+2]
    outer=shift+1+np.arange(count+1)
    xy=np.vstack((xy,rim[1:count]))
    cells=np.column_stack((inner[:-1],inner[1:],outer[1:],outer[:-1]))
    q=np.vstack((q,cells))
    need(abs(sum(domains.area(a) for a in xy[q])-sum(domains.area((z-org)@basis) for z in paths))<1.e-5,
         'partial collar coverage')
    return org+xy@basis.T,q

def _plane_offers(g,i,guard):
    choices=[('plain',domains.plane(g,i))]
    if guard and len(g.paths[i])>1 and any(g.labels.get(j)=='stepped-bore' for j in g.links[i]):
        for span in (.48,.72,1):
            try:
                opt=domains.plane(g,i,collars=True) if span==1 else _stencil(g,i,span)
                choices.append(('collar-%.2f'%span,opt))
            except ValueError:
                continue
    offers=[]
    B=sum(map(len,g.loops(i)))
    normal=g.normal[i]
    d=np.cross(np.eye(3)[np.argmin(abs(normal))],normal)
    d/=np.linalg.norm(d)
    axis=np.stack((d,np.cross(normal,d)),axis=1)
    for style,(p,q) in choices:
        org=p[0]
        # Reindex by boundary ownership before adjusting *interior* points.
        boundary=np.vstack(g.loops(i))
        ids=np.argmin(regions.dist(boundary[:,None],p),axis=1)
        need(len(set(ids))==B and regions.dist(p[ids],boundary).max()<.00005,'boundary stencil')
        order=np.r_[ids,np.setdiff1d(np.arange(len(p)),ids)]
        p=p[order]
        q=order.argsort()[q]
        xy=(p-org)@axis
        angles,r=construct.quality(p,q)
        options=[0]
        if guard and r.max()>25 and len(q)>4:options+=[8,16,24,32]
        seen=set()
        for extra in options:
            coords,cells=allocate.refine(xy,q,extra)
            if len(coords) in seen:continue
            seen.add(len(coords))
            if len(coords)>B and (angles.min()<3.5 or extra):
                coords=allocate.relax(coords,cells,B)
            pts=org+coords@axis.T
            pts[:B]=boundary
            a,r=construct.quality(pts,cells)
            if a.min()<=0 or a.max()>=180:continue
            entry=_entry(g,(i,),len(pts)-B,'plane')
            entry['pattern']=style
            losses=np.maximum(r-19.,0.)
            bad=(a.min(1)<3)|(a.max(1)>177)
            score=4*(r>20).sum()+.006*(losses**2).sum()+15*bad.sum()+.25*losses.max()
            offers.append((entry,float(score),(pts,cells)))
    need(offers,'no admissible plane charts')
    return offers

def _plan(v,t,variant):
    g=regions.Partition(v,t,len(t))
    source=shell(v,t)
    g.limit=min(len(v)*4//5-source['chi'],len(t)*2//5)
    rows=bands.stacks(v,t,features.circles(v,t))
    need(rows,'no supported stepped annuli')
    g.groups=[];g.tangent={}
    posts=dict(_annulus(g,stack,variant=='precision') for stack in rows)
    _curves(g,variant=="precision")
    if variant!='lean':_corridors(g,12.)
    domains.route(g)
    for i in g.aprons:
        g.reserve([i],*domains.plane(g,i),'apron')
    domains.route(g)
    bill=[]
    for key,circuit in posts.items():
        item=_entry(g,key,sum(map(len,circuit[1:-1])),'annular')
        need(item['boundary']==len(circuit[0])+len(circuit[-1]),'annular interface mismatch')
        bill.append(item)
    for key,(x,_) in g.patches.items():
        b=sum(len(g.get(u))-1 for i in key for u in g.edges[i] if g.other(i,u) not in key)
        bill.append(_entry(g,key,len(x)-b,g.labels[key[0]]))
    free=sorted(set(g.faces)-set(g.labels))
    floor=sum(a['Q'] for a in bill)+sum(_entry(g,(i,),0,'plane')['Q'] for i in free)
    # Solve the full chart allocation before emitting any annular connectivity.
    offers=[_plane_offers(g,i,variant!='lean') for i in free]
    base=sum(x['Q'] for x in bill)
    raw=base+sum(min(a['Q'] for a,_,_ in opts) for opts in offers)
    # Over-budget plans remain explicitly diagnostic. Prefer the strict cap
    # whenever reachable, and price protection vs. charge on the frontier.
    # Preserve the previous 68-point diagnostic envelope for comparison.
    # A half allowance gives an intermediate point on the cost/shape curve.
    allowance={'lean':0,'compact':34,'precision':68,'protected':68}[variant]
    capacity=g.limit if raw<=g.limit else raw+allowance
    states={base:(0.,[])}
    for opts in offers:
        nxt={}
        for size,(loss,path) in states.items():
            for j,(row,penalty,_) in enumerate(opts):
                k=size+row['Q']
                if k<=capacity and (k not in nxt or loss+penalty<nxt[k][0]):
                    nxt[k]=loss+penalty,path+[j]
        states=nxt
    need(states,'no consistent plate allocation')
    Q=min(states,key=lambda k:(states[k][0]+.9*(k-raw),k))
    stencils=[]
    for opts,j in zip(offers,states[Q][1]):
        entry,_,chart=opts[j]
        bill.append(entry)
        stencils.append(chart)
    need(sum(item['Q'] for item in bill)==Q,'ledger mismatch')
    shared={}
    for item in bill:
        for u,n in zip(item['arcs'],item['spans']):
            shared.setdefault(tuple(u),[]).append(n)
    need(all(len(s)==2 and s[0]==s[1] for s in shared.values()),'unpaired chart ports')
    V=Q+source['chi']
    record=dict(Q=Q,V=V,capQ=g.limit,T=Q*2,variant=variant,
         floorQ=floor,minimumQ=raw,overQ=max(0,Q-g.limit),domains=bill,
         pockets=g.logs.get('pockets',[]),annuli=g.logs['posts'],rails=g.logs.get('walls',[]),corridors=g.logs.get('corridors',[]),
         reachableQ=[min(states),max(states)],rings=list(map(len,g.groups)))
    record['diagnostic']=Q>g.limit
    return record,(tuple(posts.values()),tuple(g.patches.values()),stencils,g.groups,Q,V)

def _strips(layers):
    faces=[]
    offset=0
    for a,b in zip(layers,layers[1:]):
        m,n=len(a),len(b)
        need(m>=n and (m-n)%2==0 and (m-n)*2<=m,'incompatible land parity')
        keep=np.arange(m)
        if m>n:
            h=(m-n)//2
            cuts=np.floor((np.arange(h)+.5)*m/h).astype(int)-1
            faces.append(offset+cuts[:,None]+np.arange(4))
            keep=np.delete(keep,np.r_[cuts+1,cuts+2])
        bottom=np.arange(n)+m
        faces.append(offset+np.column_stack((keep,np.roll(keep,-1),np.roll(bottom,-1),bottom)))
        offset+=m
    return np.vstack(layers),np.vstack(faces)

def plan(v,t):
    try:
        return _plan(v,t,'protected')
    except (IndexError,KeyError,StopIteration,ZeroDivisionError) as exc:
        raise ValueError('unsupported axial or branched chart') from exc

def emit(state):
    circuits,curves,planes,groups,Q,V=state
    p,q=layout.weld([*(_strips(row) for row in circuits),*curves,*planes])
    need(len(p)==V and len(q)==Q,'preflight count mismatch')
    p=p.astype('f').astype(float)
    q=construct.orient(p,q)
    loops=[[int(regions.dist(p,x).argmin()) for x in row] for row in groups]
    p,q,loops,_=planar.optimize(p,q,loops,rounds=5,shrink=False)
    need(len(p)==V and len(q)==Q,'unplanned change in mesh charge')
    degree=np.bincount(q.ravel())
    edges={tuple(sorted(e)) for f in q.tolist() for e in zip(f,f[1:]+f[:1])}
    for r in loops:
        need(len(set(r))==len(r) and (degree[r]==4).all() and
             all(tuple(sorted(e)) in edges for e in zip(r,r[1:]+r[:1])),'broken structural ring')
    return p,q,loops
