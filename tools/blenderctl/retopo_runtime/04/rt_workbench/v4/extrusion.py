"""Shared-station extrusions with intersecting transverse drills.

An annulus whose meridian changes radius need not be an extrusion. Use its
original sections as constraints and assign the same knots to its end faces.
Openings in lateral walls are priced *with* those walls. All units are mm.
"""
from collections import defaultdict
import numpy as np
from ..regrid import construct, regions, layout, paving
from ..regrid.source import need, shell
from ..v3 import caps

def _len(x):return np.linalg.norm(x,axis=-1)

def _basis(n):
    x=np.cross(np.eye(3)[np.argmin(abs(n))],n)
    x/=_len(x)
    return np.stack((x,np.cross(n,x)))

def _slab(v,t):
    # Derive a local frame from planar extrema. No world-axis assumption.
    g=regions.Partition(v,t,0,18)
    sel=[]
    for i,n in g.normal.items():
        if len(g.faces[i])<4:continue
        h=v@n
        if np.min(h[t[g.faces[i]]])<h.max()-.00008:continue
        for j,b in g.normal.items():
            if j<=i or n@b>-.9999999:continue
            if np.max(h[t[g.faces[j]]])>h.min()+.00008:continue
            if len(g.paths[i])!=len(g.paths[j]):continue
            sel.append((len(g.faces[i])+len(g.faces[j]),i,j))
    need(sel,'no planar terminal pair')
    _,a,b=max(sel)
    n=g.normal[a]
    return g,a,b,n,np.ptp(v@n)

def _rim(g,face):
    return regions.perimeter(g.f[g.faces[face]].tolist())

def _mate(a,b):
    b=b[::-1]
    need(len(a)==len(b),'mismatched extrusion boundaries')
    d=b.mean(0)-a.mean(0)
    k=int(np.argmin(_len(b-d-a[0])))
    r=np.roll(b,-k,axis=0)
    return r,d/_len(d)

def _strip(layers):
    h,n=layers.shape[:2]
    a=np.arange(n*(h-1))
    b=(a//n)*n+(a+1)%n
    return layers.reshape(-1,3),np.column_stack((a,b,b+n,a+n))

def _circular(x,axis,rows,precision):
    E=_basis(axis)
    o=x.mean(0)
    z=(x-o)@axis
    groups=np.split(np.argsort(z),1+np.flatnonzero(np.diff(np.sort(z))>.0002))
    need(2<=len(groups)<=32 and min(map(len,groups))>=8,'non-sectional axial cavity')
    sections=[]; c=[]; rad=[]
    for g in groups:
        pts=(x[g]-o)@E.T
        a=np.column_stack([pts*2,np.ones(len(pts))])
        center=np.linalg.lstsq(a,np.sum(pts**2,axis=1),rcond=None)[0][:2]
        radius=_len(pts-center)
        need(np.ptp(radius)<.00025,'noncircular axial station')
        c.append(center)
        angle=np.sort(np.arctan2(*(pts-center).T[::-1]))
        steps=np.diff(np.r_[angle,angle[0]+2*np.pi])
        need(np.ptp(steps)<.0003,'unequal angular support')
        rad.append(radius.mean())
        sections.append(z[g].mean())
    need(np.ptp(c,axis=0).max()<.0001,'non-coaxial cavity')
    # Remove a section only if its full meridional span is linear.
    idx=[0]
    for i in range(1,len(rad)-1):
        j=idx[-1]
        f=(sections[i]-sections[j])/(sections[i+1]-sections[j])
        if abs((1-f)*rad[j]+f*rad[i+1]-rad[i])>.00012:idx.append(i)
    idx.append(len(rad)-1)
    r=np.array(rad)[idx]; h=np.array(sections)[idx]
    # Chebyshev correction comparing the full radial intervals of both
    # regular polygons. Both source and target facets count.
    original=np.array([len(groups[j]) for j in idx])
    s=r*(1.-np.cos(np.pi/original))
    need(max(s)<precision*1.85,'radial support too coarse')
    count=max(6,int(np.ceil(np.max(np.pi/np.arccos(1-(2*precision-s)/r)))))
    # Align a shallow taper with its finest necessary through-land pitch.
    gradients=abs(np.diff(r)/np.diff(h))
    if np.any((gradients>1.e-5)&(gradients<.45)):
        count=max(count,int(original[r.argmin()]))
    else:count+=(len(rows[0])-count)%2
    da=np.pi/count
    shift=(r*(1-np.cos(da))-s)/(1+np.cos(da))
    theta=2*da*np.arange(count)
    unit=np.column_stack([np.cos(theta),np.sin(theta)])@E
    centers=o+np.mean(c,axis=0)@E+h[:,None]*axis
    pts=centers[:,None,:]+(r+shift)[:,None,None]*unit
    if _len(pts[0].mean(0)-rows[0].mean(0))>_len(pts[-1].mean(0)-rows[0].mean(0)):pts=pts[::-1]
    return pts,float(max(abs(shift)))

def _cap(contours,axis):
    o=contours[0][0]
    basis=_basis(axis)
    xy=[(p-o)@basis.T for p in contours]
    area=[paving._cross(a,np.roll(a,-1,axis=0)).sum() for a in xy]
    order=np.argsort(-np.abs(area))
    bounds=[contours[i] if (area[i]>0)==(k==0) else contours[i][::-1] for k,i in enumerate(order)]
    loops=[(a-o)@basis.T for a in bounds]
    Y,q=caps.plan(loops)
    pts=o+Y@basis
    boundary=np.vstack(bounds)
    pts[:len(boundary)]=boundary
    return pts,q

def _wall(a,b,u,w,holes):
    # a,b run in the transverse direction. u,w are the complete vertical
    # interfaces shared with the previous and next station.
    if len(u)==len(w) and not holes:
        n=len(u);i=np.arange(n-1)
        return np.vstack((u,w)),np.column_stack((i,i+n,i+n+1,i+1))
    d=np.cross(b-a,u[-1]-u[0]);d/=_len(d)
    return _cap([np.vstack((u,w[::-1])),*holes],d)

def _mouth(u,w,inside,pitch):
    # Bridge the annular wall with as many outer knots as the drill.
    # The remaining arity after the two vertical chains is shared with
    # the two terminal planes. The cyclic phase is an unknown.
    n=len(inside)
    k=n-len(u)-len(w)+2
    if k%2 or k<2 or n>200:return
    a=np.linspace(u[0],w[0],k//2+1)
    b=np.linspace(u[-1],w[-1],k//2+1)
    boundary=np.vstack([a[:-1],w[:-1],b[:0:-1],u[:0:-1]])
    idx=np.arange(n)
    ranked=[]
    for sign in (-1,1):
        ids=(idx[None,:]*sign+idx[:,None])%n
        rings=inside[ids]
        y=np.stack([np.broadcast_to(boundary,rings.shape),np.broadcast_to(np.roll(boundary,-1,axis=0),rings.shape),np.roll(rings,-1,axis=1),rings],2)
        axis=np.cross(w[0]-u[0],u[-1]-u[0]);axis/=_len(axis)
        e=np.roll(y,-1,axis=2)-y
        angle=(np.cross(e,np.roll(e,-1,axis=2))@axis)/np.maximum(_len(e)*_len(np.roll(e,-1,axis=2)),1.e-14)
        score=angle.min((1,2))
        valid=np.flatnonzero(score>.06)
        if not len(valid):continue
        for i in valid[np.argsort(-score[valid])[:4]]:
            r=rings[i]
            cell=_strip(np.array([boundary,r]))
            ang,rho=construct.quality(*cell)
            if rho.max()>pitch:
                cell=_strip(np.array([boundary,.35*boundary+.65*r,r]))
                ang,rho=construct.quality(*cell)
            quality=min(ang.min(),180-ang.max())
            if quality>0:ranked.append((quality-.5*rho.max()-200*sum(rho>20),cell))
    if ranked:return max(ranked,key=lambda item:item[0])[1],a[:-1],b[:-1]

def _panel(path,other,mouths,height,parity_target,pitch):
    n=len(path)
    lengths=_len(np.roll(path,-1,axis=0)-path)
    density=np.maximum(np.ceil(height/(pitch*lengths)),1.).astype(int)
    need(density.max()<=24,'too many cross rails')
    # A path of one edge on each terminal requires vertical counts to
    # have equal parity on either end. Propagate on the complete cycle.
    options=[]
    for parity in (0,1):
        wanted=density+(parity-density)%2
        heights=np.maximum(wanted,np.roll(wanted,1))
        # Increase isolated lows if their cost is smaller than two transitions.
        for j in range(n):
            if heights[j-1]==heights[(j+1)%n] and heights[j]<heights[j-1]:
                heights[j]=heights[j-1]
        options.append((int(heights.sum()+2*(heights!=np.roll(heights,1)).sum()),heights))
    heights=min(options,key=lambda x:x[0])[1]
    v=[np.linspace(a,b,int(k)+1)for a,b,k in zip(path,other,heights)]
    cells=[];ends=[]
    for i in range(n):
        j=(i+1)%n
        inner=mouths.get(i,[])
        result=_mouth(v[i],v[j],inner[0],pitch) if len(inner)==1 else None
        if result:
            item,a,b=result
        else:
            item=_wall(path[i],path[j],v[i],v[j],inner)
            a,b=path[i:i+1],other[i:i+1]
        cells.append(item)
        ends.append((a,b))
    if (sum(len(a) for a,b in ends)-parity_target)%2:
        valid=[i for i in range(n) if i not in mouths and heights[i]==heights[(i+1)%n]]
        need(valid,'no shared parity correction')
        j=max(valid,key=lambda i:lengths[i])
        mid=(v[j]+v[(j+1)%n])*.5
        cells[j]=_wall(None,None,v[j],mid,[])
        cells.append(_wall(None,None,mid,v[(j+1)%n],[]))
        ends[j]=(np.vstack((path[j],mid[0])),np.vstack((other[j],mid[-1])))
    return cells,heights,np.vstack([a for a,b in ends]),np.vstack([b for a,b in ends])

def _profile(u,w,height,mouths,precision,transverse=False):
    """Optimize a closed pair of rails in one directed acyclic graph.

    The bending vector supplies a feasible witness at each movable knot.
    A skip is allowed only when all skipped corners project monotonically
    to the new edge within tolerance on *both* rails. The first node and
    its phase are chosen at a large turn. Its location is shared on close.
    """
    n=len(u)
    if n<6:return u,w,mouths,0.
    rails=np.stack([u,w],axis=1)
    L=_len(np.roll(rails,-1,axis=0)-rails)
    off=rails-.5*(np.roll(rails,-1,axis=0)+np.roll(rails,1,axis=0))
    usable=(_len(off).max(1)<2.15*precision)&(L[:,0]>.0001)
    for j in mouths:usable[[j,(j+1)%n]]=False
    center=np.argmax(_len(off).max(1))
    if np.all(usable):center=0
    # For a circular chain the least maximum solution displaces a retained
    # endpoint by half the local second difference, countering chord sag.
    witness=off*np.minimum(.51,precision/np.maximum(_len(off),1.e-10))[:,:,None]
    # Intersecting bores are sensitive to the chord at its middle, while
    # exterior rails also have a measured deviation between terminals.
    if transverse:
        witness=off*np.minimum(.64,.004985/np.maximum(_len(off),1.e-10))[:,:,None]
    else:witness*=.75
    witness[~usable]=0.
    order=(np.arange(n+1)+center)%n
    offers=[]
    for j in range(n+1):
        a=order[j]
        cor=[rails[a]]
        if usable[a]:cor.append(rails[a]+witness[a])
        offers.append(cor)
    best=None
    for opening in range(len(offers[0])):
        paths=[{}for _ in order]
        paths[0][opening,0]=(0.,[])
        for i in range(n):
            for (head,odd),(score,seq) in list(paths[i].items()):
                start=offers[i][head]
                for j in range(i+1,min(n,i+12)+1):
                    if j>i+1 and not usable[order[j-1]]:break
                    source=rails[order[i:j+1]]
                    for k,end in enumerate(offers[j]):
                        if j==n and k!=opening:continue
                        edge=end-start
                        lengths=_len(edge)
                        if lengths.min()<1.e-6:continue
                        z=source-start
                        t=np.clip((z*edge).sum(-1)/(lengths*lengths),0,1)
                        if np.any(np.diff(t,axis=0)<=0.):continue
                        dev=float(_len(z-t[:,:,None]*edge).max())
                        if dev>precision*1.35:continue
                        density=max(1,np.ceil(height/(19.95*lengths.min())))
                        price=score+density+1.+.18*(dev/precision)**2+.01*(head+k)
                        key=k,1-odd
                        if key not in paths[j] or price<paths[j][key][0]:
                            paths[j][key]=(price,seq+[(i,head)])
        option=paths[n].get((opening,n%2))
        if option and (best is None or option[0]<best[0]):best=option
    need(best,'no consistent extrusion pitch')
    selected=best[1]
    need(len(selected)>=3,'degenerate boundary schedule')
    pts=np.array([offers[i][k]for i,k in selected])
    rows=order[[i for i,k in selected]]
    reach=float(_len(pts-rails[rows]).max())
    mouths={k:mouths[a] for k,a in enumerate(rows)if a in mouths}
    # For regular paired circles, center the surviving sample on the
    # bisector of consecutive *source* angles. This also preserves the
    # axial displacement of oblique mouths. Second differences recover
    # the chord sag (1/4) and half the new support spread (1/2).
    if transverse and np.all(usable) and n==2*len(pts) and np.all((np.roll(rows,-1)-rows)%n==2):
        nbr=(rows+1)%n
        if np.max(np.ptp(L,axis=0)/np.mean(L,axis=0))<.02:
            pts=.5*(rails[rows]+rails[nbr])+.375*(off[rows]+off[nbr])
    return pts[:,0],pts[:,1],mouths,reach

def _sections(v,t,precision,pitch):
    g,a,b,axis,h=_slab(v,t)
    left,right=_rim(g,a),_rim(g,b)
    need(max(map(len,left))<660,'contour limit')
    pieces=[];A=[];B=[];holes=[];seen=set()
    stats=dict(bore=[],lateral=[],profiles=[],pitch=pitch)
    for i in g.faces:
        if i in (a,b) or len(g.paths[i])!=2 or not all(len(r)==1 for r in g.paths[i]):continue
        paths=[r[0][1][:-1] for r in g.paths[i]]
        top={g.other(i,r[0][0]) for r in g.paths[i]}
        if top=={a,b}:continue
        if top.intersection({a,b}):raise ValueError('blind pocket')
        u,w=v[paths[0]],v[paths[1]]
        w,d=_mate(u,w)
        need(_len(np.cross(w-u,d)).max()<.0001,'skewed bore')
        need(len(g.faces[i])==2*len(u),'internal bore profile')
        u,w,_,_=_profile(u,w,float(_len(w-u).mean()),{},precision,True)
        pieces.append(_strip(np.array([u,w])))
        holes.extend([u,w])
        seen.add(i)
        stats['lateral'].append(len(u))
    unmatched=list(right)
    surfaces=[]
    for row in left:
        ref=v[row]
        j=min(range(len(unmatched)),key=lambda j:_len(v[unmatched[j]].mean(0)-ref.mean(0)+h*axis))
        dest=unmatched.pop(j)
        u=ref
        w,d=_mate(u,v[dest])
        need(_len(w-u+h*axis).max()<.00015,'not an extrusion')
        patch=next((i for i in g.links[a]&g.links[b] if len(g.paths[i])==2 and any(set(r)==set(row) for r in _rim(g,i))),None)
        if patch is not None:
            layers,shift=_circular(v[np.unique(t[g.faces[patch]])],axis,[u,w],precision)
            pieces.append(_strip(layers)); A.append(layers[0]);B.append(layers[-1])
            stats['bore'].append(dict(support_aspect=float(construct.quality(*pieces[-1])[1].max()),original=len(row),count=len(layers[0]),rows=len(layers),radial_shift=shift))
            seen.add(patch)
        else:
            surfaces.append((u,w))
    need(surfaces,'no open profile')
    # Entire source boundary must be accounted for; the terminal contours
    # alone cannot distinguish a plain extrusion from a barrel profile.
    ids=[j for i in g.faces if i not in seen and i not in (a,b) for j in g.faces[i]]
    pts=v[np.unique(t[ids])]
    first=np.vstack([p for p,q in surfaces])
    span=np.vstack([np.roll(p,-1,axis=0)-p for p,q in surfaces])
    E=_basis(axis);s=span@E.T
    need(len(pts)*len(s)<3500000,'wall test size')
    diff=(pts@E.T)[:,None]-(first@E.T)[None]
    frac=np.clip((diff*s).sum(2)/(s*s).sum(1),0,1)
    err=_len(diff-frac[:,:,None]*s)
    stats['support_mm']=float(err.min(1).max())
    need(stats['support_mm']<.0029,'nonruled wall')
    ports=defaultdict(list)
    for loop in holes:
        # A drill need not be perpendicular to the wall.
        normals=np.cross(span,axis);normals/=_len(normals)[:,None]
        e=np.max(abs(((loop-first[:,None])*normals[:,None]).sum(2)),1)
        w=((loop-first[:,None])*span[:,None]).sum(2)/(span*span).sum(1)[:,None]
        good=(w.min(1)>0)&(w.max(1)<1)
        j=int(np.argmin(np.where(good,e,np.inf)))
        need(good[j] and e[j]<.0001,'mouth crosses an extruded corner')
        ports[j].append(loop)
    offset=0
    for u,w in surfaces:
        openings={j-offset:v for j,v in ports.items() if offset<=j<offset+len(u)}
        before=len(u)
        u,w,openings,motion=_profile(u,w,h,openings,precision)
        parity=(sum(map(len,A))+sum(len(a)for a,b in surfaces[1:]))%2 if offset==0 else before%2
        choices,heights,u,w=_panel(u,w,openings,h,parity,pitch)
        pieces.extend(choices);A.append(u);B.append(w)
        stats['profiles'].append(dict(before=before,after=len(u),motion=motion,vertical=int(heights.sum()),transitions=int((np.roll(heights,1)!=heights).sum())))
        offset+=before
    pieces.extend([_cap(A,axis),_cap(B,-axis)])
    return pieces,stats

def plan(v,t):
    chi=len(v)-len(t)//2
    cap=min(4*len(v)//5-chi,2*len(t)//5)
    pieces,info=_sections(v,t,.0041,19.95)
    Q=sum(len(q)for p,q in pieces)
    # If the whole shell is over the strict cap, charge additional rails
    # relative to the unavoidable aspect of the chosen bore schedule. The
    # measured long-face threshold stays at 20 for all proposals.
    pitch=min(32.,max([19.95]+[a['support_aspect'] for a in info['bore']]))
    if Q>cap and pitch>19.95:
        try:
            second,trial=_sections(v,t,.0041,pitch)
            amount=sum(len(q)for p,q in second)
            if amount<Q:
                trial['first_Q']=int(Q)
                pieces,info,Q=second,trial,amount
        except ValueError:pass
    V=Q+chi
    need(len(pieces)>0,'no patches')
    return dict(method='extrusion',V=V,Q=Q,capQ=cap,extra=Q-cap,trace=info),(pieces,V,Q)

def emit(state):
    pieces,V,Q=state
    p,q=layout.weld(pieces)
    need(len(p)==V and len(q)==Q,'extrusion cost mismatch')
    p=p.astype('f').astype(float)
    q=construct.orient(p,q)
    shell(p,q)
    from ..game import planar
    p,q,_,_=planar.optimize(p,q,rounds=3,shrink=False)
    need(len(p)==V and len(q)==Q,'support relaxation changed price')
    return p,q,[]
