"""Shared-phase, rail-constrained triangulation (all coordinates are mm).
The caller supplies previous=(points, faces) from the last actual runtime tier.
No part identity, camera, fitting gauge or target location is required.
"""
from heapq import heappush, heappop
import numpy as np
from ..v5 import arc5 as a
from ..regrid.source import need

_LIMITS=(.03,.09,.24)
_WIDTHS=(1200,400,150)


def _match(v,previous):
    kept=np.zeros(len(v),bool)
    if previous is None:
        return kept
    p,f=previous
    # Vectors are preserved bit-for-bit in the position buffer before metre
    # conversion. Compare in the same float32 domain, also after GLB roundtrip.
    key=lambda x:np.ascontiguousarray(np.asarray(x,dtype='f')*.001).view('V12').ravel()
    kept[:]=np.isin(key(v),key(p[np.unique(f)]))
    return kept


def _shoulders(g):
    """Open ruled walls swept through a half turn; exclude long free perimeter
    rounds. A one-dimensional nullspace in the normals determines the axis.
    """
    group=set()
    for i,ids in g.faces.items():
        if i in g.normal or len(g.paths[i])!=1 or len(ids)<5:
            continue
        n=a.face_normal(g.v[g.f[ids]])
        _,s,axes=np.linalg.svd(n,full_matrices=False)
        if s[-1]>.015*s[0] or s[1]<.38*s[0]:
            continue
        x=g.v[np.unique(g.f[ids])]@axes.T
        h=np.ptp(x,axis=0)
        if h[-1]<.25*max(h[:2]):
            continue
        if (n@n[0]).min() < -.78 or (n@n[np.argmin(n@n[0])]).min() < -.78:
            group.update(g.edges[i])
    return group


def _layout(g,pins,level):
    tol=_LIMITS[level]*.993
    fixed=a.contacts(g,pins)
    shoulders=_shoulders(g)
    cone=pins.copy()
    a._silhouette(g,cone,tol,_WIDTHS[level])
    frame=a.basis(g.v,g.f)
    paths=[]
    count=0
    for u,seq in g.arcs.items():
        if len(seq)<3 or u in fixed:continue
        if seq[0]>seq[-1]:seq=seq[::-1]
        row=np.asarray(seq,int)
        closed=row[0]==row[-1]
        circle=a.circle(g.v[row[:-1]]) if closed and len(row)>4 else None
        lock=cone
        # Internal webs inside concave bores have no free outer silhouette.
        # Keep their feature pins; the circular opening itself still has
        # its support limits and the opposing banks share the same clamps.
        if not closed and any(len(g.paths[i])>1 and i not in g.normal for i in u[:2]):
            lock=pins
        if not closed and level==2 and len(row)>3:
            x=g.v[row]@frame
            # Preserve support on the narrow projection only when a boundary
            # runs almost the entire length of a large object.
            if np.ptp(x[:,0])>.8*np.ptp(g.v@frame[:,0]):
                lock=pins.copy()
                lock[row[[np.argmin(x[:,1]),np.argmax(x[:,1])]]]=True
        if circle:
            # Use a shared angular origin on coaxial ring pairs even if their
            # input seams or traversal directions disagree. Keep both extrema
            # in each sensitive direction, not a fixed fan of neighbours.
            local=g.v[row[:-1]]@frame
            lock=pins.copy()
            axes=np.flatnonzero(np.ptp(local,axis=0)>.2*circle[1])
            # The shortest projected span has the strictest support tolerance.
            # Other axes whose total screen error is bounded by the chord
            # tolerance do not need their own fixed sweep stations.
            dims=np.ptp(g.v@frame,axis=0)
            sensitive=axes[dims[axes]*.48<tol*_WIDTHS[level]]
            if len(sensitive):axes=sensitive
            j=axes[np.argmin(dims[axes])]
            lock[row[np.argmax(local[:,axes],axis=0)]]=True
            lock[row[np.argmin(local[:,axes],axis=0)]]=True
            start=int(np.argmax(local[:,j]))
            row=np.r_[row[start:-1],row[:start+1]]
            second=next(k for k in np.argsort(-np.ptp(local,axis=0)) if k!=j)
            if (g.v[row[1]]-g.v[row[-2]])@frame[:,second]<0:
                row=row[::-1]
            # Tall outward cylinders can separate two occluders on grazing
            # rays. Use cone extrema at both ends of such a riser.
            center,radius,axis=circle
            for i in u[:2]:
                if i in g.normal:continue
                tri=g.v[g.f[g.faces[i]]]
                axial=np.ptp(tri@axis)
                radial=a.dot(tri.mean(1)-center,a.face_normal(tri))
                if axial>.25*radius and radial.mean()>0:
                    # A narrow overlap magnifies support error in every axis.
                    lock |= cone
            count+=1
        elif closed and lock[row].any():
            start=int(np.argmax(lock[row[:-1]]))
            row=np.r_[row[start:-1],row[:start+1]]
        if u in shoulders:
            # Keep both banks within the same near tolerance in every tier.
            limit=_LIMITS[0]*.993
        else:
            limit=tol
        ids=a._schedule(g.v,row,lock,limit)
        if len(ids)==len(row) or len(ids)<(4 if closed else 2):continue
        paths.append((u,row,ids))
    return paths,shoulders,count,bool(fixed and shoulders)


def _allocate(g,paths,shoulders,kept,limit):
    """Rank by loss of tangent coherence rather than distance to chord.
    Split a coarse chord at the previous tier's actual break where possible.
    Never add stations to a straight interval or a level-locked shoulder.
    """
    before=len(g.f)-2*sum(len(r)-len(ids) for _,r,ids in paths)
    budget=max(0,(limit-before)//2)
    queue=[]
    chosen=[set(ids) for _,_,ids in paths]
    def bid(k,i,j):
        if j-i<2:return
        u,r,_=paths[k]
        if u in shoulders:return
        x=g.v[r[i:j+1]]
        line=x[-1]-x[0]
        if a.length(line)<1e-8:return
        d=a.norm(np.diff(x,axis=0))
        score=1-float(np.min(d@a.norm(line)))
        if score<1.e-5:return
        # Prefer the same transition at both ends of a ruling.
        m=np.arange(i+1,j)
        has=kept[r[m]]
        same=(has.any() and kept[r[i]] and kept[r[j]])
        if has.any():m=m[has]
        mid=int(m[np.argmin(abs(2*m-i-j))])
        heappush(queue,(-score*a.length(line)**.5*(1.8 if same else 1),k,i,j,mid))
    for k,(_,row,ids) in enumerate(paths):
        for i,j in zip(ids,ids[1:]):bid(k,i,j)
    while budget>0 and queue:
        _,k,i,j,mid=heappop(queue)
        chosen[k].add(mid)
        budget-=1
        bid(k,i,mid);bid(k,mid,j)
    return [(u,r,sorted(z)) for (u,r,_),z in zip(paths,chosen)],before


def solve(v,t,level,opts,previous=None):
    need(level in (0,1,2),'invalid tier')
    g,pins=a._plan_inputs(v,t,opts)
    kept=_match(v,previous)
    paths,shoulders,rings,has_contacts=_layout(g,pins,level)
    need(bool(paths),'no reducible shared rails')
    cap=int(opts['capT'])
    # Solve at the simultaneous upper envelope of 1:3:6 mixed reduction
    # and the three actual 25% steps. Reserve a small repair margin.
    mixed=.5/(.1+.3*.75+.6*.75**2)
    target=min(cap-max(12,cap//55),int(len(t)*mixed*.75**level*(1.012 if level==0 else 1.0)))
    paths,minimum=_allocate(g,paths,shoulders,kept,target if level<2 else 0)
    # Zero disables all legacy residual fill. Only unsafe intervals are repaired.
    p,f,hist,used=a._repair(g,paths,_LIMITS[level]*.998,0)
    if level==2 or len(f)>cap:
        p,f,n=a._wall(p,f,used,g,pins,_LIMITS[level]*.56)
        hist.append(('ruled_disks',n))
    need(a.source.shell(p,f)['chi']==len(v)-len(t)//2,'changed topology')
    need(not a.intersect.audit(p,f)['hits'],'surface contact after phase reduction')
    return p,f,dict(T=len(f),V=len(p),capT=cap,history=hist,arcs=len(paths),
        method='shared shoulder phase',minimumT=minimum,designT=target,
        rings=rings,shoulder_edges=len(shoulders),has_contacts=has_contacts)
