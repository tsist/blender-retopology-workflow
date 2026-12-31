"""Couple changing-radius walls over their overlapping axial extents."""
from ..v5 import reserve as prior
from ..v4 import radial, rad_fit, design
from ..regrid import bands as b
from types import SimpleNamespace
import numpy as np
from . import axial
_bind,_view=prior._bind,prior._view

def _events(g,parts,ctr):
    rows=[]
    for i,group in enumerate(parts):
        for j,(a,c) in enumerate(zip(group,group[1:])):
            s=a['z']; d=c['z']-s
            rows.append((min(s,s+d),max(s,s+d),i,j,s,d,abs(a['radius']-c['radius'])>.00008))
    stops=sorted({x for r in rows for x in r[:2]})
    for low,high in zip(stops,stops[1:]):
        if high-low<.0001:continue
        stack=[r for r in rows if r[0]<(low+high)*.5<r[1]]
        for a,c in zip(stack,stack[1:]):
            if not (a[-1] or c[-1]):continue
            for alpha in (.00025,.25,.5,.75,.99975):
                z=low+(high-low)*alpha
                pair=[]
                for _,_,i,j,s,d,taper in (a,c):
                    t=(z-s)/d
                    src=b.section(g.v,g.f,parts[i],ctr,j,t if taper else 0)
                    pair.append((i,j,t,src))
                yield z,pair

def _cuts(X,runs,info):
    i,j,t,src=info
    low,high=runs[i]['nodes'][j:j+2]
    a,c=X[low],X[high]
    q=(1-t)*a+t*c
    if np.array_equal(low,high):return [b.order(q)]
    return [b.order(np.r_[q,(1-t)*np.roll(a,d,axis=0)+t*c]) for d in (1,-1)]

def _rays(X,runs,ctr,events):
    for z,pair in events:
        outer,inner=[_cuts(X,runs,row) for row in pair]
        a,c=[row[-1] for row in pair]
        angles=np.unique(np.concatenate([b.angle(poly) for poly in [a,c,*outer,*inner]]))
        rays=(angles+1.e-8)%b.TAU
        ref=np.column_stack([b.radius(c,rays),b.radius(a,rays)])
        diff=np.array([b.radius(x,rays) for x in outer])[:,None,:]-np.array([b.radius(x,rays) for x in inner])[None,:,:]
        error=np.abs(diff-(ref[:,1]-ref[:,0])).max(axis=(0,1))
        active=np.flatnonzero(error>.0081)
        if not len(active):continue
        # Suppress redundant near-coincident angular samples while preserving
        # both sides of a violation. The next iteration rebuilds critical rays.
        bins=np.floor(rays[active]*max(len(a),len(c))*3/b.TAU).astype(int)
        chosen=np.argsort(-error[active],kind='stable')
        pick=np.unique(bins[chosen],return_index=True)[1]
        for k in active[chosen[pick]]:
            yield np.r_[ctr,z],np.r_[b.vector(rays[k]),0.],ref[k]

def _fit(g,parts,ctr,counts,pins,probes,cache):
    if len(counts)>=2:counts[-1]=counts[-2]
    if 'events' not in cache:cache['events']=list(_events(g,parts,ctr))
    ledger=dict(parallel_links=0,parallel_active=0,section_pairs=len(cache['events']),taper_active=0,steps=0)
    def matrix(X,runs,ctr,rows,grid):
        ledger['steps']+=1
        M,e,w=axial._matrix(X,runs,ctr,rows,grid,ledger)
        tests=list(_rays(X,runs,ctr,cache['events']))
        if not tests:return M,e,w
        A,z=rad_fit._walls(X,ctr,tests,grid)
        if not A:return M,e,w
        A=np.asarray(A)[2::3].copy()
        z=np.asarray(z)[2::3]
        ledger['taper_active']+=len(z)
        fixed=np.concatenate([r['pins'] for r in runs])
        A[:,np.r_[fixed,fixed+len(X)]]=0.
        return np.vstack((M,A*1.065)),np.r_[e,z*1.065],w
    paths,fit=_bind(rad_fit.fit,_matrix=matrix)(g,parts,ctr,counts,pins,probes,cache)
    fit['coupling']=ledger
    return paths,fit
_column=_bind(radial._column,fit=_view(rad_fit,fit=_fit))
plan=_bind(radial.plan,_column=_column,s=_view(radial.s,_curves=prior._curves))
emit=radial.emit

def _options(v,t):
    yield 'coupled profiles and tapers',SimpleNamespace(plan=plan,emit=emit),{}
    yield from prior._options(v,t)
control=_bind(design.control,_options=_options)
