"""Independent opposite-ray measurements from evaluated triangles."""
import numpy as np
from .features import circles
from .bands import stacks, solve, angle, radius, order, TAU


def _edges(v,f,ctr,reach):
    # Keep entire local triangles, not just the vertices inside the test cylinder.
    p=v[f,:2]-ctr
    f=f[((p.min(axis=1)<reach)&(p.max(axis=1)>-reach)).all(axis=1)]
    all_edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    e=np.unique(np.sort(all_edges,axis=1),axis=0)
    a,b=v[e[:,0]],v[e[:,1]]
    return np.where((a[:,2]<b[:,2])[:,None],a,b),np.where((a[:,2]<b[:,2])[:,None],b,a)


def _cut(edges,z,ctr,R):
    a,b=edges
    mask=(a[:,2]<=z)&(b[:,2]>z)
    p,q=a[mask],b[mask]
    section=p[:,:2]+(q[:,:2]-p[:,:2])*((z-p[:,2])/(q[:,2]-p[:,2]))[:,None]-ctr
    # Filter disjoint layers only. Bounds are never used as reference radii.
    section=section[np.abs(np.linalg.norm(section,axis=1)-R)<.12]
    section=order(section)
    theta=angle(section)
    if not len(theta) or np.max(np.diff(np.r_[theta,theta[0]+TAU]))>.45:
        raise ValueError(f'missing or discontinuous section z={z:.8f} radius={R:.5f}')
    return section[np.diff(np.r_[theta,theta[0]+TAU])>1e-11]


def measure(v,f,w,t,steps=48,directions=8192):
    """Measure actual triangulations in mm, including near-end sections and all angular knots."""
    v,w=np.asarray(v,float),np.asarray(w,float)
    f,t=np.asarray(f,int),np.asarray(t,int)
    if f.shape[1]!=3 or t.shape[1]!=3 or steps<2 or directions<8:
        raise ValueError('expected triangle arrays and positive sample counts')
    base=np.arange(directions//2)*TAU/directions
    loops=circles(v,f)
    cases=stacks(v,f,loops)
    if not cases:
        raise ValueError('no axial stacks measured')
    report=[]
    for rows in cases:
        ctr=np.mean([r['center'] for r in rows],axis=0)
        reach=max(r['radius'] for r in rows)+.25
        ref=_edges(v,f,ctr,reach)
        cand=_edges(w,t,ctr,reach)
        bands=[]
        spans=list(enumerate(zip(rows,rows[1:])))
        # Additional full circular rear pocket until its first step.
        for low in loops:
            if any(low in c for c in cases) or np.linalg.norm(ctr-low['center'])>.00025:
                continue
            r=np.linalg.norm(v[:,:2]-ctr,axis=1)
            z=v[(np.abs(r-low['radius'])<.0002)&(v[:,2]>low['z']+.0002),2]
            if not len(z):raise ValueError('no matching rear shoulder')
            spans.append((-1,(low,dict(low,z=float(z.min())))))
        for i,(a,b) in spans:
            dz=b['z']-a['z']
            if dz==0:continue
            zmin,zmax=sorted((a['z'],b['z']))
            heights=np.linspace(zmin,zmax,steps+1)
            heights[0]+=2e-5
            heights[-1]-=2e-5
            radial=(0.,None,None)
            diameter=(0.,None,None)
            count=0
            for z in heights:
                frac=(z-a['z'])/dz
                R=a['radius']+(b['radius']-a['radius'])*frac
                src=_cut(ref,z,ctr,R)
                dst=_cut(cand,z,ctr,R)
                half=np.r_[base,(base+.41421356*TAU/directions),angle(src)%np.pi,angle(dst)%np.pi]
                rays=np.r_[half,half+np.pi]
                err=radius(dst,rays)-radius(src,rays)
                total=err.reshape(2,-1).sum(axis=0)
                if not np.isfinite(err).all():raise ValueError('invalid radial intersection')
                k=int(np.argmax(np.abs(err)))
                j=int(np.argmax(np.abs(total)))
                if abs(err[k])>radial[0]:radial=(float(abs(err[k])),float(z),float(np.degrees(rays[k])))
                if abs(total[j])>diameter[0]:diameter=(float(abs(total[j])),float(z),float(np.degrees(half[j])))
                count+=len(rays)
            bands.append(dict(index=i,z=[a['z'],b['z']],contours=[a['loop'][0],b['loop'][0]],sections=len(heights),rays=count,
                              radius=radial[0],diameter=diameter[0],
                              radius_z_deg=radial[1:],diameter_z_deg=diameter[1:]))
        if len(bands)!=len(spans)-2:raise ValueError('missing level')
        report.append(dict(center=ctr.tolist(),bands=bands))
    expected={r['loop'][0] for r in loops}
    measured={v for c in report for b in c['bands'] for v in b['contours']}
    if expected!=measured:raise ValueError('unmeasured source contour')
    return dict(radius=max(b['radius'] for c in report for b in c['bands']),
                diameter=max(b['diameter'] for c in report for b in c['bands']),
                columns=report)
