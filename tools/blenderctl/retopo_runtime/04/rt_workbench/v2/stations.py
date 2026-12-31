"""Independent azimuth lattices at a stepped bore.

The extra ring on the land takes all changes in valence. Neither adjacent
working contour has a split, or a singular vertex. This is not a generic
detector: use for recognized coaxial two-ended stacks with an editable lip.
"""
import numpy as np
from ..game import layers
from ..regrid import bands,construct,features,regions
from ..regrid.source import need


def _fit(g,rows,center,count):
    # Pin the true ports of the terminal opening. The rows share polygon
    # degree but their angles need not agree on a tapered surface.
    sections=rows[-4:]
    split=[(count+i)//4 for i in (3,2,1,0)]
    fixed=np.cumsum([0]+split[:-1])
    cell=bands.initial(sections,count,split=split)
    phase=bands.TAU*np.mean(np.arange(4)/4-fixed/count)
    reg=bands.initial(sections,count,phase=phase)
    pts=np.linalg.norm(cell,axis=-1,keepdims=True)*bands.vector(bands.angle(cell*.38+reg*.62))
    end=g.v[sections[-1]['loop'],:2]-center
    pin=end[np.argmax(bands.vector(np.arange(4)*bands.TAU/4)@end.T,axis=1)]
    pts[-1,fixed]=pin
    samples=bands.source_sections(g.v,g.f,sections,center,range(3),4)
    dense=bands.source_sections(g.v,g.f,sections,center,range(3),48)
    stride=4*count
    best=(np.inf,None)
    for it in range(20):
        mat,err=bands.constraints(samples,pts,1.5)
        mat[:,np.r_[fixed+stride-count,fixed+stride*2-count]]=0.
        shift=bands.feasibility(mat,err,.00965,100)
        radius=np.linalg.norm(pts,axis=2)+shift[:stride].reshape(pts.shape[:2])
        theta=bands.angle(pts)+np.clip(1.5*shift[stride:],-.012,.012).reshape(pts.shape[:2])
        pts=radius[:,:,None]*bands.vector(theta)
        pts[-1,fixed]=pin
        if (it+1)%4==0:
            measured=bands.evaluate(dense,pts)
            error=max(measured[0][:2])
            if error<best[0]:best=(error,pts.copy())
            if error<.00983:break
    error,pts=best
    xyz=[np.column_stack((p+center,np.full(len(p),r['z']))) for p,r in zip(pts,sections)]
    return xyz,float(error)


def _bridge(outer,inner,center):
    m,n=len(outer),len(inner)
    need(m>n and (m-n)%2==0 and (m-n)*2<=m,'unsupported lip count')
    need(abs(outer[0,2]-inner[0,2])<1e-6,'lip is not planar')
    # Each boundary valence is fixed. Every pair of adjacent spoke anchors
    # must differ, absorbing the surplus with disjoint three-edge ears.
    h=(m-n)//2
    cuts=np.floor((np.arange(h)+.5)*m/h).astype(int)-1
    keep=np.delete(np.arange(m),np.r_[cuts+1,cuts+2])
    # Locate a phase of the coarser ring minimizing maximum spoke offset.
    old=outer[:,:2]-center
    new=inner[:,:2]-center
    u=bands.vector(bands.angle(old[keep]))
    w=bands.vector(bands.angle(new))
    scores=np.array([np.linalg.norm(u-np.roll(w,j,0),axis=1).max() for j in range(n)])
    rot=int(scores.argmin())
    weight=.5
    middle=outer.copy()
    rad=np.mean(np.linalg.norm(new,axis=1))*weight+np.mean(np.linalg.norm(old,axis=1))*(1-weight)
    middle[:,:2]=center+rad*bands.vector(bands.angle(old))
    # Shift interior points of each ear away from the closing chord.
    ids=np.r_[cuts+1,cuts+2]
    middle[ids,:2]+=min(.1,(np.linalg.norm(old,axis=1).min()-rad)*.3)*bands.vector(bands.angle(old[ids]))
    return middle,rot


def _lower(g,key,rows,inner):
    # Publish new subdivisions once on each shared aperture edge.
    last=key[-1]
    end=inner[-1]
    for path in g.paths[last]:
        if path[0][1][0] not in rows[-1]['loop']:continue
        for edge,r in path:
            u,w=(int(regions.dist(end,g.v[k]).argmin()) for k in (r[0],r[-1]))
            need(max(regions.dist(end[u],g.v[r[0]]),regions.dist(end[w],g.v[r[-1]]))<.00003,
                 'unmatched tangency')
            n=len(end)
            step=1 if (w-u)%n<=n//2 else -1
            seq=(u+step*np.arange(((w-u)*step)%n+1))%n
            g.target.pop(edge,None)
            g.share(edge,end[seq])


def reissue(g,inner_count=None):
    lookup={frozenset(np.r_[a['loop'],b['loop']]):rows for rows in
           bands.stacks(g.v,g.f,features.circles(g.v,g.f)) for a,b in [rows[:2]]}
    g.groups=[]
    cost=[]
    for key,(old,quads) in list(g.patches.items()):
        if g.labels[key[0]]!='annular':continue
        source=frozenset(np.unique(g.f[g.faces[key[0]]]))
        need(source in lookup,'unknown local stack')
        rows=lookup[source]
        center=np.mean([r['center'] for r in rows],axis=0)
        foot=int(np.sum(abs(old[:,2]-rows[0]['z'])<1e-5))
        outer=(len(old)-2*foot)//9
        need(len(old)==2*foot+9*outer,'unexpected prior ring layout')
        rings=list(np.split(old[:2*foot],2))+list(np.split(old[2*foot:2*foot+4*outer],4))
        need(np.max(abs(rings[-1][:,2]-rows[-4]['z']))<1.e-6,'no compatible horizontal lip')
        # A separate grid only saves points when five reduced inner sections
        # pay for the mandatory full-width buffer on the land.
        count=(outer*4-1)//5
        count-=int((count-outer)%2)
        if inner_count is not None:count=inner_count
        need(count>=12 and 5*count+outer<5*outer,'no net reduction at this degree')
        inner,error=_fit(g,rows,center,count)
        need(error<.00994,'inner bore fit %.7f at %d'%(error,count))
        _lower(g,key,rows,inner)
        middle,rot=_bridge(rings[-1],inner[0],center)
        low=[np.roll(p,rot,axis=0) for p in inner]
        # Preserve both intermediate editable loops at their original heights.
        # For a tapered pair with drift, split at z midpoint on longitudinal
        # lines. Both diagonal fans are subsequently measured on actual mesh.
        low.insert(2,(low[1]+low[2])*.5)
        circuit=rings+[middle]+low
        lengths=[len(p) for p in circuit]
        offsets=np.cumsum([0]+lengths)
        q=[]
        for j,(m,n) in enumerate(zip(lengths,lengths[1:])):
            keep=np.arange(m)
            if m!=n:
                h=(m-n)//2
                cuts=np.floor((np.arange(h)+.5)*m/h).astype(int)-1
                q.extend((cuts[:,None]+np.arange(4)+offsets[j]).tolist())
                keep=np.delete(keep,np.r_[cuts+1,cuts+2])
            u,w=keep+offsets[j],np.arange(n)+offsets[j+1]
            q.extend(np.column_stack((u,np.roll(u,-1),np.roll(w,-1),w)))
        p,faces=np.vstack(circuit),np.asarray(q,dtype=int)
        # Orient per-face angles against the planar cap axis as a fold check.
        ang,ratio=construct.quality(p,faces)
        need(ang.min()>0,'fold in new stack')
        g.groups.extend(rings[2:]+low[:-1])
        g.patches[key]=(p,faces)
        g.debit+=len(faces)-len(quads)
        cost.append(dict(inner=count,outer=outer,buffer=len(middle),prior=len(old),new=len(p),
                         max_error=error,peak_ratio=float(ratio.max()),min_angle=float(ang.min())))
    need(cost,'no applicable stacks')
    return cost


def propose(v,t):
    g=layers.seed(v,t)
    cost=reissue(g)
    p,q,r,report=layers.build(g,None,68)
    report.update(method='independent annular lattices',stacks=cost)
    return p,q,r,report
