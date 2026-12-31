"""Optional concentric tool surfaces. Open interfaces are negotiated before filling.

This branch uses the legacy feature detector for supported stepped bosses.
General surfaces go to the independent chart/rail engine. Coarser chord
budgets are diagnostic candidates and never silently change acceptance limits.
"""
import numpy as np
from ..regrid import construct,regions,layout,bands,features
from ..regrid.source import need
from .planar import optimize


def _resample(g,key,steps):
    # Recover consecutive planar annuli via common contours, not face numbers.
    cells=[set(np.unique(g.f[g.faces[k]])) for k in key]
    interfaces=[a&b for a,b in zip(cells,cells[1:])]
    rows=[cells[0]-interfaces[0]]+interfaces+[cells[-1]-interfaces[-1]]
    need(all(len(s)>=steps for s in rows),'too few stations')
    sections={frozenset(r['loop']):r for r in features.circles(g.v,g.f)}
    need(all(frozenset(r) in sections for r in rows),'non-circular interface')
    origin=np.mean([sections[frozenset(r)]['center'] for r in rows],axis=0)
    rails=[]
    outer=[]
    for j,s in enumerate(rows):
        c=sections[frozenset(s)]
        raw=g.v[c['loop']]
        fixed=[]
        if j in (0,len(rows)-1):
            i=key[0 if j==0 else -1]
            for path in g.paths[i]:
                if path[0][1][0] not in s:continue
                outer.append((j,path))
                if len(path)>1:fixed=[r[0] for _,r in path]
        # Allocate integer spans in cyclic order with exact shared tangent points.
        points=np.empty((steps,3))
        points[:,2]=c['z']
        phase=np.arange(steps)*bands.TAU/steps
        exact={}
        if fixed:
            theta=bands.angle(g.v[fixed,:2]-origin)
            ids=np.argsort(theta)
            start=theta[ids[0]]
            marks=np.rint((theta[ids]-start)*steps/bands.TAU).astype(int)
            need(len(set(marks%steps))==len(marks),'insufficient contact resolution')
            phase=np.interp(np.arange(steps),np.r_[marks,steps],np.r_[theta[ids],start+bands.TAU])
            exact={k:g.v[fixed[m]] for k,m in zip(marks,ids)}
        basis=bands.vector(phase)
        r=c['radius']
        chord=r*(1-np.cos(np.pi/steps))
        original=r*(1-np.cos(np.pi/len(raw)))
        points[:,:2]=origin+basis*(r+.5*(chord-original))
        for k,v in exact.items():points[k]=v
        rails.append(points)
    # Keep requested editable intermediate loops on straight tube spans.
    old,_=g.patches[key]
    extra=sorted(set(old[:,2])-set(x[0,2] for x in rails))
    layers=[]
    for i,row in enumerate(rails):
        layers.append(row)
        if i==len(rails)-1:break
        z=row[0,2]
        end=rails[i+1][0,2]
        for h in sorted(extra,reverse=z>end):
            if min(z,end)<h<max(z,end) and abs(np.linalg.norm(row[0,:2]-origin)-
                       np.linalg.norm(rails[i+1][0,:2]-origin))<.0001:
                layers.append(row+(rails[i+1]-row)*((h-z)/(end-z)))
                extra.remove(h)
    # Reissue both ports. A port can consist of any number of open subarcs.
    for j,path in outer:
        row=rails[j]
        for u,r in path:
            g.target.pop(u,None)
            if len(path)==1:g.share(u,row)
            else:
                a,b=[int(np.argmin(regions.dist(row,g.v[k]))) for k in (r[0],r[-1])]
                need(max(regions.dist(row[a],g.v[r[0]]),regions.dist(row[b],g.v[r[-1]]))<.0001,'lost contact')
                dr=1 if (b-a)%steps<=(a-b)%steps else -1
                ids=(a+dr*np.arange(((b-a)*dr)%steps+1))%steps
                g.share(u,row[ids])
    idx=np.arange(steps)
    q=np.column_stack((idx,np.roll(idx,-1),np.roll(idx,-1)+steps,idx+steps))
    faces=np.vstack([q+steps*i for i in range(len(layers)-1)])
    g.debit+=len(faces)-len(g.patches[key][1])
    g.patches[key]=(np.vstack(layers),faces)
    return layers[2:-1]


def seed(v,f):
    g=regions.Partition(v,f,2*len(f))
    need(bands.stacks(v,f,features.circles(v,f)),'no supported stepped rings')
    layout.recognize(g)
    from .rails import refit
    g.logs['chord_refits']=refit(g)
    return g


def build(g,steps=None,extra=None,polish=4):
    import copy
    g=copy.deepcopy(g)
    if steps:
        g.groups=[]
        for key in list(g.patches):
            if g.labels[key[0]]=='annular':
                g.groups.extend(_resample(g,key,steps))
    # Count the entire feasible layout before spending interior points.
    floor=g.debit_floor()
    g.limit=len(g.f)*2
    raw=construct.fill(copy.deepcopy(g),improve=False)
    p,q,rings,bill=raw
    first=len(q)
    if extra:
        g.limit=first+extra
        p,q,rings,bill=construct.fill(g)
    start=len(q)
    p,q,rings,progress=optimize(p,q,rings,rounds=polish)
    return p,q,rings,dict(method='sections',steps=steps,extra=extra,floor=floor,
       packed=first,before=start,planar_net_removed=start-len(q),polish=progress,
       planar=sum(x['quads'] for x in bill['pieces'] if x['kind'] in ('plane','apron'))-(start-len(q)),
       loops=list(map(len,rings)))
