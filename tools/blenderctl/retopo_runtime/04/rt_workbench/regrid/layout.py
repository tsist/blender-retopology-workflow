"""Infer arc families and place their common boundaries before paving free planes."""
from collections import defaultdict
import numpy as np
from .regions import Partition,dist
from .features import circles
from .source import need
from . import ruled


def stepped(g,i):
    """Axial pocket with planar ledges: extend each segment to the lower station."""
    top=max(g.paths[i],key=len)
    floor=min(g.paths[i],key=len)
    need(len(floor)==1,'unsupported stepped section')
    low=floor[0][0]
    bottom=g.raw(low)[0,2]
    levels=sorted(set(float(np.mean(g.raw(u)[:,2])) for u,r in top if len(r)>2))
    need(len(levels)==2 and bottom<levels[0],'unrecognised pocket stations')
    total=[]
    parity=sum(len(r)-1 for u,r in top)%2==0
    for u,r in top:
        if len(r)==2:continue
        P=g.v[r]
        if parity and P[0,2]==levels[-1]:
            m=len(P)//2
            P=np.insert(P,m,(P[m]+P[m-1])/2,axis=0)
            parity=False
        layers=[]
        for z in (bottom,*levels):
            if z>P[0,2]+.0001:continue
            row=P.copy()
            row[:,2]=z
            layers.append(row)
        total.append(ruled.walk(layers))
    pts,q=weld(total)
    # The bottom circumference and upper ledges need not have the same
    # sampling phase. Constrain opposite rays as well as one-sided radii.
    from .bands import angle,fit,order,errors
    source=next((c for c in circles(g.v,g.f) if set(c['loop'])==set(g.arcs[low])),None)
    need(source is not None,'non-circular stepped bore')
    center=np.array(source['center'])
    original=order(g.v[source['loop'],:2]-center)
    ids=np.where(abs(pts[:,2]-bottom)<1.e-5)[0]
    ids=ids[np.argsort(angle(pts[ids,:2]-center))]
    xy=pts[ids,:2]-center
    fitted,residual=fit([(0,0.,original)],np.stack((xy,xy)),tol=.0086)
    need(max(errors(original,order(fitted[0])))<.0098,'back bore radial error')
    pts[ids,:2]=fitted[0]+center
    g.consume(i,pts,q,'stepped-bore')


def weld(pieces):
    pts=[]
    idx=defaultdict(list)
    quads=[]
    for p,q in pieces:
        local=[]
        for x in p:
            key=tuple(np.round(x,5))
            j=next((k for k in idx[key] if dist(pts[k],x)<.000004),None)
            if j is None:
                j=len(pts)
                idx[key].append(j)
                pts.append(x)
            local.append(j)
        quads.extend(np.asarray(local)[q].tolist())
    return np.array(pts),np.array(quads)


def post(g,rows,segments):
    from . import bands
    regions=[]
    for a,b in zip(rows,rows[1:]):
        vertices=set(a['loop'])|set(b['loop'])
        matches=[i for i in g.faces if i not in g.labels and set(np.unique(g.f[g.faces[i]]))==vertices]
        need(len(matches)==1,'invalid axial strip')
        regions+=matches
    layers,quads,main,details=bands.solve(g.v,g.f,rows,segments=segments)
    for i,raw,actual in [(regions[0],rows[0],layers[0]),(regions[-1],rows[-1],layers[-1])]:
        for path in g.paths[i]:
            if path[0][1][0] not in raw['loop']:continue
            for u,r in path:
                if len(path)==1:g.share(u,actual)
                else:
                    a,b=[int(np.argmin(dist(actual,g.v[k]))) for k in [r[0],r[-1]]]
                    need(max(dist(actual[a],g.v[r[0]]),dist(actual[b],g.v[r[-1]]))<.0001,'lost tangency')
                    n=len(actual)
                    reverse=(b-a)%n>n//2
                    chain=actual[np.arange(b,a+n*(b>a)+1)%n][::-1] if reverse else actual[np.arange(a,b+n*(a>b)+1)%n]
                    g.share(u,chain)
                    g.tangent[g.other(i,u)]=u
    g.groups.extend([layers[k] for k in main])
    g.reserve(regions,np.vstack(layers),quads,'annular')
    g.logs.setdefault('sections',[]).append(details)


def lip(g,i,j):
    from . import rim
    mid=g.chain(i,j)
    low=max((u for u in g.edges[i] if u!=mid),key=lambda u:len(g.arcs[u]))
    top=max((u for u in g.edges[j] if u!=mid),key=lambda u:len(g.arcs[u]))
    keys=[low,mid,top]
    layers,q,details=rim.solve(g.v,g.f,[g.ordered(u) for u in keys])
    for u,p in zip(keys,layers):
        g.share(u,p)
    g.reserve([i,j],np.vstack(layers),q,'perimeter')
    g.logs['rim']=details


def recognize(g,segments=None,shoulder_count=None,arc_count=None):
    from . import bands
    g.tangent={}
    g.groups=[]
    rows=circles(g.v,g.f)
    stacks=bands.stacks(g.v,g.f,rows)
    for stack in stacks:
        post(g,stack,segments)
    curved=set(g.faces)-set(g.labels)-set(g.normal)
    while curved:
        base=min(curved,key=lambda i:(len(g.links[i]&curved),i))
        family=[base]
        curved.remove(base)
        for i in family:
            extra=sorted(g.links[i]&curved)
            family.extend(extra)
            curved.difference_update(extra)
        sizes=sorted(family,key=lambda i:len(g.edges[i]))
        if len(sizes)==1:
            i=base
            if len(g.paths[i])>1:
                stepped(g,i)
            elif len(g.edges[i])==4 and min(len(g.arcs[u]) for u in g.edges[i])==2:
                ruled.shoulder(g,i,shoulder_count)
            elif len(g.edges[i])==4:
                ruled.slot(g,i)
            else:raise ValueError('unknown isolated curved surface')
        elif len(sizes)==2:
            a,b=sizes
            def height(i):
                return g.v[g.f[g.faces[i]],2].mean()
            a,b=sorted(sizes,key=height)
            if any(
                    sum(len(g.arcs[u])==3 for u in g.edges[k])>=2 for k in sizes):
                lip(g,a,b)
            else:
                ruled.corner(g,b,a,arc_count)
        elif len(sizes)==3:
            from . import saddle
            mid,= [i for i in sizes if len(g.links[i].intersection(sizes))==2]
            ends=sorted(set(sizes)-{mid},key=lambda i:g.v[g.f[g.faces[i]],0].mean())
            sides=[next(j for j in g.links[e]&g.links[mid] if j in g.normal and abs(g.normal[j][2])<.001)
                   for e in ends]
            fields=[ends[0],mid,ends[1],*sides]
            for i,(p,q) in zip(fields,saddle.solve(g.v,g.f,[g.faces[k] for k in fields]),strict=True):
                # Transport free planar end corners when the adjacent arc solver slides them.
                if i in sides:
                    p=np.array(p,float)
                    for k in np.unique(g.f[g.faces[i]]):
                        if k in g.controls:
                            p[dist(p,g.v[k])<1.e-6]=g.controls[k]
                g.consume(i,p,q,'intersection')
        else:raise ValueError('unresolved chain of curved surfaces')
    return g
