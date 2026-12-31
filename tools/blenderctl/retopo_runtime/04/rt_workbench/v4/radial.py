"""Continuous stepped walls and their adjacent land topology, in millimetres.

Recognize chains of coaxial side surfaces by exact face incidence. A free
transition consumes a path of 1- or 3-interval steps; a protected transition
also has to pay for internal spokes. Position and spacing constraints are
relinearized on the original wall samples before each proposal is priced.
"""
from collections import defaultdict
import numpy as np
from ..v3 import stacks as s, rulings
from ..regrid.source import need, shell
from ..v2 import chords
from . import rad_fit as fit, rad_strip as strip

def _chains(g):
    rows=s.features.circles(g.v,g.f)
    owner={v:i for i,r in enumerate(rows) for v in r['loop']}
    adj=defaultdict(dict)
    for k,faces in g.faces.items():
        pts=np.unique(g.f[faces]).tolist()
        a={owner.get(i) for i in pts}
        if None in a or len(a)!=2:continue
        i,j=sorted(a)
        if len(pts)!=len(rows[i]['loop'])+len(rows[j]['loop']) or len(pts)!=len(faces):continue
        if np.linalg.norm(np.subtract(rows[i]['center'],rows[j]['center']))>.0002:continue
        adj[i][j]=adj[j][i]=k
    chains=[]
    used=set()
    for i in sorted(adj):
        if len(adj[i])!=1 or i in used:continue
        path=[i];zones=[]
        used.add(i)
        for node in path:
            rest=[k for k in adj[node] if k not in used]
            if len(rest)!=1:break
            k=rest[0]
            path.append(k);zones.append(adj[node][k]);used.add(k)
        if len(path)<4:continue
        if rows[path[0]]['radius']<rows[path[-1]]['radius']:
            path.reverse();zones.reverse()
        seq=[rows[k] for k in path]
        if not any(abs(a['z']-c['z'])<.00001 for a,c in zip(seq,seq[1:])):continue
        if not all(a['radius']>c['radius'] for a,c in zip(seq,seq[1:]) if abs(a['z']-c['z'])<.00001):continue
        chains.append((seq,tuple(zones)))
    return sorted(chains,key=lambda c:tuple(c[0][0]['center']))

def _ends(g,k,row):
    return next(path for path in g.paths[k] if path[0][1][0] in row['loop'])

def _column(g,seq,zones,probes):
    center=np.mean([r['center'] for r in seq],axis=0)
    parts=fit.groups(seq)
    start=_ends(g,zones[0],seq[0])
    end=_ends(g,zones[-1],seq[-1])
    need(len(start)==1,'junction at foot')
    pins=g.v[[r[0] for u,r in end],:2]-center if len(end)>1 else []
    local=fit.local(center,parts,probes)
    counts=[fit.count(group) for group in parts]
    if len(pins):
        # Price clearance for the largest departure from equally spaced
        # knot positions at the mating planar sectors.
        a=np.sort(fit.b.angle(pins))
        span=np.diff(np.r_[a,a[0]+fit.b.TAU])/fit.b.TAU
        if np.max(abs(span*counts[-1]-np.rint(span*counts[-1])))>.15:counts[-1]+=2
    history=[]
    cache={}
    for _ in range(4):
        # Counts propagate outwards; no unequal-parity seam can be priced.
        for j in reversed(range(len(counts)-1)):counts[j]=max(counts[j+1],counts[j])
        need(max(counts)<240,'annular lattice too large')
        paths,rec=fit.fit(g,parts,center,counts,pins,local,cache)
        history.append(dict(intervals=counts.copy(),fit=rec))
        if rec['error']<.00995:
            try:
                pieces,rings,cuts,internal=strip.strip(paths,center)
                break
            except ValueError as exc:
                history[-1]['closure']=str(exc)
                counts[int(np.argmax(np.diff(-np.array(counts))))+1]+=2
                continue
        # Add resolution only at a violated support, not at all rows.
        counts[int(np.argmax(rec['profile']))]+=2
    else:raise ValueError('annular fit or land closure outside tolerance')
    g.share(start[0][0],paths[0][0])
    if len(end)==1:g.share(end[0][0],paths[-1][-1])
    else:
        s.stations._lower(g,zones,seq,paths[-1])
        for u,r in end:
            target=g.other(zones[-1],u)
            if target in g.normal and len(g.edges[target])==3:g.tangent[target]=u
    for i in zones:g.labels[i]='annular'
    g.groups.extend(rings)
    item=s._entry(g,zones,internal,'annular')
    need(item['Q']==sum(len(q) for p,q in pieces),'unbalanced transition')
    g.logs.setdefault('columns',[]).append(dict(regions=list(zones),paths=cuts,iterations=history,Q=item['Q']))
    return pieces,item

def plan(v,t):
    g=s.regions.Partition(v,t,len(t))
    g.tangent={};g.groups=[]
    chains=_chains(g)
    need(chains,'no complete coaxial wall chain')
    metric=shell(v,t)
    chi=metric['chi']
    cap=min(len(v)*4//5-chi,len(t)*2//5)
    # Survey each original face in compact parts. For larger shells use
    # an evenly spaced mixture of face-index and area samples.
    probes=chords.prepare(v,t,min(len(t),4096))
    pieces=[];bill=[]
    for seq,zones in chains:
        charts,item=_column(g,seq,zones,probes)
        pieces.extend(charts);bill.append(item)
    s._curves(g,True)
    rulings._accurate(g)
    from . import rad_guard
    guarded=rad_guard.condition(g,probes)
    s._corridors(g,12.)
    s.domains.route(g)
    for i in g.aprons:g.reserve([i],*s.domains.plane(g,i),'apron')
    s.domains.route(g)
    for ids,(pts,q) in g.patches.items():
        boundary=sum(len(g.get(u))-1 for i in ids for u in g.edges[i] if g.other(i,u) not in ids)
        entry=s._entry(g,ids,len(pts)-boundary,g.labels[ids[0]])
        need(entry['Q']==len(q),'stray port in curve')
        bill.append(entry);pieces.append((pts,q))
    free=sorted(set(g.faces)-set(g.labels))
    floor=sum(item['Q'] for item in bill)+sum(s._entry(g,(i,),0,'plane')['Q'] for i in free)
    for i in free:
        entry,_,shape=min(s._plane_offers(g,i,True),key=lambda a:a[1]+a[0]['Q'])
        bill.append(entry);pieces.append(shape)
    edges=defaultdict(list)
    for item in bill:
        for u,n in zip(item['arcs'],item['spans']):edges[tuple(u)].append(n)
    need(all(len(row)==2 and row[0]==row[1] for row in edges.values()),'invalid shared subdivisions')
    Q=sum(item['Q'] for item in bill)
    need(Q==sum(len(q) for p,q in pieces),'inconsistent section cost')
    rec=dict(Q=Q,V=Q+chi,T=2*Q,capQ=cap,domains=bill,diagnostic=Q>cap,floorQ=floor,
          variant='moving wall projections and cyclic cut paths',rings=list(map(len,g.groups)),
          annuli=g.logs['columns'],exterior=guarded,ports=len(edges))
    return rec,((),tuple(pieces),(),g.groups,Q,Q+chi)

def emit(state):
    return s.emit(state)
