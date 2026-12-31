"""Coupled station events on local ruled walls, independent of global partition.

A corridor is a sequence of opposite edges, possibly traversing many incident
wall charts. Its subdivision is one binary unknown shared by its two ends.
Irregular neighbouring charts determine parity on the contracted dual graph.
"""
from collections import defaultdict,Counter
import numpy as np
from ..regrid import features,source
from ..v3 import atlas,float_guard
from ..v5.reserve import _bind
from ..v4 import design

def survey(v,t):
    """Look for axial intervals by the incidence of source strips, not radius rank."""
    found=[]
    audit={}
    for axis,order in (('Z',[0,1,2]),('X',[1,2,0]),('Y',[2,0,1])):
        y=v[:,order]
        rows=features.circles(y,t)
        detail=Counter(rings=len(rows))
        audit[axis]=detail
        if len(rows)<2:continue
        owner=np.full(len(v),-1,int)
        for i,row in enumerate(rows):
            owner[row['loop']]=i
        groups=defaultdict(list)
        labels=owner[t]
        valid=np.flatnonzero((labels.min(1)>=0)&(labels.min(1)!=labels.max(1)))
        for k in valid:
            pair=tuple(sorted(set(labels[k].tolist())))
            if len(pair)==2:groups[pair].append(k)
        for (lo,hi),ids in groups.items():
            a,b=rows[lo],rows[hi]
            dz=b['z']-a['z']
            if dz<.0002 or np.linalg.norm(np.subtract(a['center'],b['center']))>.00022:continue
            if len(ids)!=len(a['loop'])+len(b['loop']):
                detail['partial']+=1
                continue
            p=y[t[ids]]
            n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
            d=p.mean(1)[:,:2]-a['center']
            dot=np.sum(n[:,:2]*d,1)
            scale=np.linalg.norm(n[:,:2],axis=1)*np.linalg.norm(d,axis=1)
            if not (np.all(dot>.88*scale) or np.all(dot<-.88*scale)):
                detail['axial_normal_rejected']+=1
                continue
            detail['supported']+=1
            taper=abs(a['radius']-b['radius'])>.00008
            detail['taper' if taper else 'straight']+=1
            found.append(dict(axis=axis,a=a['loop'],b=b['loop'],taper=taper,
                              bore=bool(dot[0]<0),span=float(np.hypot(dz,a['radius']-b['radius']))))
    return found,{k:dict(v) for k,v in audit.items()}

def _cycle(r):
    return [atlas.edge(x,y) for x,y in zip(r,r[1:]+r[:1])]

def _bands(v,patches,events,report):
    """Chart ownership proves every interval actually has both opposite edges."""
    owners,charts=atlas._ports(patches)
    taken=set()
    bands=[]
    for event in events:
        a,b=event['a'],event['b']
        if len(a)!=len(b):
            report['unequal']+=1
            continue
        A,B=_cycle(a),set(_cycle(b))
        mappings=[]
        for e in A:
            hits=[i for i in owners.get(e,[]) if len(charts[i])==4 and charts[i][(charts[i].index(e)+2)%4] in B]
            if len(hits)!=1:break
            i=hits[0]
            c=charts[i]
            k=c.index(e)
            mappings.append((i,e,c[(k+2)%4],c[k-1],c[(k+1)%4]))
        if len(mappings)!=len(a) or {r[2] for r in mappings}!=B:
            report['unpaired']+=1
            continue
        charts_here={m[0] for m in mappings}
        if charts_here & taken:
            report['conflict']+=1
            continue
        spokes=sorted({e for m in mappings for e in m[3:]})
        if len(spokes)!=len(a):continue
        taken.update(charts_here)
        bands.append((event,mappings,spokes))
    source.need(bands,'no cylindrical wall survived shared charts')
    return bands,taken

def _paths(bands):
    """Contract opposite edges through all adjacent axial events."""
    other=defaultdict(list)
    for _,mappings,_ in bands:
        for i,e,f,_,_ in mappings:
            other[e].append(f)
            other[f].append(e)
    components={}
    for seed in sorted(other):
        if seed in components:continue
        row=[seed]
        components[seed]=row
        for e in row:
            for h in other[e]:
                if h not in components:
                    components[h]=row
                    row.append(h)
    return components

def _budget(v,bands,covered,report):
    paths=_paths(bands)
    rails=set()
    # No extra ring at a station shared by two adjacent strips. On an
    # isolated interval carry one real four-way editing rail if it fits.
    degree=Counter(tuple(sorted(e[k])) for e,_,_ in bands for k in ('a','b'))
    for e,ms,spokes in bands:
        shared=any(degree[tuple(sorted(e[k]))]>1 for k in ('a','b'))
        length=np.linalg.norm(v[e['a']]-np.roll(v[e['a']],1,axis=0),axis=1)
        if not shared and length.max()<e['span']*8.5:
            rails.update(spokes)
    def balance(v,owners,charts,fixed):
        # Every corridor is represented once at each endpoint, so the
        # remaining graph is still a parity problem on ordinary edges.
        contracted=[]
        portals=defaultdict(list)
        for i,row in enumerate(charts):
            here=[]
            if i not in covered:
                for edge in row:
                    key=paths[edge][0] if edge in paths else edge
                    here.append(key)
                    portals[key].append(i)
            contracted.append(here)
        mandatory={paths[e][0] if e in paths else e for e in fixed}
        source.need(all(len(indices)==2 for indices in portals.values()),'nonbinary contracted interface')
        crossed=atlas.balance(v,portals,contracted,mandatory)
        split=set(rails)
        for edge in crossed:split.update(paths.get(edge,[edge]))
        dict.update(report,corridors=len({row[0] for row in paths.values()}),
                      coupled_splits=sum(e in paths for e in crossed),rail_spokes=len(rails))
        return split
    return balance

def _rings(v,shared,split,cells,bands):
    rows=[]
    idx={a:i for i,a in enumerate([*sorted(shared),*sorted(split)])}
    # Interior keys of each doubled sector identify its middle station.
    middle={}
    offset=len(idx)
    for keys,inner,q in cells:
        if len(inner)==1 and len(keys)==8:
            middle[frozenset(keys[::2])]=offset
        offset+=len(inner)
    found=set()
    for e,ms,spokes in bands:
        for row in (e['a'],e['b']):
            ring=[]
            for a,edge in zip(row,_cycle(row)):
                ring.append(idx[a])
                if edge in split:ring.append(idx[edge])
            key=frozenset(ring)
            if key not in found:rows.append(ring)
            found.add(key)
        if not all(s in split for s in spokes):continue
        source.need(len(spokes)==len(ms),'missing axial generator')
        link={a:s for s in spokes for a in s if a in e['a']}
        row=[]
        for a,(_,edge,end,_,_) in zip(e['a'],ms):
            row.append(idx[link[a]])
            if edge in split:row.append(middle[frozenset(edge+end)])
        rows.append(row)
    return rows

def plan(v,t,events,report,tolerance=.004,slack=.001):
    raw,inc=atlas.domains(v,t,tolerance)
    patches,shared=atlas.junctions(v,raw,inc,slack)
    bands,covered=_bands(v,patches,events,report)
    dict.update(report,walls=len(bands),bores=sum(e['bore'] for e,_,_ in bands),
                  tapers=sum(e['taper'] for e,_,_ in bands),
                  axes=dict(Counter(e['axis'] for e,_,_ in bands)))
    balance=_budget(v,bands,covered,report)
    engine=_bind(atlas.plan,domains=lambda *_:(raw,inc),junctions=lambda *_:(patches,shared),balance=balance)
    rec,state=engine(v,t,tolerance,slack,ceiling=10,cross=.002)
    rows=_rings(v,shared,state[3],state[4],bands)
    rec['events']=dict(report)
    return rec,(state,rows)

def emit(state):
    state,rows=state
    p,q,_=atlas.emit(state)
    return float_guard.guard(p,q),q,regular(q,rows)

def regular(q,rows):
    deg=np.bincount(q.ravel())
    loops=[]
    for r in rows:
        if np.all(deg[r]==4):
            try:design._rings(q,[r])
            except design.FAIL:continue
            loops.append(r)
    return loops
