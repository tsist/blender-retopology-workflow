"""Parity-constrained hinge domains on source geometry, including mixed stations."""
import numpy as np
from collections import Counter,defaultdict
from ..v3 import atlas
from ..v4 import portals
from ..v5.reserve import _bind,_view
from . import axis_events as ev

def _separate(v,raw,events,report):
    # Exact convex facets on the same wall are sometimes merged by the
    # general envelope. Recover generator edges from the original stations.
    owners,charts=atlas._ports(raw)
    taken=set()
    output=[]
    fixed=set()
    for event in events:
        a,b=event['a'],event['b']
        if len(a)!=len(b):continue
        # Only substitute when all other neighbours use the exact polygon.
        A=ev._cycle(a);B=ev._cycle(b)
        if not all(e in owners for e in A+B):continue
        end=set(a+b)
        ids={i for e in A+B for i in owners[e] if all(y in end for edge in charts[i] for y in edge)}
        if not ids or ids&taken:continue
        if len(ids)==len(a) and all(len(charts[k])==4 for k in ids):
            continue  # preserve native dual ordering on resolved facets
        if {e for i in ids for e in charts[i] if any(j not in ids for j in owners[e])}!=set(A+B):continue
        i=int(np.argmin(np.linalg.norm(v[b]-v[a[0]],axis=1)))
        c=b[i:]+b[:i]
        if not all(atlas.edge(x,y) in owners or any(x in [z for e in charts[j] for z in e] and
                    y in [z for e in charts[j] for z in e] for j in owners[A[k]] if j in ids)
                    for k,(x,y) in enumerate(zip(a,c))):continue
        u=np.column_stack([a,np.roll(a,-1),np.roll(c,-1),c])
        x=v[u]
        n=np.cross(x[:,2]-x[:,0],x[:,3]-x[:,1])
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-15)
        gap=np.ptp(np.sum((x-x[:,0,None])*n[:,None],axis=2),axis=1)
        if np.max(gap)>.00018:continue
        j=next(j for j in owners[A[0]] if j in ids)
        if raw[j][0]@n[0]<0:n=-n;u=u[:,::-1]
        output.extend((normal,[row]) for normal,row in zip(n,u.tolist()))
        taken.update(ids);fixed.update(end)
    dict.update(report,source_knots=len(fixed),restored_facets=len(output))
    patches=output+[p for i,p in enumerate(raw) if i not in taken]
    incidence=defaultdict(set)
    for n,rings in patches:
        for ring in rings:
            for x,y in ev._cycle(ring):incidence[x].add(y);incidence[y].add(x)
    return patches,incidence

def plan(v,t,events,report):
    state={}
    def domains(x,t,envelope):
        raw,_=atlas.domains(x,t,envelope)
        return _separate(x,raw,events,report)
    def route(x,patches,owners,charts,fixed):
        if 'bands' not in state:
            bands,covered=ev._bands(x,patches,events,report)
            state.update(bands=bands,balance=ev._budget(x,bands,covered,report))
            dict.update(report,walls=len(bands),bores=sum(e['bore'] for e,_,_ in bands),
                 tapers=sum(e['taper'] for e,_,_ in bands),axes=dict(Counter(e['axis'] for e,_,_ in bands)))
        # Preserve the existing opportunity cost of every remote split.
        # Only solve a changed parity problem if the wall cannot reuse it.
        prior,ncycles=portals._route(x,patches,owners,charts,fixed)
        compatible=all((m[1] in prior)==(m[2] in prior) for _,ms,_ in state['bands'] for m in ms)
        if compatible:
            proposal=state['balance'](x,owners,charts,fixed)
            spokes={s for _,_,seq in state['bands'] for s in seq}
            state['reuse']=True
            report['reused_cut_graph']=1
            report['coupled_splits']=sum(path[0] in prior for e,path in ev._paths(state['bands']).items() if e==path[0])
            return (prior-spokes)|(proposal&spokes),ncycles
        # Restrict dual-cycle optimization to the complement of rail walls;
        # the protected spokes are variables in the contracted solve only.
        protected={e for _,ms,_ in state['bands'] for m in ms for e in m[1:]}
        def resolve(v,owners,charts,unused):
            return state['balance'](v,owners,charts,fixed)
        restricted=_bind(portals._route,atlas=_view(atlas,balance=resolve))
        return restricted(x,patches,owners,charts,fixed|protected)
    prepare=_bind(portals.plan,atlas=_view(atlas,domains=domains),_route=route)
    prepare.__kwdefaults__=dict(portals.plan.__kwdefaults__)
    # Incidence-preserving source contours are necessary around slit domains.
    rec,graph=prepare(v,t,relay=True)
    rows=ev._rings(v,graph[2],graph[3],graph[4],state['bands'])
    rec['events']=dict(report)
    return rec,(graph,rows)

def emit(state):
    graph,rows=state
    p,q,_=portals.emit(graph)
    return p,q,ev.regular(q,rows)


def relax(p,q,r):
    from . import chart_energy
    base=p
    x=p.copy()
    n,P,free=chart_energy._constants(p,q,None)
    fixed=sorted({a for row in r for a in row})
    free[fixed]=0
    P[fixed]=0
    active=(free[q]>0).any(1)
    for _ in range(9 if len(q)<10000 else 5):
        if not chart_energy._step(x,q,base,n,P,active,.000008):break
    return x
