"""Surface first, full integer ledger, station surgery, materialization and real LODs."""
import numpy as np
from . import radial, frame, cycles, extrusion, levels, portals, rewrite
from ..v3 import sweep, atlas, float_guard
from ..regrid import construct, source, distance, intersect
from ..v2 import chords
from ..regrid.source import need

PARAMETERS=dict(engine=4,revision="B",limit_mm=.01,level1_surface_mm=.08,normal_samples_per_distribution=128,
                base_percent=80,next_percent=75,passes=12,wide=[.0066,.0027],safe=[.00008,.00004])
FAIL=(IndexError,KeyError,ValueError,RuntimeError,ArithmeticError,StopIteration,np.linalg.LinAlgError)
def _options(v,t):
    # Each chart builder is a geometric applicability test on the original
    # surface. Topology and geometry are optimized inside each construction.
    yield 'columns',radial,{}
    yield 'aligned columns',frame,{}
    yield 'common section',extrusion,{}
    yield 'fillet',cycles,{}
    if 2*len(v)==len(t):
        yield 'periodic wall',sweep,dict(protect=True)
    yield 'port network',portals,{}
    yield 'tangent restricted junctions',portals,dict(tight=True)
    for e,s in (PARAMETERS['wide'],PARAMETERS['safe']):
        yield 'restricted chart growth '+str(e),atlas,dict(tolerance=e,slack=s,ceiling=9)

def _rings(q,rings):
    if not rings:return
    fans={}
    for f in q.tolist():
        for i,a in enumerate(f):fans.setdefault(a,{})[f[i-1]]=f[i-3]
    for r in rings:
        need(len(set(r))==len(r)>3,'invalid closed rail')
        for i,a in enumerate(r):
            row=fans[a]
            need(len(row)==4 and row[row[r[i-1]]]==r[(i+1)%len(r)],'incorrect rail fan order')

def _quality(p,q,rings,index,chi,lines):
    need(source.shell(p,q)['chi']==chi,'incorrect surface genus')
    _rings(q,rings)
    stats=rewrite.summary(p,q)
    need(stats['low']>0 and stats['upper']<180 and stats['charge']==4*chi,'bad angle or pole charge')
    diagonals=q[:,[[0,1,2],[0,2,3],[1,2,3],[1,3,0]]].reshape(-1,3)
    stats['normal_dot_min']=float(float_guard._score(p[diagonals])[0].min())
    need(stats['normal_dot_min']>.999,'unstable export normal under float32 conversion')
    tri=q[:,[0,1,2,0,2,3]].reshape(-1,3)
    need(not intersect.audit(p,tri)['hits'],'contact in the planned diagonal')
    err=index.nearest(p[q].mean(1))[0]
    stats.update(centre_mm=float(err.max()),outside=int(np.sum(err>.01)))
    if rings:
        stats['walls']=[chords.check(lines,p,z[:,[0,1,2,0,2,3]].reshape(-1,3)) for z in (q,np.roll(q,1,1))]
    return stats

def _score(s,cap):
    misses=sum(row['over']+row['unmatched'] for row in s.get('walls',[]))
    return (s['outside']>0,misses>0,s['Q']>cap,
            5*s['outside']+20*misses+s['extreme']*1.6+s['long']+s['Q']*.12+s['square']*.024,
            s['worst'],s['Q'])

def control(v,t):
    chi=len(v)-len(t)//2
    cap=min(4*len(v)//5-chi,2*len(t)//5)
    idx=distance.TriangleIndex(v,t)
    attempts=[]
    incumbent=None
    current=None
    for tag,kind,args in _options(v,t):
        if current:
            if current[2] or kind in (atlas,portals) and not current[3]['outside']:break
            if kind==portals and current[4] in ('common section','fillet','periodic wall') and not current[3]['outside']:break
        # If both diagonal checks ruled out the broad crossing, the
        # graph must still be able to retreat to a narrower support.
        if args.get('tight') and not any('unstable export normal' in str(r) for r in attempts) and not current:
            continue
        log=dict(method=tag)
        attempts.append(log)
        try:
            rec,state=kind.plan(v,t,**args)
            V,Q=int(rec['V']),int(rec['Q'])
            need(V-Q==chi and Q>0 and rec['capQ']==cap,'inconsistent initial whole-object budget')
            log.update(quoted_Q=Q,quoted_V=V,excess=Q-cap)
            x,f,r=kind.emit(state)
            need(len(x)==V and f.shape==(Q,4),'initial graph differs from quote')
            lines=chords.prepare(v,t,PARAMETERS['normal_samples_per_distribution']) if r else []
            x=np.asarray(x,'f').astype(float)
            # Process disjoint active stars in the global graph. Curved fillet
            # rails cannot slide away from their fitted gauges.
            active=kind not in (cycles,sweep)
            change=None
            if active:
                try:
                    bill,pending=rewrite.propose(x,f,r,cap,rounds=PARAMETERS['passes'] if Q<20000 else 5)
                    u,g,h=rewrite.emit(pending)
                    need(len(u)==bill['V'] and len(g)==bill['Q'],'exchange count mismatch')
                    change=(u,g,h,bill)
                except FAIL as e:log['surgery_error']=str(e)[:150]
            for p,q,loops,graph in ([change] if change else [])+[(x,f,r,None)]:
                try:
                    if kind in (portals,atlas,extrusion):
                        p=float_guard.guard(p,q)
                    # A candidate planar cycle has to repay its charge from
                    # the preceding topology reduction, without overspending.
                    if graph and Q-len(q)>3 and graph['after']['long'] and len(q)<9500:
                        from . import circuit
                        try:
                            y,h,details=circuit.solve(p,q,loops,Q-len(q))
                            if details:
                                z=rewrite.summary(y,h)
                                old=graph['after']
                                if (z['long']<old['long'] and z['extreme']<=old['extreme'] and
                                    z['pole']<=graph['before']['pole'] and z['worst']<=old['worst']+.00001 and
                                    z['Q']<=(cap if old['Q']<=cap else Q)):
                                    _quality(y,h,loops,idx,chi,lines)
                                    graph=dict(graph,after=z,prior=old,cut=details,Q=len(h),V=len(y))
                                    p,q=y,h
                        except FAIL as error:log['walk_rejected']=str(error)[:120]
                    s=_quality(p,q,loops,idx,chi,lines)
                    score=_score(s,cap)
                    log['revised' if graph else 'original']=s
                    if incumbent is None or score<incumbent:
                        incumbent=score
                        current=p,q,loops,s,tag,rec,graph
                    if graph and (not s['outside'] and s['extreme']<=graph['before']['extreme'] and
                         s['long']<=graph['before']['long'] and s['pole']<=graph['before']['pole']
                         and s['Q']<=graph['before']['Q']):break
                except FAIL as err:
                    log['graph_error' if graph else 'input_error']=str(err)[:160]
        except FAIL as err:
            log['rejected']=type(err).__name__+' '+str(err)[:180]
    need(current is not None,'no admissible closed graph '+str(attempts)[-950:])
    p,q,r,s,tag,rec,graph=current
    return p,q,r,dict(Q=len(q),V=len(p),T=len(q)*2,capQ=cap,method=tag,primary=rec,
                    exchanges=graph,selection=s,attempts=attempts)

def generate(v,t):
    p,q,r,plan=control(v,t)
    Q,V=plan['Q'],plan['V']
    chi=V-Q
    runtime,state=levels.plan(v,t,2*Q)
    sizes=list(map(int,runtime['T']))
    limits=[min(len(t),2*Q)*3//4,sizes[0]*3//4]
    plan.update(targets=limits,planned_T=[2*Q,*sizes],planned_V=[V,*[n//2+chi for n in sizes]],
                budget_met=Q<=plan['capQ'] and all(n<=m for n,m in zip(sizes,limits)),tiers=runtime)
    need(runtime["top_T"]==2*Q,"runtime ledger detached from the revised graph")
    assets=levels.emit(state)
    need(len(assets)==2,'missing runtime level')
    for i,(x,f,item) in enumerate(assets,1):
        need(len(f)==plan['planned_T'][i]==item['T'] and len(x)==plan['planned_V'][i],
                'compiled LOD differs from integer budget')
        item['V']=len(x)
    yield 'LOD0',p,q,r,plan
    for i,(x,f,item) in enumerate(assets,1):
        yield 'LOD'+str(i),x,f,[],item
