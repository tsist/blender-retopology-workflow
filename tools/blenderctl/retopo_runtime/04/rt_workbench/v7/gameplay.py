"""Shape and fit constrained runtime candidates. No access to test fixtures."""
import numpy as np
from ..v6 import gameplay as previous_solver
from ..v5 import reduce5 as rd
from ..game import glb
from ..regrid import source,intersect
from . import rails,clearance,intervals,precision,fairtri

_FAIL=previous_solver._FAILURE
def capture(p,f):
    try:return intervals.Sections(p,f)
    except _FAIL:return None

def audit(x,t,section):
    if section is None:return dict(feasible=False,reason='missing reference')
    try:return section.evaluate(rd._meter_xyz(x),t)
    except _FAIL as exc:return dict(feasible=False,reason=str(exc)[:140])

def _axial(v,t,i,fields,cap,previous,master):
    source.need(master is not None,'no paired surfaces')
    from ..v4.frame import basis
    d=np.sort(np.ptp(v@basis(v,t),axis=0))
    source.need(d[-1]>=3*d[-2],'compact part uses general interval competition')
    pins=rd._guards(v,t,i,fields)[0]
    x,b,plan=rails.solve(v,t,i,dict(fields,master=master,capT=cap,protected=pins),previous)
    a=x.astype('f').astype(float)
    previous_mesh=(v,t) if previous is None else previous
    source.need(len(b)<len(previous_mesh[1]),'axial solution does not reduce triangles')
    source.need(np.isin(previous_solver._keys(v[pins]),previous_solver._keys(a)).all(),'lost protected point')
    n=glb.inspect(glb.encode(a,b,{}),a,b,{})['runtime_V']
    source.need(previous is None or n<=len(glb._split(*previous_mesh)[0]),'split growth')
    source.need(not intersect.audit(a,b)['hits'],'axial surface contact')
    peak=rd._check(v,t,a,b,i)
    return a,b,dict(solver='native_section',plan=plan,capT=cap,budget_met=len(b)<=cap,surface_mm=peak)

def solve(v,t,i,fields,cap,previous,master,sections):
    s,m=sections
    # A continuous paired bore has native polygons on both sides. The
    # precision path remains separate from a cheaper silhouette quote.
    axial=None
    try:axial=_axial(v,t,i,fields,cap,previous,master)
    except _FAIL as exc:why=str(exc)[:130]
    if axial is not None:
        a,b,log=axial
        log['constraints']=dict(winner='native_section',criterion='opposed rings and support stations')
    else:
        seed=previous_solver.solve(v,t,i,fields,cap,previous,master)
        if s is None:
            a,b,log=seed
            log['constraints']=dict(winner='no intervals',eligible=False)
        else:
            try:a,b,log=clearance.solve(v,t,i,fields,cap,previous,master,seed,sections)
            except _FAIL as exc:
                a,b,log=seed
                log['constraints']=dict(winner='geometric',eligible=False,rejected=str(exc)[:160])
        log['axial_skip']=why
    a=np.asarray(a,'f').astype(float)
    b=np.asarray(b,'i')
    p,phase=precision.prepare(a,b)
    u,shapes=fairtri.improve(p,b)
    def probes(x,f):return dict(source=audit(x,f,s),master=audit(x,f,m))
    tests=probes(p,u)
    if not np.array_equal(p,a) or not np.array_equal(u,b):
        old=probes(a,b)
        if any(old[k]['feasible'] and not tests[k]['feasible'] for k in old):
            p,u,tests=a,b,old
            shapes['reverted']='fit regression'
            phase=dict(phase,changed=0,peak_mm=0.,reverted='fit regression')
    eligible=bool(len(u)<=cap and all(z['feasible'] for z in tests.values()))
    log.update(phase=phase,fairtri=shapes,intervals=tests,initial_feasible=eligible,diagnostic_only=not eligible)
    return p,u,log
