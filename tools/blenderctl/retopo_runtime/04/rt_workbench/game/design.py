"""Offline candidate planner. Same-source, independently measured levels."""
import numpy as np
from . import reduce, pair, charts, envelope, layers, condition
from ..regrid import distance, intersect, construct, source
from ..regrid.source import need

PARAMETERS={'distance_mm':.01,'control_fraction':.8,'level_fraction':.75,
            'study_fractions':[.8,.58,.40],'study_limits_mm':[.05,.12,.35],
            'screen_width':1920,'horizontal_fov':55,'distance_in_diagonals':[3,7,15]}
# The exploratory series is always kept separate from dimensional checks.
UNSUITABLE=(ValueError,ArithmeticError,KeyError,IndexError,StopIteration,np.linalg.LinAlgError)


def _check(v,f,p,q):
    t=q[:,[0,1,2,0,2,3]].reshape(-1,3)
    st=source.shell(p,q)
    need(st['chi']==len(v)-len(f)//2 and st['quads']==len(q),'quad connectivity changed')
    a,r=construct.quality(p,q)
    need(a.min()>0 and not intersect.audit(p,t)['hits'],'folded candidate')
    checks=distance.surface(v,f,p,t,steps=4,refine=64)
    edge=np.linalg.norm(p[q]-p[np.roll(q,1,axis=1)],axis=2)
    return dict(T=len(t),V=len(p),min_angle=float(a.min()),long=int(sum(r>20)),
                max_ratio=float(r.max()),min_edge_mm=float(edge.min()),max_angle=float(a.max()),
                sharp=int(sum(a.min(1)<3)),flat=int(sum(a.max(1)>177)),
                peak=max(checks[d]['max_mm'] for d in ('forward','reverse')))


def _price(d,v,f):
    # Reject measured overshoot first. Price fragile high-aspect elements
    # and short-edges along with the total cost of geometry.
    shape=(d['long']+d['sharp']+d['flat']+6*np.log1p(d['max_ratio'])+
           4*np.log1p(.1/max(d['min_edge_mm'],1.e-9))+
           4*np.log1p(3/max(min(d['min_angle'],180-d['max_angle']),1.e-6)))
    return (d['peak']>.00994,d['V']>.8*len(v) or d['T']>.8*len(f),d['V']+shape)


def _general(v,f,log):
    # Charge seam points and field interiors to the same global budget.
    # A measured trial on the direct field solver precedes local matching.
    options=[]
    last=None
    # Exhaust legal geometric contractions before paying the cost of a
    # quadrangulation. A failed diagonalization does not suppress its peer.
    try:
        a,b,c=reduce.simplify(v,f,.00985,.08)
        g,n=pair._lawson(a,b,.0095)
        for ids,flips in ([(g,n),(b,0)] if n else [(b,0)]):
            try:
                p,q,plan,original=condition.alternative(a,ids,.0095,flips,with_origin=True)
                diag=_check(v,f,p,q)
                score=_price(diag,v,f)
                options.append((score,p,q,dict(method='condition',simplify=c,plan=plan)))
                log.append(dict(path='condition',flips=flips,simplified=len(a),**diag))
                x=condition.spread(p,q)
                if not np.array_equal(x,p):
                    diag=_check(v,f,x,q)
                    cost=_price(diag,v,f)
                    detail=dict(plan,tangential_move_mm=float(np.linalg.norm(x-p,axis=1).max()),
                                total_max_shift_mm=float(np.linalg.norm(x-original,axis=1).max()))
                    options.append((cost,x,q,dict(method='spread',simplify=c,plan=detail)))
                    log.append(dict(path='spread',flips=flips,simplified=len(a),**diag))
            except UNSUITABLE as ex:
                log.append(dict(path='condition',flips=flips,detail=str(ex)[:160]))
    except UNSUITABLE as ex:
        log.append(dict(path='contraction',detail=str(ex)[:160]))
    for eps,fit,fn in [(.00985,.0095,charts.rebuild),(.00985,.0095,pair.quadrangulate),
                       (.006,.0035,pair.quadrangulate),(0.,.009,pair.quadrangulate)]:
        if any(not score[0] and len(x)<=len(v)*.8 for score,x,_,_ in options):break
        try:
            if not eps:
                a,b,c=v,f,None
            elif last!=eps:
                a,b,c=reduce.simplify(v,f,eps,.42)
                last=eps
            p,q,plan=fn(a,b,fit)
            p=p.astype('f').astype(float)
            diag=_check(v,f,p,q)
            log.append(dict(path=fn.__name__,simplified=len(a),**diag))
            score=_price(diag,v,f)
            options.append((score,p,q,dict(method=fn.__name__,simplify=c,plan=plan)))
            if diag['peak']<=.00994 and (fn==pair.quadrangulate or len(p)<=len(v)*.8):break
        except UNSUITABLE as ex:
            log.append(dict(path=fn.__name__,error=type(ex).__name__,detail=str(ex)[:160]))
    need(options,'unable to form valid convex fields '+str(log))
    _,p,q,plan=min(options,key=lambda x:x[0])
    return p,q,[],plan


def generate(v,f,study=True):
    # Eligibility is derived from geometry only. Failed optional solvers
    # are recorded separately and never presented as successful generation.
    log=[]
    station=None
    try:
        station=layers.seed(v,f)
        p,q,rings,plan=layers.build(station,None,68)
        plan['chord_refits']=station.logs['chord_refits']
    except UNSUITABLE as ex:
        log.append(dict(path='sections',error=type(ex).__name__,detail=str(ex)[:160]))
        station=None
        p,q,rings,plan=_general(v,f,log)
    yield 'LOD0',p,q,rings,dict(primary=plan,alternatives=log)
    # Independent game triangles. Never derive runtime costs from CC.
    # Preserve complete measured circular stations and a one-triangle buffer.
    loops=layers.features.circles(v,f)
    vertices=[i for ring in loops for i in ring['loop']]
    pins=np.unique(f[np.isin(f,vertices).any(1)]) if vertices else ()
    minimum=reduce.simplify(v,f,.01,.36,protect=pins)
    lower=len(minimum[0])
    top=min(len(p),len(v))
    middle=max(.01,min(.99,np.sqrt(top*lower)/len(v)))
    for i,(x,t,c) in enumerate((reduce.simplify(v,f,.01,middle,protect=pins),minimum),1):
        t,c['planar_diagonals']=condition.reconnect(x,t)
        yield 'LOD'+str(i),x,t,[],c
    if not study:return
    for i,(ratio,eps) in enumerate(zip(PARAMETERS['study_fractions'],PARAMETERS['study_limits_mm'])):
        label='Study'+str(i)
        try:
            if station and not i:
                # Use a variable number of angular spans based on the source
                # and a separate far-view chord allowance. Price full planes.
                radius=max(r['radius'] for r in layers.features.circles(v,f))
                segments=max(9,int(np.ceil(np.pi/np.arccos(max(-1,1-eps/radius)))))
                segments+=1-segments%2
                x,t,r,report=layers.build(station,segments,68)
            else:
                x,t,report=envelope.build(v,f,ratio)
                r=[]
        except UNSUITABLE as exc:
            x,t,report=reduce.simplify(v,f,eps,ratio)
            report['optional_surface']=str(exc)[:100]
            r=[]
        if t.shape[1]==3:
            t,report['planar_diagonals']=condition.reconnect(x,t)
        yield label,x,t,r,report
