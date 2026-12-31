"""Competing runtime topologies. Closed indexed triangles, in millimetres.

Only the previous *actual* level can price the next tier. The output is a
candidate, never a production certificate. Fixed functional dimensions,
screen-space behaviour and edited meshes have independent downstream tests.
"""
import numpy as np
from . import rails, runtime_envelope as envelope
from ..v5 import reduce5 as rd, reduce5_bid as bid, features
from ..v4.frame import basis
from ..game import glb
from ..regrid import source, intersect, distance

_FAILURE=(ValueError,RuntimeError,IndexError,ArithmeticError,KeyError,
          StopIteration,np.linalg.LinAlgError)

def _keys(p):
    return np.ascontiguousarray(p,dtype='<f4').view('V12').ravel()

def _next(v,t,previous,pins,level,cap):
    """Use the previous physical tier as an alternative graph.

    Insert no new points. Preserve both input pins and the newly exposed
    corners of the previous tier. Use the original surface for final pricing.
    """
    p,f=previous
    hard=features.describe(p,f)[0]['protected']
    hard|=np.isin(_keys(p),_keys(v[pins]))
    tol=(.009,.029,.074)[level]
    waves=rd.disks._batches(p,f,hard,tol,False)
    n=min(sum(map(len,waves)),(len(f)-cap+1)//2)
    source.need(n>0,'no removable previous-tier disks')
    a,b=rd.disks._apply(p,f,waves,n,[],None,None)
    return a,b,dict(method='previous-tier PL disk',source_T=len(f),disks=n,max_quote_mm=tol)

def solve(v,t,level,fields,cap,previous=None,master=None):
    source.need(level in (0,1,2),'unknown LOD')
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    chi=len(v)-len(t)//2
    cap=int(cap)//2*2
    if level==0:
        cap=min(cap,2*(4*len(v)//5-chi),2*(2*len(t)//5))
    if previous is not None:
        previous=(np.asarray(previous[0],float),np.asarray(previous[1],int))
        cap=min(cap,len(previous[1])*3//8*2)
    source.need(cap>0,'nonpositive runtime budget')
    opts=dict(fields,capT=cap)
    pins,_=rd._guards(v,t,level,opts)
    if pins.any():opts['protected']=pins
    required=_keys(v[pins])
    before=len(previous[1]) if previous is not None else len(t)
    split_before=len(glb._split(*previous)[0]) if previous is not None else None
    bids=[]
    history=[]
    tracker=None

    def offer(tag,call):
        nonlocal tracker
        info=dict(solver=tag)
        history.append(info)
        try:
            a,b,plan=call()
            a=np.asarray(a,'f').astype(float)
            b=np.asarray(b,'i')
            info.update(T=len(b),V=len(a))
            source.need(len(b)<=before,'triangle regrowth')
            source.need(len(a)-len(b)//2==chi,'changed Euler characteristic')
            source.need(len(b)<before or tag in ('hold','source'),'no reduction')
            note={}
            try:
                audit=glb.inspect(glb.encode(a,b,{}),a,b,{})
            except ValueError:
                a,note=rd.stabilize(a,b,np.isin(_keys(a),required))
                audit=glb.inspect(glb.encode(a,b,{}),a,b,{})
            source.need(np.isin(required,_keys(a)).all(),'lost protected point')
            info.update(split=audit['runtime_V'])
            if split_before is not None:
                source.need(info['split']<=split_before,'split vertex regrowth')
            source.need(source.shell(a,b)['chi']==chi,'changed topology')
            source.need(not intersect.audit(a,b)['hits'],'surface contact')
            # reduce5 has already inspected the same metre-encoded samples.
            peak=plan.get('shortlist_mm') if tag=='stratified' and not note else None
            if peak is None:peak=rd._check(v,t,a,b,level)
            info['surface_mm']=peak
            master_mm=None
            if master is not None:
                if tracker is None:tracker=distance.TriangleIndex(*master)
                y=rd._meter_xyz(a)
                nodes=y[::1+len(y)//2048]
                centres=y[b[::1+len(b)//2048]].mean(1)
                master_mm=float(tracker.nearest(np.vstack((nodes,centres)))[0].max())
                info['master_probe_mm']=master_mm
            fits=len(b)<=cap
            plan=dict(plan,T=len(b),V=len(a),capT=cap,budget_met=fits)
            # Keep a non-viable quote as a diagnostic only. Inside a budget
            # prefer the smaller sampled error, then fewer split vertices.
            metric=max(peak,master_mm or 0.)
            rank=(not fits,max(0,len(b)-cap),metric,peak,info['split'])
            bids.append((rank,a,b,dict(solver=tag,capT=cap,previousT=before,
                budget_met=fits,plan=plan,repair=note,prior=history)))
            return info
        except _FAILURE as exc:
            info['rejected']=str(exc)[:200]
            return None

    def best():return min(bids,key=lambda x:x[0])[1:]
    def fits():return any(not row[0][0] for row in bids)

    arc=offer('rails',lambda:rails.solve(v,t,level,opts,previous))
    if arc and fits() and bids[0][3]['plan'].get('has_contacts'):
        # Only a long bearing rail justifies the topology-specific precedence.
        # Compact bosses can have an identical pair of open shoulders.
        span=np.sort(np.ptp(v@basis(v,t),axis=0))
        if span[-1]>=3*span[-2]:return best()
    work=[]
    def common():
        a,b,mask,origin,plan=envelope.price(v,t,level,opts)
        work.append((a,b,mask,origin,plan))
        return a,b,plan
    raw=offer('support',common)
    if raw is None and work and 'contact' in history[-1].get('rejected',''):
        # Resolve the original preimage of a collision, not just the two
        # already-collapsed vertices. Reprice the whole level with local pins.
        def recover():
            a,b,_,origin,_=work[0]
            pairs=intersect.audit(a,b)['pairs'] or intersect.audit(rd._meter_xyz(a),b)['pairs']
            source.need(bool(pairs),'no reproducible contact')
            stop=np.isin(origin,b[np.asarray(pairs)])
            x,y,mask,owner,plan=envelope.price(v,t,level,opts,stop)
            plan['contact_pins']=int(stop.sum())
            work[0]=(x,y,mask,owner,plan)
            return x,y,plan
        raw=offer('separation',recover)
    if raw and raw['T']<=cap and raw['surface_mm']<=.003:
        return best()
    if level==0 and raw and raw['surface_mm']>.005 and len(v)<=7200:
        def sections():
            x,y,_,_,plan=envelope.price(v,t,level,opts,sections=True)
            source.need(len(y)<=cap,'section quote misses target')
            return x,y,plan
        offer('stations',sections)
    if raw and raw['surface_mm']>.01 and len(v)<=7200:
        def adjusted():
            a,b,mask,_,plan=work[0]
            x,record=envelope.balance(v,t,a,b,mask,master)
            return x,b,dict(plan,balance=record)
        offer('balance',adjusted)
    if not fits() or (level==0 and raw and raw['surface_mm']>.008):
        offer('stratified',lambda:bid.solve(v,t,level,opts))
    if not fits() and previous is not None:
        offer('progressive',lambda:_next(v,t,previous,pins,level,cap))
    if not bids:
        if previous is not None:
            offer('hold',lambda:(*previous,dict(method='held actual tier, reduction failed')))
        else:
            offer('source',lambda:(v,t,dict(method='unreduced diagnostic')))
    source.need(bool(bids),'no stable runtime tier '+str(history)[:700])
    return best()
