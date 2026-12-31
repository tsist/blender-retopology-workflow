"""Topology, placement and hard interval constraints. NumPy only.

A bid failing any constraint is excluded from the feasible set. If it is
empty the returned study geometry remains explicitly ineligible. No hidden
geometry is retained or drawn. Re-test after the final float32 conversion.
"""
import numpy as np
from ..v5 import reduce5 as rd,reduce5_bid as bid
from ..v6 import gameplay as old
from ..regrid import intersect,source
from ..game import glb
from . import intervals
from .intervals import Sections,quality
_FAIL=old._FAILURE

def wall_prices(s,v,f,base,tier):
    # A local motion normal to a surface gives a projected measurement
    # change amplified by 1/cos. Adjacent gap constraints share the budget.
    i,z,j,w,c,g=intervals.crosscuts(v,f,s.lines)
    useful=s.use[i]
    prices=np.full(len(v),base)
    radius=np.clip(abs(c)*.0041,.00055,.0041)
    # A feature may touch the centre of a large plane. Charge its nearby
    # vertices, not the full triangulated face of a remote parallel wall.
    rr,cc=np.where(useful[:,None]&(w>.13))
    np.minimum.at(prices,f[j[rr],cc],radius[rr])
    return prices

def ranked(v,f,i,fields,cap,previous,master,s,m,initial):
    hard,delicate=rd._guards(v,f,i,fields)
    orig=old._keys(v[hard])
    split0=len(glb._split(*previous)[0]) if previous is not None else None
    before=len(previous[1]) if previous is not None else len(f)
    cap=min(int(cap)//2*2,before)
    history=[]
    rows=[]
    def offer(tag,a,b,plan,trusted=False):
        rec=dict(solver=tag,V=len(a),T=len(b))
        history.append(rec)
        try:
            source.need(len(b)<=before,'triangle growth')
            if not trusted:
                lock=np.isin(old._keys(a),orig)
                a,cast=rd.stabilize(a,b,lock)
                source.need(np.isin(orig,old._keys(a)).all(),'lost hard corner')
                source.need(not intersect.audit(a,b)['hits'],'contact before export')
                glb.inspect(glb.encode(a,b,{}),a,b,{})
                rec['surface_mm']=rd._check(v,f,a,b,i)
            split=len(glb._split(a,b)[0])
            rec['split']=split
            source.need(split0 is None or split<=split0,'split growth')
            x=rd._meter_xyz(a)
            z=s.evaluate(x,b)
            z2=m.evaluate(x,b) if m else None
            rec.update(source=z,master=z2,cost=len(b)<=cap)
            good=z['feasible'] and (z2 is None or z2['feasible'])
            rec['eligible']=bool(good and rec['cost'])
            score=quality(z)
            if m:score=tuple(np.add(score,quality(z2)))
            # Only an eligible mesh is a solution. All other contenders are
            # strictly separated diagnostics, including precise over-budget.
            rec['dimensions_ok']=bool(good)
            rank=(not rec['eligible'],not rec['cost'],max(0,len(b)-cap),score[0],score[1],score[3],split)
            rows.append((rank,a,b,plan,rec))
            return rec
        except _FAIL as exc:
            rec['rejected']=str(exc)[:160]
    def top():return min(rows,key=lambda row:row[0])
    def result():
        _,a,b,plan,best=top()
        return a,b,dict(plan,constraints=dict(eligible=best['eligible'],winner=best['solver'],
             diagnostic_only=not best['eligible'],candidates=history),capT=cap,budget_met=bool(len(b)<=cap))
    a,b,plan=initial
    row=offer('geometric',a,b,plan,True)
    if row and (row['eligible'] or len(f)<=cap or row['source']['feasible'] and m is None):return result()
    # A fresh budget for every vertex before any edge can disappear.
    target=(len(f)-cap+1)//2
    tol=(.018,.05,.138)[i]
    prices=wall_prices(s,v,f,tol,i)
    prices[delicate]=np.minimum(prices[delicate],.00165)
    try:
        x,t,owner,live,waves=bid._collapse(v,f,hard,tol,target,prices,.003)
        plan2=dict(solver='intervals',plan=dict(method='oriented interval limits',contractions=sum(waves),
            capT=cap,source_T=len(f),V=len(x),T=len(t),limited=int((prices<tol).sum())))
        if len(t)<before and len(t)<len(f):
            alt=offer('intervals',x,t,plan2)
            if alt and alt['eligible']:return result()
        # Reopen sensitive witnesses and spend the saved tolerance elsewhere.
        if len(t)>cap and rows:
            z=top()
            use=z[-1]['source']
            if use['failed_lines'] and len(v)<=14000 and use['failed_lines']<.36*use['usable']:
                _,_,_,_,affected=s.evaluate(rd._meter_xyz(z[1]),z[2],True)
                reduced=np.minimum(tol,prices*9.)
                reduced[affected]=prices[affected]
                y,h,_,_,seq=bid._collapse(v,f,hard,tol,target,reduced,.004)
                if len(h)<before and len(h)<=cap:
                    alt=offer('reallocated',y,h,dict(solver='reallocated',plan=dict(affected=len(affected),waves=seq)))
                    if alt and alt['eligible']:return result()
    except _FAIL as exc:history.append(dict(solver='witness',rejected=str(exc)[:160]))
    if not rows:
        return a,b,dict(plan,constraints=dict(eligible=False,diagnostic_only=True,candidates=history))
    # Deficit from the previous real export: retain the best protected
    # graph as a seed, never substitute it unchanged for a cheaper LOD.
    if previous is not None and len(v)<=14000:
        prev,ft=previous
        try:
            freeze=np.isin(old._keys(prev),orig)
            z0=s.evaluate(rd._meter_xyz(prev),ft)
            # Projected gradient cost is evaluated at the current support,
            # not inherited from an adjacent coarser tier.
            probe=Sections(prev,ft,lines=s.lines)
            radius=wall_prices(probe,prev,ft,tol,i)
            x,h,_,_,waves=bid._collapse(prev,ft,freeze,tol,(len(ft)-cap+1)//2,radius,.003)
            if len(h)<len(ft):
                row=offer('supported',x,h,dict(solver='supported',plan=dict(waves=waves,prior_failed=z0['failed_lines'])))
                if row and row['eligible']:return result()
        except _FAIL as exc:history.append(dict(solver='supported',rejected=str(exc)[:160]))
    _,x,t,chosen,log=top()
    try:
        pins=np.isin(old._keys(x),orig)
        y,info=intervals.project(s,x,t,pins,(.0045,.012,.028)[i],m)
        if not np.array_equal(y,x):
            rec=offer('projection',y,t,dict(chosen,projection=info))
            if rec and not rec['eligible']:
                # An ineligible diagnostic must not introduce new large errors
                # merely to reduce the count of small violations.
                for z in ('source','master'):
                    if rec[z] and quality(rec[z])[3]>max(.01,1.02*quality(log[z])[3]):
                        rows.pop();rec['rejected']='worse peak';break
    except _FAIL as exc:history.append(dict(solver='projection',rejected=str(exc)[:160]))
    # When the feasible intersection is empty keep a distinct full-precision
    # diagnostic if one exists. A cost miss cannot become an accepted tier.
    if not top()[-1]['eligible']:
        exact=[row for row in rows if row[-1]['dimensions_ok']]
        if exact:
            rows[:]=exact
    return result()

def solve(v,t,i,fields,cap,previous=None,master=None,initial=None,sections=None):
    s,m=sections or (Sections(v,t),Sections(*master) if master is not None else None)
    if initial is None:initial=old.solve(v,t,i,fields,cap,previous,master)
    return ranked(v,t,i,fields,cap,previous,master,s,m,initial)
