"""Original station recovery in mm. Host geometry only."""
from collections import Counter
import numpy as np
from ..v6 import axis_events as events,axis_hinges as hinges
from ..v5.reserve import _bind,_view
from ..v4 import portals,design,rewrite
from ..regrid import distance,intersect
from ..regrid.source import need
from ..v2 import chords

from ..v3 import atlas

def _support(x):
    """Weight slab error by square root of axis-intersection sensitivity. Grazing
    surfaces get a tight cap instead of division by a vanishing cosine."""
    width,n=atlas._fit(x)
    slope=min((abs(a) for a in n if abs(a)>.002),default=1.)
    return width/max(.1,slope)**.5,n

def _admit(v,rows,bound,radius):
    # Cost the two possible opposing interpolants in each local axis frame.
    ok,g,off,gap,turn,ratio=portals._admissible(v,rows,bound,radius)
    x=v[rows]
    n=np.cross(x[:,2]-x[:,0],x[:,3]-x[:,1])
    n=np.abs(n)/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-16)
    slope=np.sqrt(np.maximum(.1,np.where(n>.002,n,1.).min(1)))
    ok &= gap <= .0044*slope
    return ok,g,off,gap,turn,ratio

def _build(v,t,report):
    ev,_=events.survey(v,t)
    need(ev,'missing source events')
    sp=_bind(atlas.domains,_fit=_support)
    cross=_bind(portals._cross,_admissible=_admit)
    build=_bind(portals.plan,_cross=cross)
    build.__kwdefaults__=dict(portals.plan.__kwdefaults__,envelope=.0044,slack=.0012,merge=True,move=.00038,tight=True)
    route=_bind(hinges.plan,atlas=_view(atlas,domains=sp),portals=_view(portals,plan=build))
    log=Counter()
    rec,state=route(v,t,ev,log)
    report.update(events=dict(log),start=rec['Q'])
    p,q,r=hinges.emit(state)
    need(r,'failed to form a wall')
    bill,pending=rewrite.propose(p,q,r,cap=rec['capQ'],rounds=4 if len(q)>9000 else 8)
    p,q,r=rewrite.emit(pending)
    p=hinges.relax(p,q,r)
    from ..v3.float_guard import guard
    from ..v6 import chart_narrow
    from ..game.condition import project_corners
    unstable=design.construct.quality(p,q)[0].min(1)<=0.
    if unstable.any():
        h=np.isin(q,q[unstable]).any(1)
        h=np.isin(q,q[h]).any(1)
        p=project_corners(p,q[h],delta=.000018,radius=.00035)
    p=chart_narrow.phase(guard(p,q),q)
    return p,q,r


def _regular(p,q,rings):
    """Trace opposite edges at four-valent junctions, including stations
    spanning multiple unlabelled planar/cylindrical charts."""
    adj=[{} for _ in p]
    for f in q.tolist():
        for j,k in enumerate(f):adj[k][f[j-1]]=f[(j+1)%4]
    marked={k for group in rings for k in group}
    seen=set()
    rows=list(rings)
    for a,fan in enumerate(adj):
        if len(fan)!=4 or a in marked:continue
        for b in fan:
            if (a,b) in seen:continue
            row=[]
            origin,here=a,b
            while (origin,here) not in seen:
                seen.update(((origin,here),(here,origin)))
                row.append(origin)
                if len(adj[here])!=4 or here in marked:break
                origin,here=here,adj[here][adj[here][origin]]
            if (origin,here)!=(a,b) or len(row)<8 or len(row)!=len(set(row)):continue
            u=p[row]-p[row].mean(0)
            axis=np.linalg.eigh(u.T@u)[1]
            if np.ptp(u@axis[:,0])>.00024:continue
            z=u@axis[:,1:]
            centre=np.linalg.lstsq(np.c_[2*z,np.ones(len(z))],(z*z).sum(1),rcond=None)[0][:2]
            rad=np.linalg.norm(z-centre,axis=1)
            if np.ptp(rad)>max(.00025,.012*rad.mean()):continue
            # A disc loop lying wholly inside a plane is not a wall.
            subset=set(row)
            other=[[i for i in adj[k] if i not in subset] for k in row]
            if any(len(e)!=2 for e in other):continue
            side=(p[np.asarray(other,int)]-p[row,None])@axis[:,0]
            if not (np.min(side,1)<-.0002).all() or not (np.max(side,1)>.0002).all():continue
            rows.append(row)
            marked.update(row)
            break
    return rows

def _screen(v,t,p,q,r):
    # Keep the two diagonals separate. Do not certify a continuous bound
    # from the finite surface and source-normal checks in this selector.
    lines=chords.prepare(v,t,128)
    stat=design._quality(p,q,r,distance.TriangleIndex(v,t),len(v)-len(t)//2,lines)
    need(not stat['outside'],'centre error')
    need(not any(a['over'] or a['unmatched'] for a in stat['walls']),'opposing wall error')
    other=q[:,[1,2,3,1,3,0]].reshape(-1,3)
    need(not intersect.audit(p,other)['hits'],'alternate diagonal contact')
    peaks=[]
    for tri in (q[:,[0,1,2,0,2,3]].reshape(-1,3),other):
        d=distance.surface(v,t,p,tri,steps=2,refine=48)
        peaks.extend(float(d[k]['max_mm']) for k in ('forward','reverse'))
    need(max(peaks)<=.01,'surface out of envelope')
    stat['sampled_peak_mm']=max(peaks)
    return stat

def improve(v,t,p,q,rings,plan):
    if plan.get('method')!='local wall corridors' or not rings:return p,q,rings,plan
    report=dict(previous=rewrite.summary(p,q),old_rings=len(rings))
    result=dict(plan,rings7=report)
    try:
        x,f,r=_build(np.asarray(v,float),np.asarray(t,int),report)
        need(len(r)>=len(rings),'lost wall station')
        need(len(f)<=2*len(q),'local support exceeds growth budget')
        r=_regular(x,f,r)
        report.update(proposed=rewrite.summary(x,f),rings=len(r))
        stats=_screen(v,t,x,f,r)
        report['retained']=True
        result.update(selection=stats,Q=len(f),V=len(x),T=len(f)*2)
        return x,f,r,result
    except design.FAIL as exc:
        report.update(retained=False,reason=str(exc)[:190])
        return p,q,rings,result
