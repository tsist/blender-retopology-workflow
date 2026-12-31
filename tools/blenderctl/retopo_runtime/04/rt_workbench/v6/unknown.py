"""General mechanical control surface improvement in mm.

No names, fixture masks or test dimensions enter the solver. A failure
keeps the incumbent unmodified; no render surface is used as a cage.
"""

import numpy as np
from ..v3 import float_guard
from ..v4 import design,rewrite
from ..regrid import distance,intersect,source
from . import chart_energy,chart_stars,chart_strips,chart_narrow

from .chart_narrow import build as _fresh

def _publish(v,t,p,q,before,log,record,recovered):
    stat=rewrite.summary(p,q)
    if not recovered:
        for k in ('pole','square','high','extreme','long'):
            source.need(stat[k]<=before[k],'shape or cost regression '+k)
        source.need(stat['Q']<=before['Q']*115//100,'master cost ceiling')
        source.need(stat['worst']<=max(15.,before['worst']+1.e-6),'aspect regression')
        source.need(any(stat[k]<before[k] for k in ('Q','pole','extreme','long')) or
                    stat['worst']<before['worst']*.99,'no gain')
    src=distance.TriangleIndex(v,t)
    stats=design._quality(p,q,[],src,len(v)-len(t)//2,[])
    source.need(not stats['outside'],'centre beyond reserve')
    q1=q[:,[1,2,3,1,3,0]].reshape(-1,3)
    source.need(not intersect.audit(p,q1)['hits'],'alternate diagonal contact')
    return p,q,[],dict(record,method=record.get('method','graph')+' + coupled stars',
                       Q=len(q),V=len(p),T=2*len(q),selection=stats,
                       chart_update=dict(original=before,algorithm=log,recovery=recovered))

def improve(v,t,baseline):
    v,t=np.asarray(v,float),np.asarray(t,int)
    if len(t)>24000 or (baseline is not None and (baseline[2] or len(baseline[1])>30000)):return None
    try:
        p,q,r,plan=_fresh(v,t) if baseline is None else baseline
        before=rewrite.summary(p,q)
        if baseline is not None and (not before['long'] and not before['extreme']):return None
        x,f,stars=chart_stars.retire(p,q)
        x,elastic=chart_energy.relax(x,f,9 if len(f)<10000 else 5)
        info=dict(stars=stars,elastic=elastic)
        if baseline is None:
            x=chart_narrow.phase(float_guard.guard(x,f),f)
        elif before['long']>10 and len(f)<15000 and rewrite.summary(x,f)['long']>10:
            u,g,strip=chart_strips.quote(x,f,len(q)*115//100-len(f))
            if len(g)>len(f):
                try:
                    return _publish(v,t,u,g,before,dict(info,strip=strip),plan,False)
                except design.FAIL as e:info['strip_skipped']=str(e)[:110]
        return _publish(v,t,x,f,before,info,plan,baseline is None)
    except design.FAIL:
        return None
