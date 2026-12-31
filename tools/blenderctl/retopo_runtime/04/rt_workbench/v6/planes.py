"""Geometry-only planar optimization, in millimetres."""
import numpy as np
from ..v4 import design,rewrite
from ..regrid import source,distance
from ..v2 import chords
from . import plane_graph,plane_cut

def improve(v,t,p,q,rings,plan):
    if len(q)>9000:return p,q,rings,plan
    start=rewrite.summary(p,q)
    log=dict(before=start)
    try:
        _,_,quote=plane_cut.route(p,q,rings,22,start["pole"],quote=True)
        log["cut_quote"]=quote
        x,f,r,steps=plane_graph.condense(p,q,rings,(quote or {}).get("reserve",0))
        x,f,cut=plane_cut.route(x,f,r,len(q)-len(f),start["pole"])
        log.update(charts=steps,closed_cut=cut)
        after=rewrite.summary(x,f)
        log.update(after=after)
        if (after['Q']>=start['Q'] and after['long']>=start['long']) or any(after[k]>start[k] for k in ('high','pole','extreme','long','worst')):
            return p,q,rings,dict(plan,planes=log)
        lines=chords.prepare(v,t,min(4096,len(t))) if r else []
        stats=design._quality(x,f,r,distance.TriangleIndex(v,t),len(p)-len(q),lines)
        source.need(stats['outside']<=plan.get('selection',{}).get('outside',0),'surface excess')
        source.need(not any(y['over'] or y['unmatched'] for y in stats.get('walls',[])),'wall excess')
        log['retained']=True
        return x,f,r,dict(plan,V=len(x),Q=len(f),T=2*len(f),selection=stats,planes=log)
    except design.FAIL as e:log['rejected']=str(e)[:160]
    return p,q,rings,dict(plan,planes=log)
