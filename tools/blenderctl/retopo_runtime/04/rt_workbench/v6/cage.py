"""V6 continuous-wall candidates. All coordinates are in millimetres.

Return an ordinary quad control net and genuine through-selectable loops.
Candidate gates below are finite engineering screens, not acceptance tests.
"""
from collections import Counter
import numpy as np
from ..v5 import cage as v5
from ..v4 import design,radial,rad_fit
from ..v2 import chords
from ..regrid import distance,source,intersect
from . import taper,axis_events,axis_hinges

_bind=taper._bind
def _datum(v,t):
    # Coarse native polygons with chord spacing well above the minimum
    # lattice pitch need their actual corners. Do not fit these as smooth
    # cylinders in another frame, retain the source-anchored event option.
    y,O,offset,drift=v5._datum(v,t)
    g=radial.s.regions.Partition(y,t,len(t))
    rows=radial._chains(g)
    source.need(rows,'no complete chain in mechanical frame')
    for seq,_ in rows:
        for run in rad_fit.groups(seq):
            source.need(min(len(r['loop']) for r in run)>=.65*rad_fit.count(run),
                        'coarse polygonal wall needs anchored facets')
    return y,O,offset,drift

_primary=_bind(v5.solve,reserve=taper,_datum=_datum)

def _local(v,t,events,record):
    def candidates(v,t):
        yield 'local wall corridors',axis_hinges,dict(events=events,report=record)
    control=_bind(design.control,_options=candidates)
    p,q,r,rec=control(v,t)
    source.need(r,'no regular closed ring after rewrite')
    p,q,r,rec=v5._post(v,t,p,q,r,rec)
    x=axis_hinges.relax(p,q,r)
    lines=chords.prepare(v,t,128)
    stats=design._quality(x,q,r,distance.TriangleIndex(v,t),len(v)-len(t)//2,lines)
    source.need(not intersect.audit(x,q[:,[1,2,3,1,3,0]].reshape(-1,3))['hits'],'alternate diagonal contact')
    rec['selection']=stats
    return x,q,r,rec

def _screen(v,t,lines,result):
    p,q,r,rec=result
    quality=rec['selection']
    error=0.
    for m in (q,np.roll(q,1,1)):
        tri=m[:,[0,1,2,0,2,3]].reshape(-1,3)
        ds=distance.surface(v,t,p,tri,steps=2,refine=32)
        error=max(error,ds['forward']['max_mm'],ds['reverse']['max_mm'])
    walls=[chords.check(lines,p,m[:,[0,1,2,0,2,3]].reshape(-1,3)) for m in (q,np.roll(q,1,1))]
    return dict(Q=len(q),peak=error,walls=max(i['peak_mm'] or 0 for i in walls),
                misses=sum(i['unmatched']+i['over'] for i in walls),
                rings=len(r),**{key:quality[key] for key in ('extreme','long','worst','high','pole')})

def _adopt(a,b):
    # The production master has no universal absolute face limit. A new
    # rail is allowed a priced cost, never a lost dimensional constraint.
    if b['peak']>max(.01,a['peak']+1e-7):return False
    if b['misses']>a['misses'] or b['walls']>max(.01,a['walls']+1e-7):return False
    if b['extreme']>a['extreme'] or b['long']>a['long'] or b['worst']>max(30,a['worst']+1e-6):return False
    if b['high']>max(8,a['high']) or b['rings']<a['rings']:return False
    if b['peak']<=.01<a['peak'] or b['misses']<a['misses']:return True
    if b['rings']>a['rings'] and b['Q']<=1.35*a['Q']:return True
    return b['Q']<=a['Q'] and (b['Q'],b['pole'])<(a['Q'],a['pole'])

def solve(v,t):
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    report={}
    try:
        base=_primary(v,t)
    except design.FAIL as exc:
        base=None
        report['initial_failure']=str(exc)[-550:]
    events,scan=axis_events.survey(v,t)
    report['source']=scan
    if base is not None and base[2] and base[3]['method']=='coupled profiles and tapers':
        history=base[3]['primary']['annuli']
        report.update(complete=len(history),fits=[h['iterations'][-1]['fit']['coupling'] for h in history],
                      skip='complete coaxial solver owns these walls')
    elif events:
        diagnostic=Counter()
        try:
            other=_local(v,t,events,diagnostic)
            if base is None:base=other
            else:
                lines=chords.prepare(v,t,128)
                before,after=[_screen(v,t,lines,item) for item in (base,other)]
                report.update(previous=before,candidate=after)
                if _adopt(before,after):base=other
        except design.FAIL as exc:
            report['reason']=str(exc)[-550:]
        report['corridors']=dict(diagnostic)
    else:report['skip']='no adjacent supported source wall events'
    source.need(base is not None,'no admissible master '+str(report)[-1100:])
    record=base[3]
    report['chosen']=record['method']
    record['selection']['axis6']=record['axis6']=report
    return base
