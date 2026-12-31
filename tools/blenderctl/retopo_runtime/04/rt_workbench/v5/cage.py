"""Master control, independent of rendering resolution. Positions in millimetres."""
import numpy as np
from ..regrid import source, distance
from ..v2 import chords
from ..v4 import design, rewrite
from . import cage_patch,reserve

def _compact(p,q,rings):
    selected,remap=np.unique(q,return_inverse=True)
    return p[selected],remap.reshape(-1,4),[np.searchsorted(selected,r).tolist() for r in rings]

def _post(v,t,p,q,rings,record):
    before=rewrite.summary(p,q)
    package=dict(start=before,rounds=[])
    record['master_surgery']=package
    if len(q)>9000:
        package['skipped']='outside bounded elastic search'
        return p,q,rings,record
    for trial in ['patch']:
        try:
            x,f,log=cage_patch.improve(p,q,rings)
            if not log:continue
            x,f,loops=_compact(x,f,rings)
            after=rewrite.summary(x,f)
            entry=dict(method=trial,log=log,after=after)
            package['rounds'].append(entry)
            if (after['extreme']>before['extreme'] or after['long']>before['long'] or
                after['worst']>before['worst']+1.e-6 or after['high']>max(8,before['high'])):continue
            lines=chords.prepare(v,t,design.PARAMETERS['normal_samples_per_distribution']) if loops else []
            stats=design._quality(x,f,loops,distance.TriangleIndex(v,t),len(v)-len(t)//2,lines)
            if stats['outside']>record.get('selection',{}).get('outside',0):continue
            package['initial']=dict(Q=len(q),V=len(p),T=2*len(q))
            record.update(Q=len(f),V=len(x),T=2*len(f),selection=stats)
            entry['retained']=True
            return x,f,loops,record
        except design.FAIL as exc:
            package['rejected']=str(exc)[:250]
    return p,q,rings,record

def _datum(v,t):
    """Recover a consistent axial station under arbitrary rigid placement.

    Quantize the inferred station *once* per cluster before a profile is
    used in shared interfaces. Repeated identical float32 coordinates can
    then be averaged exactly using binary64 even on long apertures.
    """
    from ..v4 import frame
    O=frame.basis(v,t)
    y=v@O
    from ..regrid import features
    source.need(len(features.circles(y,t))>=4,'no axial sections')
    offset=np.array([0.,0.,y[:,2].min()])
    y-=offset
    for k in range(3):
        a=np.argsort(y[:,k])
        for cluster in np.split(a,np.flatnonzero(np.diff(y[a,k])>.000035)+1):
            if len(cluster)>1 and np.ptp(y[cluster,k])<.00005:
                y[cluster,k]=np.median(y[cluster,k])
    offset[2]+=y[:,2].min()
    y[:,2]-=y[:,2].min()
    y=y.astype('f').astype(float)
    drift=np.linalg.norm(y+offset-v@O,axis=1).max()
    source.need(drift<.00006,'datum drift')
    return y,O,offset,float(drift)

def solve(v,t):
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    from ..regrid import features
    if len(features.circles(v,t))<4:
        try:
            y,O,offset,drift=_datum(v,t)
            p,q,rings,rec=reserve.control(y,t)
            source.need(rings,'no axial support in mechanical frame')
            p,q,rings,rec=_post(y,t,p,q,rings,rec)
            p=((p+offset)@O.T).astype('f').astype(float)
            lines=chords.prepare(v,t,min(4096,len(t)))
            stats=design._quality(p,q,rings,distance.TriangleIndex(v,t),len(v)-len(t)//2,lines)
            source.need(not stats['outside'],'frame drift exceeds target')
            rec.update(selection=stats,master_frame=dict(basis=O.tolist(),offset=offset.tolist(),drift=drift))
            return p,q,rings,rec
        except design.FAIL:
            pass
    p,q,rings,rec=reserve.control(v,t)
    return _post(v,t,p,q,rings,rec)
