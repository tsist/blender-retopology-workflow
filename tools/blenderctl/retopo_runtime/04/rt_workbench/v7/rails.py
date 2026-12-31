"""Runtime rails. Working coordinates are mm, and no file is consulted.

Use the current control sheet's planar triangulation as one possible seed.
Re-tessellate opposed axial boundaries as a unit rather than decimating
each visible arc in isolation. The independent caller still verifies
dimensions, exports, intersections, split costs and budget.
"""
import numpy as np
from ..v5 import arc5 as a,features
from ..v6 import rails as legacy
from ..v4 import levels,radial
from ..regrid.source import need
from . import rail_axis as axis

def _returns(x,f,frame):
    """Narrow projections amplify a small shift at a curved return.
    Lock its transverse stations at the principal support plane."""
    protected=np.zeros(len(x),bool)
    support=x@frame
    span=np.ptp(support,axis=0)
    low=support[:,2].min()
    for row in a.regions.Partition(x,f,len(f)).arcs.values():
        p=x[row]
        if len(row)<=4 or np.ptp(support[row,0])<.5*span[0]:continue
        if np.max(abs(support[row,2]-low))>.0002:continue
        transverse=abs(a.norm(p[2:]-p[:-2])@frame[:,0])<.5
        protected[np.asarray(row)[1:-1][transverse]]=True
    return protected

def solve(v,t,level,opts,previous=None):
    need(level in (0,1,2),'invalid tier')
    master=opts.get('master')
    v=np.asarray(v,float);t=np.asarray(t,int)
    x,f=(v,t) if master is None else master
    x=np.asarray(x,float);f=np.asarray(f,int)
    need(len(x)<=15000,'large solid')
    frame=a.basis(v,t)
    local=np.eye(3) if abs(frame[2,2])>.9999999999 else frame
    g,pins=a._plan_inputs(v@local,t,opts)
    chains=radial._chains(g)
    need(chains,'no stepped axial body')
    hard=features.describe(x,f)[0]['protected']
    hard|=legacy._match(x,(v,np.flatnonzero(pins)))
    protected=_returns(x,f,frame)
    hard|=protected
    x=x@local
    for seq,_ in chains:
        ctr=np.mean([s['center'] for s in seq],axis=0)
        for bank in axis._masters(x,seq,ctr):hard[bank['loop']]=True
    # This is a displacement bound against the seed triangulation only.
    # Do not treat it as the available wall thickness tolerance.
    radius=(.013,.014,.016)[level]
    waves=levels._batches(x,f,hard,radius,False)
    n=sum(map(len,waves))
    x,f=levels._apply(x,f,waves,n,[],None,None)
    bill=[]
    for seq,_ in chains:
        x,f=axis.rings(g,x,f,seq,bill)
    p,f=a.tiers._compact(x@local.T,f)
    need(a.source.shell(p,f)['chi']==len(v)-len(t)//2,'changed topology')
    need(not a.intersect.audit(p,f)['hits'],'wall contact')
    cap=int(opts['capT'])
    return p,f,dict(T=len(f),V=len(p),capT=cap,disks=n,rings=bill,
                    method='stationary lands and native bore',has_contacts=True,
                    support_stations=int(protected.sum()),cap_delta_T=len(f)-cap,
                    previous_T=None if previous is None else len(previous[1]))
