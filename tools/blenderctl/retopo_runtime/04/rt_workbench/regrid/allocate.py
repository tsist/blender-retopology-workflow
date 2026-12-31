"""Allocate the actual residual budget over compatible planar layouts."""
import numpy as np
from .paving import refine,_shape
from .source import need


def relax(xy,q,boundary):
    """Search incident polygons together, keeping all shared edges and fan orientation."""
    xy=xy.copy()
    def loss(polygons):
        turn,ratio=_shape(polygons)
        fee=(np.maximum(.1-turn,0.)**2*15000+1./np.maximum(turn,.01)
             +ratio*.14+np.maximum(ratio-18,0.)**2*.5)
        return np.where(turn>0,fee,1.e10).sum(axis=-1)
    t=np.arange(20)*np.pi/10
    dirs=np.vstack((np.zeros((1,2)),np.array([np.cos(t),np.sin(t)]).T))
    rings=[]
    for i in range(boundary,len(xy)):
        cells=q[np.any(q==i,axis=1)]
        mask=cells==i
        c=np.unique(cells)
        d=np.linalg.norm(xy[c[c!=i]]-xy[i],axis=1)
        rings.append((i,cells,mask,d.min()))
    for scale in (.28,.18,.12,.08,.055,.03,.02,.01):
        for i,cells,mask,pitch in rings:
            offsets=dirs*(pitch*scale)
            variants=xy[cells][None]+offsets[:,None,None,:]*mask[None,:,:,None]
            scores=loss(variants)
            xy[i]+=offsets[scores.argmin()]
    return xy


def bids(g,planes,capacity,improve=True):
    offers={}
    report=[]
    for i,(p,q) in planes.items():
        n=g.normal[i]
        y=np.eye(3)[np.argmin(abs(n))]
        x=np.cross(y,n)
        x/=np.linalg.norm(x)
        axes=np.stack([x,np.cross(n,x)],axis=1)
        org=p[0]
        raw=(p-org)@axes
        b=sum(map(len,g.loops(i)))
        turn,ratio=_shape(raw[q])
        need(turn.min()>0,'invalid starting plane')
        options=[0]
        if improve and ratio.max()>45 and len(q)>4:
            options.extend(range(8,min(capacity,28)+1,4))
        offers[i]=[]
        for allowance in options:
            xy,cells=refine(raw,q,allowance)
            debit=len(cells)-len(q)
            if debit and any(bid[0]==debit for bid in offers[i]):continue
            if improve and len(xy)>b and (turn.min()<.053 or debit):
                xy=relax(xy,cells,b)
            sine,r=_shape(xy[cells])
            if sine.min()<=.0001:continue
            score=np.sum(np.maximum(0,r/20-1)**2+np.maximum(0,.055-sine)**2*12000)
            score+=np.maximum(r.max()-60,0.)*1.05 + debit*3.05
            pts=org+xy@axes.T
            pts[:b]=p[:b]
            offers[i].append((debit,float(score),pts,cells))
        need(offers[i], 'infeasible plane')
    # Multiple-choice knapsack. Each selected region contributes real quads, never estimates.
    states={0:(0.,[])}
    for i,group in offers.items():
        future={}
        for cost,(value,chosen) in states.items():
            for j,(charge,penalty,*_) in enumerate(group):
                due=cost+charge
                if due<=capacity and (due not in future or value+penalty<future[due][0]):
                    future[due]=value+penalty,chosen+[j]
        states=future
    need(states,'no compatible plane budget')
    winner=min(states,key=lambda x:(states[x][0],x))
    for (i,group),j in zip(offers.items(),states[winner][1]):
        if len(group)>1:
            report.append(dict(region=i,extra=[o[0] for o in group],cost=[round(o[1],3) for o in group],pick=j))
        g.reserve([i],*group[j][2:],'plane')
    g.logs['allocation']=dict(remaining=capacity,extra=winner,offers=report)
