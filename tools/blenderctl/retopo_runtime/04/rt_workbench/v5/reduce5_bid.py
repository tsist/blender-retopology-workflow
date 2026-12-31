"""Competing low-displacement simplifier. Each wave bids only for the current fractional error band."""
import numpy as np
def recess(v,t):
    """Cast axis rays from face centroids. Classify by hit orientation.

    first: a facing partner lies in front of the probe on the exterior.
    nested: two other outward faces lie on the same line behind the probe.
    """
    p=v[t]
    n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    c=p.mean(1)
    n/=np.linalg.norm(n,axis=1)[:,None]
    flags=np.zeros((len(t),2),bool)
    for i in range(3):
        a=(i+1)%3;b=(i+2)%3
        # Every face whose normal supports the axis can be intersected.
        tar=np.flatnonzero(abs(n[:,i])>1.e-8)
        probes=np.flatnonzero(abs(n[:,i])>=.54)
        probes=probes[np.argsort(c[probes,a],kind='stable')]
        if not len(probes) or not len(tar):continue
        x,y=p[:,:,a],p[:,:,b]
        left=x.min(1)
        right=x.max(1)
        lo=y.min(1)
        hi=y.max(1)
        for off in range(0,len(probes),96):
            ids=probes[off:off+96]
            cx=c[ids,a,None];cy=c[ids,b,None]
            k=tar[(left[tar]<=cx[-1,0])&(right[tar]>=cx[0,0])]
            ii,jj=np.where((left[k]<=cx)&(right[k]>=cx)&(lo[k]<=cy)&(hi[k]>=cy))
            u=ids[ii];r=k[jj]
            # Back-facing triangle behind or facing triangle ahead, excluding self.
            use=(u!=r)&(n[u,i]*n[r,i]<0)
            u=u[use];r=r[use]
            dx=x[r]-c[u,a,None]
            dy=y[r]-c[u,b,None]
            areas=dx*np.roll(dy,-1,1)-dy*np.roll(dx,-1,1)
            hits=(areas.min(1)>=-1.e-12)|(areas.max(1)<=1.e-12)
            u=u[hits];r=r[hits]
            d=(n[r]*(p[r,0]-c[u])).sum(1)/n[r,i]*np.sign(n[u,i])
            flags[u[d>1.e-7],0]=True
            counts=np.bincount(u[d<-1.e-7],minlength=len(t))
            flags[ids[counts[ids]>1],1]=True
    protected=np.zeros((len(v),2),bool)
    for i in range(2):protected[t[flags[:,i]],i]=True
    return protected.T



def scheduled(v,t,level,fields,cap,rd):
    hard,inside=rd._guards(v,t,level,fields)
    hollow,multi=recess(v,t)
    tol=(.03,.09,.24)[level]*.68
    # Tangency sensitivity on small objects, largest extent is optimistic.
    screen=np.sort(np.ptp(v,axis=0))[-2]*.40/(1200,400,150)[level]
    target=(len(t)-cap+1)//2
    # Relative pressure gradually encourages nested exterior walls to survive.
    local=np.full(len(v),tol)
    local[multi]*=.77
    local[hollow]*=.56
    local[inside]=np.minimum(local[inside],.0025)
    return hard,hollow,multi,inside,local,tol,target,screen

from . import reduce5 as rd
from .reduce5 import _rank,quadric,float_guard

def _collapse(v,t,lock,tol,goal,local=None,screen=.01):
    """Contract disjoint stars. Keep source ownership all the way to GLB checks."""
    shift=v.mean(0)
    local=np.full(len(v),tol) if local is None else local.copy()
    p=v-shift
    f=t.copy()
    e,n,l,r=quadric._adjacency(p,f)
    crease,rank=quadric._features(p,e,n,l,r)
    Q=quadric._quadrics(p,f,n)
    identity=np.arange(len(v))
    origin=identity.copy()
    history=[]
    reject=set()
    bands=np.unique(np.minimum(tol,[.0002,.0008,.0019,.0036,.0065,screen,tol]))
    step=0
    for wave in range(90):
        if goal<=0:break
        if wave:e,n,l,r=quadric._adjacency(p,f)
        choices,where,score=_rank(p,e,Q,crease,rank,lock,tol,np.minimum(local,bands[step]))
        if len(choices)<min(goal, max(4,len(f)//400)) and step+1<len(bands):
            step+=1
            continue
        if not len(choices):break
        links=[set() for _ in p]
        stars=[set() for _ in p]
        for a,b in e.tolist():
            links[a].add(b);links[b].add(a)
        for i,(a,b,c) in enumerate(f.tolist()):
            stars[a].add(i);stars[b].add(i);stars[c].add(i)
        active=[]
        busy=set()
        for i,(a,b) in enumerate(choices.tolist()):
            if a in busy or b in busy or (a,b) in reject:continue
            ring=links[a]&links[b]
            if len(ring)!=2 or any(len(links[k])<=3 for k in ring):continue
            active.append(i)
            busy.update(links[a],links[b])
        if not active:
            if step+1==len(bands):break
            step+=1
            continue
        selected=choices[active]
        pos=where[active]
        slots=[]; owners=[]
        for i,(a,b) in enumerate(selected.tolist()):
            rows=stars[a]^stars[b]
            slots.extend(rows); owners.extend([i]*len(rows))
        trial=p.copy()
        trial[selected[:,0]]=trial[selected[:,1]]=pos
        xyz=trial[f[slots]]+shift
        # Compare the actual post-Blender and second-quantized face normals.
        host=xyz.astype('f').astype(float)
        dots,after=float_guard._score(host)
        unstable=((after*n[slots]).sum(1)<.62)|(dots<=.99902)
        ok=np.ones(len(active),bool)
        ok[np.asarray(owners)[unstable]]=False
        reject.update(map(tuple,selected[~ok].tolist()))
        use=np.flatnonzero(ok)[:goal]
        if not len(use):
            if step+1<len(bands):step+=1
            elif wave>=8:break
            continue
        a,b=selected[use].T
        p[a]=pos[use]
        rank[a]=np.maximum(rank[a],rank[b])
        local[a]=np.minimum(local[a],local[b])
        Q[a]+=Q[b]
        remap=identity.copy()
        remap[b]=a
        f=remap[f]
        f=f[(f!=np.roll(f,1,1)).all(1)]
        origin=remap[origin]
        crease=np.sort(remap[crease],1)
        crease=crease[crease[:,0]!=crease[:,1]]
        history.append(len(a))
        goal-=len(a)
    live,reindex=np.unique(f,return_inverse=True)
    out=p[live]+shift
    out[lock[live]]=v[live[lock[live]]]
    return out,reindex.reshape(-1,3),np.searchsorted(live,origin),live,history




def _bid(v,t,level,features,cap):
    hard,hollow,multi,inside,local,tol,target,screen=scheduled(v,t,level,features,cap,rd)
    p,f,idx,live,hist=_collapse(v,t,hard,tol,target,local,screen)
    rd.source.need(len(f)==len(t)-2*sum(hist),'incorrect wave ledger')
    rd.source.need(len(f)<=cap,'wave target missed')
    p,cast=rd.stabilize(p,f,hard[live])
    peak=rd._check(v,t,p,f,level)
    return p,f,dict(method='stratified crease',level=level,capT=cap,source_T=len(t),
                    budget_met=True,T=len(f),V=len(p),planned_T=len(f),
                    protected=int(hard.sum()),concave=int(inside.sum()),
                    recess=int(hollow.sum()),double_wall=int(multi.sum()),
                    contractions=sum(hist),disk_input_T=len(f),disks=0,
                    batches=hist,cast=cast,shortlist_mm=peak,rejections=[])


def solve(v,t,level,features):
    """Consider the pressure bid only when its whole-object quote fits.

    Keep the baseline available if the independent bid fails. Select the smaller
    two-sided measured distance for candidates that reach the same budget.
    """
    rd.source.need(level in (0,1,2),'unknown LOD')
    v=np.asarray(v,float)
    t=np.asarray(t,int)
    cap=int(features['capT'])
    rd.source.need(cap>0,'nonpositive level target')
    if level==0:
        cap=min(cap,4*len(t)//5,2*(4*len(v)//5-len(v)+len(t)//2))
    features=dict(features,capT=cap)
    try:
        bid=_bid(v,t,level,features,cap)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
        orig=rd.solve(v,t,level,features)
        orig[2]['wave_rejection']=str(e)[:180]
        return orig
    if bid[2]['shortlist_mm']<.003:
        return bid
    try:
        orig=rd.solve(v,t,level,features)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
        bid[2]['rejections'].append(str(e)[:180])
        return bid
    if not orig[2]['budget_met'] or bid[2]['shortlist_mm']<orig[2]['shortlist_mm']:
        return bid
    return orig
