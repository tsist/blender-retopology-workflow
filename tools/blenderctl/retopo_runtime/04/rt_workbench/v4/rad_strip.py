"""Dynamic cyclic alignment between arbitrary sampled annular contours."""
import numpy as np
from ..game import planar
from ..regrid.source import need
from ..regrid import bands as b

def _cost(p,q):
    return planar._cost(p[q],np.array([0.,0.,1.]))

def couple(outer,inner):
    """Cyclic shortest path on correspondence states, not evenly spaced cuts.

    A bridge consumes one inner interval and either one outer interval,
    or three when paired with a convex ear. Every inner vertex must have
    one spoke. The seam can fall on the first, second or third point.
    """
    m,n=len(outer),len(inner)
    need(n<=m<=3*n and not (m-n)%2,'unequal land parity')
    h=(m-n)//2
    p=np.vstack([outer,inner])
    a=np.arange(m)
    ear=(a[:,None]+np.arange(4))%m
    ear_cost=_cost(p,ear)
    i,j=np.indices((m,n))
    cost=[]
    for k in (1,3):
        q=np.stack((i,(i+k)%m,m+(j+1)%n,m+j),axis=2)
        z=_cost(p,q)
        if k==3:z+=ear_cost[:,None]
        cost.append(z)
    # Enumerate seam phases as a vector; remember a predecessor for each.
    root,offset=np.indices((3 if h else 1,n))
    root=root.ravel()[:,None];offset=offset.ravel()[:,None]
    pool=np.arange(h+1)
    totals=np.full((len(root),h+1),np.inf)
    totals[:,0]=0.
    back=[]
    for j in range(n):
        r=(j+offset)%n
        k=(root+j+2*pool)%m
        straight=totals+cost[0][k,r]
        detour=totals+cost[1][k,r]
        detour=np.c_[np.full(len(root),np.inf),detour[:,:-1]]
        back.append(detour<straight)
        totals=np.minimum(straight,detour)
    key=int(totals[:,h].argmin())
    need(totals[key,h]<1.e11,'no convex shared transition')
    phase=int(offset[key,0]);start=int(root[key,0])
    q=[];cuts=[]
    for j in reversed(range(n)):
        use=bool(back[j][key,h])
        h-=int(use)
        a=(start+j+2*h)%m
        if use:
            q.append(ear[a].tolist())
            cuts.append(a)
        q.append([a,(a+1+2*int(use))%m,m+(j+1+phase)%n,m+(j+phase)%n])
    need(h==0 and len(q)==(m+n)//2,'alignment conservation')
    return np.array(q),dict(outer=m,inner=n,phase=phase,cuts=cuts,loss=float(totals[key,-1]))

def join(a,d,ctr,guard):
    """If spokes cannot meet directly, create an internal free interface.

    Both protected sides have exactly one spoke at each vertex. An unequal
    protected/protected pair cannot contain a direct spoke. Its outer and
    inner edges thus have to be priced separately.
    """
    m,n=len(a),len(d)
    need(m>=n and abs(a[0,2]-d[0,2])<.00001,'non-descending land')
    if m==n or not guard:
        q,rec=couple(a,d)
        return np.vstack((a,d)),q,dict(rec,buffer=0)
    left=a[:,:2]-ctr;right=d[:,:2]-ctr
    r=np.linalg.norm(left,axis=1)
    u=np.linalg.norm(right,axis=1).mean()
    need(min(r)>u,'inverted lip')
    mid=a.copy()
    mid[:,:2]=ctr+(r+u)[:,None]*.5*b.vector(b.angle(left))
    i=np.arange(m)
    j=np.roll(i,-1)
    arm=np.stack((i,j,j+m,i+m),axis=1)
    q,rec=couple(mid,d)
    # A change of cut locations changes the best geometry of every adjacent
    # spoke. Recompute the entire alignment after moving the interface.
    accepted=0
    for _ in range(5):
        p=np.vstack([a,mid,d])
        cells=np.vstack([arm,q+m])
        candidate=planar._relax(p.copy(),cells,set(range(m))|set(range(2*m,len(p))),[.2,.10,.05,.02])
        alt=candidate[m:2*m]
        q1,rec1=couple(alt,d)
        if rec1['loss']+_cost(candidate,arm).sum()>=rec['loss']+_cost(p,arm).sum()-1.e-7:break
        q,rec,mid=q1,rec1,alt
        accepted+=1
    return np.vstack([a,mid,d]),np.vstack([arm,q+m]),dict(rec,buffer=m,coordinate_steps=accepted)

def strip(paths,ctr):
    pieces=[]
    logs=[]
    rings=[]
    inside=0
    for i,run in enumerate(paths):
        if i:
            p,q,log=join(paths[i-1][-1],run[0],ctr,i>1)
            pieces.append((p,q));logs.append(log)
            inside+=log['buffer']
        order=np.arange(len(run[0]))
        cycle=np.roll(order,-1)
        n=len(order)
        # Keep an independent editing rail in the longest working span.
        straight=[(abs(a[0,2]-d[0,2]),j) for j,(a,d) in enumerate(zip(run,run[1:]))
                  if np.linalg.norm(a[:,:2]-d[:,:2],axis=1).max()<.00001]
        raw=run.copy()
        if i and straight:
            j=max(straight)[1]
            raw.insert(j+1,(run[j]+run[j+1])*.5)
        if i:rings.extend(raw[:-1] if i==len(paths)-1 else raw)
        q=np.vstack([np.stack((order,cycle,cycle+n,order+n),1)+k*n for k in range(len(raw)-1)])
        pieces.append((np.vstack(raw),q))
        inside+=len(raw)*n
    inside-=len(paths[0][0])+len(paths[-1][-1])
    amount=inside+(len(paths[0][0])+len(paths[-1][-1]))//2
    need(sum(len(q) for p,q in pieces)==amount,'annular Euler charge')
    return pieces,rings,logs,inside
