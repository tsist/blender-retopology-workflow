"""Intrinsic planar front pairing. Geometry in millimetres, no scene dependencies."""
from collections import defaultdict
import numpy as np
from ..v6 import plane_graph as graph
from ..v4 import design,rewrite
from ..regrid import source,distance
from ..v2 import chords
from ..regrid.construct import quality

def _perimeter(rows):
    hand=set()
    for f in rows:
        for i,x in enumerate(f):
            y=f[i-3]
            if (y,x) in hand:hand.remove((y,x))
            else:hand.add((x,y))
    m=dict(hand)
    if not m or len(m)!=len(hand):return
    poly=[min(m)]
    while poly[-1] in m:poly.append(m.pop(poly[-1]))
    if not m and poly[-1]==poly[0] and len(poly)==len(hand)+1:return poly[:-1]

def _disks(f,free):
    # Grow chains in the primal graph, also admitting corners with a
    # nonregular fan. Both rims of a strip enter the same polygon.
    links=defaultdict(set);fans=defaultdict(set)
    rows=f.tolist()
    for i,g in enumerate(rows):
        for k,u in enumerate(g):
            if not free[u]:continue
            fans[u].add(i)
            for j in (g[k-1],g[k-3]):
                if free[j]:links[u].add(j)
    seen=set()
    pool=[(j,frozenset([j]),frozenset(fans[j])) for j in sorted(fans)]
    for last,vs,ids in pool:
        if ids in seen or len(ids)>22:continue
        seen.add(ids)
        ring=_perimeter([rows[i] for i in sorted(ids)])
        if not ring or len(ring)>22:continue
        if len(ring)//2-1<len(ids):yield sorted(ids),ring
        if len(seen)>900:continue
        for u in sorted(links[last]-vs):
            pool.append((u,vs|{u},ids|fans[u]))

def _fill(z,free,d,poly,mode):
    # DP over all parity admissible cuts. A disk can change the phase
    # between rim chains or reverse it inside the same solve.
    cache={}
    x=z[:,0].tolist();y=z[:,1].tolist()
    fixed=(~free).tolist()
    def solve(i,j):
        if j-i==1:return 0.,[]
        if (i,j) in cache:return cache[i,j]
        best=1.e8;parts=None
        for k in range(i+1,j-1,2):
            cost0,f0=solve(i,k)
            if f0 is None:continue
            for l in range(k+1,j,2):
                cost1,f1=solve(k,l)
                if f1 is None:continue
                cost2,f2=solve(l,j)
                if f2 is None:continue
                row=[poly[h] for h in (i,k,l,j)]
                cost=cost0+cost1+cost2
                e=[(x[u]-x[row[s-1]],y[u]-y[row[s-1]]) for s,u in enumerate(row)]
                a=[max(1.e-18,u*u+v*v)**.5 for u,v in e]
                ratio=max(a)/min(a)
                if ratio>mode and all(fixed[u] for u in row):continue
                cost+=.001*ratio**2+max(0,ratio-18.)*.1
                for s,u in enumerate(row):
                    sine=(e[s-1][0]*e[s][1]-e[s][0]*e[s-1][1])/(a[s-1]*a[s])
                    if sine<.059 and fixed[u] and fixed[row[s-1]] and fixed[row[s-2]]:break
                    cost+=max(0.,.11-sine)*10+.05*max(0,d[u]-4)
                else:
                    if cost<best:best=cost;parts=f0+f1+f2+[row]
        cache[i,j]=best,parts
        return best,parts
    return solve(0,len(poly)-1)

def _pair(z,f,free,extra,allow=19.85):
    d=extra+np.bincount(f.ravel(),minlength=len(z))
    bill=[]
    for dead,ring in _disks(f,free):
        cost,tiles=_fill(z,free,d,ring,allow)
        if not tiles:continue
        g=np.vstack((np.delete(f,dead,axis=0),tiles))
        h=extra+np.bincount(g.ravel(),minlength=len(z))
        if h.max()>max(d.max(),7) or h[h!=0].min()<3:continue
        poles=int(sum((h>0)&(h!=4))-sum((d>0)&(d!=4)))
        save=len(f)-len(g)
        bill.append((cost*.22+.52*poles-save*2,g,save,poles))
    if not bill:return
    batch=sorted(bill,key=lambda v:v[0])[:56]
    off=np.arange(len(batch))*len(z)
    starts=np.cumsum([0]+[len(row[1]) for row in batch])
    cells=np.concatenate([row[1]+s for row,s in zip(batch,off)])
    h=np.tile(z,(len(batch),1))
    graph._project(h,cells,np.tile(free,len(batch)),32,.070,allow)
    res=[]
    for i,(cost,g,save,poles) in enumerate(batch):
        x=h[off[i]:off[i]+len(z)]
        _,a,angles,rat=graph._defects(x,g,.056,allow+.05)
        if angles.min()<0 or rat.max()>0:continue
        ratio=a.max(1)/a.min(1)
        if (ratio>19.99).sum()>4:continue
        res.append((-2*save+.34*poles+.014*ratio.max()+.26*(ratio>19.99).sum(),x,g))
    if res:return min(res,key=lambda v:v[0])[1:]

def _chart(p,f,extra,n,lock,log):
    tangent=np.cross(n,np.eye(3)[abs(n).argmin()])
    tangent/=np.linalg.norm(tangent)
    basis=np.stack([tangent,np.cross(n,tangent)],axis=1)
    z=(p-p[0])@basis
    free=(extra==0)&~lock
    for phase in (19.8,):
        for k in range(12):
            trial=_pair(z,f,free,extra,phase)
            if not trial:break
            z,f=trial
            h=p.copy()
            h[free]=(p[0]+z[free]@basis.T).astype('f')
            f=graph._balance(h,f,lock,extra,n)
            s=rewrite.summary(h,f)
            log.append([len(f),s['long'],s['worst']])
    h=p.copy()
    h[free]=(p[0]+z[free]@basis.T).astype('f')
    return h,f

def replace(p,q,rings,log):
    d=np.bincount(q.ravel())
    lock=np.zeros(len(p),bool)
    for row in rings:lock[row]=True
    for ids,n in sorted(graph._charts(p,q),key=lambda x:-len(x[0])):
        if len(ids)<48:break
        if len(ids)>300:continue
        key,inv=np.unique(q[ids],return_inverse=True)
        f=inv.reshape(-1,4)
        extra=d[key]-np.bincount(f.ravel(),minlength=len(key))
        # Only admit dense perforated charts. Do not absorb any rail.
        holes=len(ids)-int(sum(extra==0))-.5*int(sum(extra!=0))+1
        if holes<1 or sum(extra==0)<12 or lock[key].any():continue
        entry=dict(initial=len(f),holes=int(holes),steps=[])
        log.append(entry)
        h,f=_chart(p[key],f,extra,n,lock[key],entry['steps'])
        if len(f)>=len(ids):continue
        x=p.copy();x[key]=h
        g=np.vstack([np.delete(q,ids,axis=0),key[f]])
        keep,inv=np.unique(g,return_inverse=True)
        return x[keep],inv.reshape(-1,4),[np.searchsorted(keep,row).tolist() for row in rings]
    return p,q,rings


def improve(v,t,p,q,rings,plan):
    if not rings or len(q)>9000:return p,q,rings,plan
    from . import plank_junction,plank_poles
    initial=rewrite.summary(p,q)
    log=dict(before=initial,domains=[])
    try:
        x,g,r=replace(p,q,rings,log['domains'])
        if len(g)>=len(q):return p,q,rings,dict(plan,plank=log)
        charts=sorted(graph._charts(x,g),key=lambda row:-len(row[0]))
        rim=set(g[charts[0][0]].ravel())
        x,g,ops=plank_junction.relieve(x,g,r,_perimeter,rim)
        log['transitions']=ops
        g=plank_poles.rebalance(x,g,r,_perimeter)
        after=log['after']=rewrite.summary(x,g)
        source.need(all(after[k]<=initial[k] for k in ('Q','high','extreme','long','worst')),'shape regression')
        # Bound additional off-rail pole pairs by eliminated long faces.
        source.need(after['pole']<=initial['pole']+3*(initial['long']-after['long']),'pole budget')
        lines=chords.prepare(v,t,min(4096,len(t)))
        stats=design._quality(x,g,r,distance.TriangleIndex(v,t),len(p)-len(q),lines)
        source.need(stats['outside']<=plan.get('selection',{}).get('outside',0),'surface excess')
        source.need(not any(y['over'] or y['unmatched'] for y in stats['walls']),'wall excess')
        log['retained']=True
        return x,g,r,dict(plan,V=len(x),Q=len(g),T=2*len(g),selection=stats,plank=log)
    except design.FAIL as e:log['rejected']=str(e)[:160]
    return p,q,rings,dict(plan,plank=log)
