"""Relieve a stretched internal diagonal using paired trivalent transitions."""
import numpy as np
from ..game.planar import _axes
from ..regrid.construct import quality

def _options(z):
    # For each adjacent pair, alternate which boundary points become
    # hubs and distribute the two irregularities into opposite lobes.
    # u lies inside (a,c,v); v lies inside (d,f,u).
    for k in range(3):
        ids=np.roll(np.arange(6),-k)
        a,b,c,d,e,f=ids
        if k!=2:
            one=np.array([[a,b,c,6],[c,d,e,6],[e,f,a,6]])
            w=np.arange(.05,1.,.05)
            t,h=np.meshgrid(w,w)
            s=(t+h)<.99
            x=z[a]+(z[c]-z[a])*t[s,None]+(z[e]-z[a])*h[s,None]
            yield one,x[:,None,:]
        two=np.array([[a,b,c,6],[c,d,7,6],[d,e,f,7],[f,a,6,7]])
        t,h,w=np.meshgrid(np.linspace(.13,.87,11),np.linspace(.13,.87,11),[.1,.2,.3,.4,.5,.6])
        t=t.reshape(-1,1);h=h.reshape(-1,1);w=w.reshape(-1,1)
        l=z[a]+t*(z[c]-z[a])
        r=z[f]+h*(z[d]-z[f])
        u=(l+w*r)/(1.+w)
        v=(r+w*l)/(1.+w)
        yield two,np.stack((u,v),axis=1)

def _optimal(z,n,degree,peak):
    result=None
    for f,xy in _options(z):
        x=np.concatenate((np.broadcast_to(z,(len(xy),6,3)),xy.astype('f')),1)
        key=f[None]+np.arange(len(x))[:,None,None]*x.shape[1]
        g=key.reshape(-1,4);h=x.reshape(-1,3)
        a,r=quality(h,g)
        ang=np.minimum(a,180.-a).min(1).reshape(len(x),-1).min(1)
        rat=r.reshape(len(x),-1).max(1)
        valid=((_axes(h,g)@n).reshape(len(x),-1).min(1)>.999999)&(ang>4.5)&(rat<min(peak*.94,19.65))
        if not valid.any():continue
        d=degree+np.bincount(f.ravel(),minlength=x.shape[1])[:6]
        if d.max()>7 or d.min()<3:continue
        costs=rat*.1+15./np.maximum(1.,ang)+.44*(d!=4).sum()+.85*xy.shape[1]
        index=np.where(valid,costs,np.inf).argmin()
        if result is None or costs[index]<result[0]:
            result=costs[index],x[index,6:],f
    return result

def relieve(p,q,rings,perimeter,rim):
    # Slightly more margin for very short sides that can shrink when the
    # adjoining base is edited. All original vertices stay on their planes.
    hand={(a,b):j for j,f in enumerate(q.tolist()) for a,b in zip(f,f[1:]+f[:1])}
    n=_axes(p,q)
    lock=np.zeros(len(p),bool)
    for row in rings:lock[row]=True
    a,b=quality(p,q)
    todo=np.argsort(-b)
    active=np.ones(len(q),bool)
    extra=[]
    d=np.bincount(q.ravel(),minlength=len(p))
    log=[]
    for i in todo[:120]:
        if b[i]<17.35:break
        if not active[i]:continue
        v=q[i]
        l=np.linalg.norm(p[v]-p[np.roll(v,1)],axis=1)
        u=l.argmin()
        if b[i]<20 and ((v[u] in rim)==(v[u-1] in rim) or (n[i]@n[hand[v[u],v[u-1]]])>.9):continue
        best=None
        for k in np.argsort(-l)[:2]:
            j=hand[v[k],v[k-1]]
            if not active[j] or n[i]@n[j]<.999999999:continue
            ring=perimeter(q[[i,j]].tolist())
            if not ring or len(ring)!=6 or lock[ring].any():continue
            if abs((p[ring]-p[ring[0]])@n[i]).max()>1.e-6:continue
            local=d[ring]-np.bincount(q[[i,j]].ravel(),minlength=len(p))[ring]
            answer=_optimal(p[ring],n[i],local,b[i])
            if answer is not None and (best is None or best[0]>answer[0]):best=(*answer,j,ring)
        if best is None:continue
        cost,x,f,j,ring=best
        g=np.array(ring+list(range(len(p),len(p)+len(x))))[f]
        p=np.vstack((p,x))
        np.subtract.at(d,q[[i,j]].ravel(),1)
        d=np.r_[d,np.zeros(len(x),int)]
        np.add.at(d,g.ravel(),1)
        active[[i,j]]=False
        extra.extend(g.tolist())
        log.append([float(b[i]),len(g)-2,float(quality(p,g)[1].max())])
    return p,np.vstack((q[active],extra)) if extra else q,log
