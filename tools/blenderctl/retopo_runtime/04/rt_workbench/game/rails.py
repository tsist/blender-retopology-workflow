"""Coupled chord fit across a planar cap, ruled wall and incident chamfer."""
import numpy as np
from ..regrid import rim,ruled,regions,distance
from ..regrid.source import need


def _fit(a,n,source=None):
    x,s,edges=rim._rail(a,.00963,8,1,.00985)
    ideal=np.linalg.norm(np.diff(a[1:-1],axis=0),axis=1).sum()/n
    if source is not None:
        v,f=source
        # Screen every span at all measured heights; a ruled side may
        # have additional intermediate rows absent from both endpoints.
        levels=np.unique(v[f,2])
        raw_x,_,_=rim._rail(a,0.,8,1,.00985)
        sample=raw_x[:,None,:]+(x-raw_x)[:,None,:]*np.linspace(0,1,30)[None,:,None]
        grid=np.broadcast_to(sample[:,:,None,:],(*sample.shape[:2],len(levels),3)).copy()
        grid[:,:,:,2]=levels
        d=distance.TriangleIndex(v,f).nearest(grid.reshape(-1,3))[0].reshape(*sample.shape[:2],-1).max(2)
        x=sample[np.arange(len(x)),np.maximum(0,np.sum(d<=.00985,axis=1)-1)]
        u,w=edges.T
        a0,a1=x[u],x[w]
        spans=a1-a0
        raw=v[np.unique(f)]
        t=((raw[None,:,:2]-a0[:,None,:2])*spans[:,None,:2]).sum(-1)/(spans[:,:2]**2).sum(-1)[:,None]
        d=np.linalg.norm(raw[None,:,:2]-a0[:,None,:2]-t[:,:,None]*spans[:,None,:2],axis=-1)
        outside=np.max(np.where((t>0)&(t<1),d,0.),axis=1)
        test=np.broadcast_to(x[:,None,:],(len(x),len(levels),3)).copy()
        test[:,:,2]=levels
        delta=distance.TriangleIndex(v,f).nearest(test.reshape(-1,3))[0].reshape(len(x),-1).max(1)
        edges=edges[(outside<.00991)&(np.max(delta[edges],axis=1)<.00990)]
    scores={0:(0.,[])}
    for _ in range(n):
        future={}
        for i,j in edges:
            if i not in scores:continue
            value,path=scores[i]
            span=np.linalg.norm(x[j]-x[i])
            score=value+(span/ideal-1)**2
            if score<future.get(j,(1e9,))[0]:
                future[j]=score,path+[j]
        scores=future
    need(len(x)-1 in scores,'no common chamfer resolution')
    return np.vstack((a[0],x[0],x[scores[len(x)-1][1]],a[-1]))


def _tri(p,q):
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)


def refit(g):
    pairs=[]
    for k,label in sorted(g.labels.items()):
        if label!='recess-wall':continue
        mates=[j for j in g.links[k] if g.labels.get(j)=='recess-bevel']
        if len(mates)!=1:continue
        i=mates[0]
        mid=g.chain(k,i)
        lower=max((u for u in g.edges[i] if u!=mid),key=lambda u:len(g.raw(u)))
        upper=max((u for u in g.edges[k] if u!=mid),key=lambda u:len(g.raw(u)))
        b=g.raw(mid)
        a,c=(ruled.join(b,g.raw(u)) for u in (lower,upper))
        if min(map(len,(a,b,c)))<7:continue
        if np.max(regions.dist(b-b[0],c-c[0]))>.0001:continue
        for n in range(int(np.ceil((max(len(a),len(b))-3)*.65)),len(b)-3):
            try:A,B=_fit(a,n),_fit(b,n,(g.v,g.f[g.faces[k]]))
            except ValueError:continue
            C=B+c[0]-b[0]
            p,q=ruled.walk([A,B,C])
            source=g.f[g.faces[i]+g.faces[k]]
            peak=0.
            for shift in (0,1):
                err=distance.surface(g.v,source,p,_tri(p,np.roll(q,shift,1)),steps=10,refine=16)
                peak=max(peak,err['forward']['max_mm'],err['reverse']['max_mm'])
            if peak>.00990:continue
            for u,x in ((mid,B),(lower,A),(upper,C)):
                g.target.pop(u,None)
                g.share(u,x)
            for j,x,y in ((i,A,B),(k,B,C)):
                p,q=ruled.walk([x,y])
                g.debit+=len(q)-len(g.patches[j,][1])
                g.patches[j,]=(p,q)
            pairs.append((len(b)-3,n,peak))
            break
    return pairs
