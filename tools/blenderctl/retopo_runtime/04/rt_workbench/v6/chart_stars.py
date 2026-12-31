"""Cross-domain pole retirement on a closed quadrilateral complex.

A 3-4-3 path has a disk link of eight vertices if its two ends
do not meet elsewhere. Retire both ends together, reconnecting the
centre to alternate vertices of the link. Both old and new surfaces
must project injectively into one narrow common slab. In particular
this cannot shortcut a geometric fold just because it has short edges.
"""
from collections import defaultdict
import numpy as np
from ..regrid.construct import quality

def _links(q):
    star=defaultdict(list)
    next_to=defaultdict(dict)
    faces=q.tolist()
    for i,row in enumerate(faces):
        for j,u in enumerate(row):
            star[u].append(i)
            next_to[u][row[j-1]]=row[(j+1)%4]
    for u,around in next_to.items():
        if len(around)!=4:continue
        for a in around:
            b=around[around[a]]
            if b<=a or len(star[a])!=3 or len(star[b])!=3:continue
            group=set(star[a]+star[b])
            if len(group)!=6 or not group.issuperset(star[u]):continue
            arcs={}
            for i in sorted(group):
                row=faces[i]
                for m,n in zip(row,row[1:]+row[:1]):
                    if (n,m) in arcs:del arcs[n,m]
                    else:arcs[m,n]=True
            link={m:n for m,n in arcs}
            if len(arcs)!=8 or len(link)!=8 or {a,b,u}.intersection(link):continue
            ring=[min(link)]
            for _ in range(7):ring.append(link.get(ring[-1],-1))
            if len(set(ring))!=8 or link.get(ring[-1])!=ring[0]:continue
            yield sorted(group),[a,b,u]+ring

def _dot(x,y):
    return np.einsum('...i,...i->...',x,y)

def _oriented(x,n):
    e=np.roll(x,-1,-2)-x
    return (_dot(np.cross(e,np.roll(e,-1,-2)),n[:,None,None,:])>1.e-12).all((1,2))

def retire(p,q):
    proposals=list(_links(q))
    if not proposals:return p,q,dict(paths=0,retired=0)
    deg=np.bincount(q.ravel())
    bids=[]
    for j in range(0,len(proposals),1024):
        ids,rows=map(np.asarray,zip(*proposals[j:j+1024]))
        x=p[rows]
        mean=x.mean(1,keepdims=True)
        y=x-mean
        axis=np.linalg.eigh(y.transpose(0,2,1)@y)[1][:,:,0]
        z=_dot(y,axis[:,None,:])
        width=np.ptp(z,1)
        # both diagonal interpolants remain in the same slab
        ok=width<.000035
        if not ok.any():continue
        x,axis,ids,rows=x[ok],axis[ok],ids[ok],rows[ok]
        direction=np.cross(x[:,3:],np.roll(x[:,3:],-1,1)).sum(1)
        axis*=np.sign(_dot(direction,axis))[:,None]
        old=q[ids]
        good=_oriented(p[old],axis)
        a,b=quality(p,old.reshape(-1,4))
        bad=((a.min(1)<3)|(a.max(1)>177)).reshape(-1,6).sum(1)
        long=(b>20).reshape(-1,6).sum(1)
        aspect=b.reshape(-1,6).max(1)
        deg0=deg[rows[:,3:]]
        corners=np.sum(old[:,:,:,None]==rows[:,None,None,3:],axis=(1,2))
        for parity in (0,1):
            alt=(np.arange(8)+parity)%8
            out=rows[:,np.array([[3+alt[(i-1)%8],3+alt[i],3+alt[i+1],2] for i in range(0,8,2)])]
            new=deg0-corners+1+alt%2
            # Poles and their squared charge are monotone. Every survivor
            # must have at least three incident faces on a closed shell.
            gain=(deg0!=4).sum(1)+2-(new!=4).sum(1)
            spare=((deg0-4)**2).sum(1)+2-((new-4)**2).sum(1)
            a,b=quality(p,out.reshape(-1,4))
            accept=good&_oriented(p[out],axis)&(gain>=0)&(spare>=0)&(new.min(1)>=3)
            accept&=(a.min(1).reshape(-1,4).min(1)>3.05)&(a.max(1).reshape(-1,4).max(1)<176.95)
            accept&=((b>20).reshape(-1,4).sum(1)<=long)&(b.reshape(-1,4).max(1)<=np.maximum(15,aspect))
            for k in np.flatnonzero(accept):
                bids.append((-(gain[k]+4*bad[k]+long[k]),ids[k].tolist(),rows[k].tolist(),out[k].tolist()))
    blocked=set()
    keep=np.ones(len(q),bool)
    add=[]
    for _,old,rows,out in sorted(bids):
        if blocked.intersection(rows):continue
        blocked.update(rows)
        keep[old]=False
        add.extend(out)
    info=dict(paths=len(proposals),legal=len(bids),retired=len(add)//2)
    if not add:return p,q,info
    keep,rev=np.unique(np.vstack((q[keep],add)),return_inverse=True)
    return p[keep],rev.reshape(-1,4),info
