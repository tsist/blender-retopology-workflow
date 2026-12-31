"""Planar face count and quality optimization on an arbitrary quad shell.

A move can cross the original patch borders. The affine span of the incident
support planes, not a region name, determines each vertex's degrees of freedom.
"""
from collections import defaultdict
import numpy as np
from ..regrid.construct import quality
from ..regrid.source import shell,need


def _norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))


def _normal(x):
    return x/np.maximum(_norm(x)[...,None],1.e-24)


def _axes(p,q):
    a,b,c,d=p[q].transpose(1,0,2)
    return _normal(np.cross(c-a,d-b))


def _cost(x,n):
    e=np.roll(x,-1,axis=-2)-x
    length=_norm(e)
    u=length.min(-1)
    ratio=length.max(-1)/np.maximum(u,1e-13)
    turn=(np.cross(e,np.roll(e,-1,axis=-2))*n[...,None,:]).sum(-1)
    sine=(turn/np.maximum(length*np.roll(length,-1,axis=-1),1e-13)).min(-1)
    # Leave margin for f32 and later manual editing.
    y=np.maximum(ratio-18.,0.)
    value=(.03*ratio+1/(.02+np.maximum(sine,0))*.16
           +.22*y**1.55+12000*np.maximum(.072-sine,0)**2
           +11*(ratio>19.95)+15*(sine<.0525))
    return np.where((sine>.002)&(u>.00001),value,1.e12)


def _links(q):
    h=defaultdict(list)
    for i,t in enumerate(q.tolist()):
        for v in t:h[v].append(i)
    return h


def _flat(p,q,n,rows,origin):
    return (np.abs((p[q[rows]]-origin)@n).max()<2.8e-5)


def _sweep(p,q,lock,shrink=True):
    h=_links(q)
    axis=_axes(p,q)
    value=_cost(p[q],axis)
    degree=np.bincount(q.ravel())
    proposals=[]
    if shrink:
        # Contract an interior vertex across a face diagonal. Opposite
        # neighbours both lose an incident face and must retain degree >=3.
        trials=defaultdict(list)
        for a,rows in h.items():
            if a in lock or not _flat(p,q,axis[rows[0]],rows,p[a]):continue
            for j in rows:
                t=q[j].tolist()
                k=t.index(a)
                b=t[k-2]
                if any(x in lock for x in t) or degree[t[k-1]]<4 or degree[t[k-3]]<4:continue
                if degree[a]+degree[b]>11:continue
                other=[i for i in rows if i!=j]
                if np.any(q[other]==b):continue
                trials[len(other)].append((a,b,j,other))
        for trial in trials.values():
            a,b,j,other=map(np.array,zip(*trial))
            new=np.where(q[other]==a[:,None,None],b[:,None,None],q[other])
            gain=4.+value[j]+(value[other]-_cost(p[new],axis[other])).sum(1)
            for i in np.flatnonzero(gain>0):
                proposals.append((gain[i],other[i],new[i],int(j[i])))
    # Two quads form a hexagon. Evaluate both alternative diagonals.
    hand={(a,t[k-1]):(i,k) for i,t in enumerate(q.tolist()) for k,a in enumerate(t)}
    links=[]
    for (a,b),(i,k) in hand.items():
        j,l=hand[b,a]
        if i>=j or degree[a]<4 or degree[b]<4 or a in lock or b in lock:continue
        if axis[i]@axis[j]<.9999999:continue
        u=q[i].tolist();v=q[j].tolist()
        row=(u[k:]+u[:k])[:3]+(v[l:]+v[:l])[:3]
        if len(set(row))==6 and _flat(p,q,axis[i],[i,j],p[a]):
            links.append((i,j,row))
    if links:
        i,j,hexes=map(np.array,zip(*links))
        ids=np.stack([i,j],1)
        for k in (1,2):
            r=np.roll(hexes,k,axis=1)
            new=r[:,[[0,1,2,3],[3,4,5,0]]]
            gain=(value[ids]-_cost(p[new],axis[ids])).sum(1)
            for m in np.flatnonzero(gain>.0001):
                a,b=int(r[m,0]),int(r[m,3])
                if (a,b) not in hand and a not in lock and b not in lock and max(degree[[a,b]])<8:
                    proposals.append((gain[m],ids[m],new[m],None))
    dirty=set()
    keep=np.ones(len(q),bool)
    for _,ids,t,del_id in sorted(proposals,key=lambda x:-x[0]):
        ids0=q[ids].ravel().tolist()+t.ravel().tolist()
        if del_id is not None:ids0+=q[del_id].tolist()
        if dirty.intersection(ids0):continue
        dirty.update(ids0)
        q[ids]=t
        if del_id is not None:keep[del_id]=False
    return q[keep]


def _relax(p,q,lock,scales):
    h=_links(q)
    axis=_axes(p,q)
    # Greedy disjoint fans in batches. Straight ridge vertices slide only
    # on the supporting line. Non-planar and corner vertices stay fixed.
    groups=defaultdict(list)
    taken=defaultdict(set)
    for i,rows in h.items():
        if i in lock:continue
        n=axis[rows]
        if _flat(p,q,n[0],rows,p[i]):
            e=_normal(np.cross(n[0],np.eye(3)[np.argmin(abs(n[0]))]))
            phi=np.pi*np.arange(16)/8
            dirs=np.cos(phi[:,None])*e+np.sin(phi[:,None])*np.cross(n[0],e)
        else:
            b=n[np.argmin(n@n[0])]
            if abs(b@n[0])>.99999:continue
            e=_normal(np.cross(n[0],b))
            if np.abs(n@e).max()>.000003:continue
            # A change of position must leave every incident supporting plane invariant.
            if np.abs(((p[q[rows]]-p[i])*n[:,None]).sum(2)).max()>2.8e-5:continue
            dirs=np.array([e,-e])
        color=0
        while taken[color].intersection(rows):color+=1
        taken[color].update(rows)
        groups[(len(dirs),len(rows),color)].append((i,rows,dirs))
    buckets=[]
    for key,seq in groups.items():
        ids,rows,d=map(np.asarray,zip(*seq))
        cells=q[rows]
        mask=cells==ids[:,None,None]
        buckets.append((ids,cells,mask,axis[rows],d))
    for step in scales:
        for ids,cells,mask,n,d in buckets:
            x=p[cells]
            pitch=np.where(mask,np.inf,_norm(x-p[ids,None,None])).min((1,2))
            shift=d*(pitch*step)[:,None,None]
            y=x[:,None]+shift[:,:,None,None,:]*mask[:,None,:,:,None]
            score=_cost(y,n[:,None]).sum(2)
            before=_cost(x,n).sum(1)
            k=score.argmin(1);sel=score.min(1)<before-1.e-7
            p[ids[sel]]+=shift[sel,k[sel]]
    return p


def optimize(p,q,rings=(),rounds=4,shrink=True):
    p,q=p.copy(),q.copy()
    lock={i for row in rings for i in row}
    history=[]
    for j in range(rounds):
        q=_sweep(p,q,lock,shrink)
        p=_relax(p,q,lock,[.31,.16,.08,.04,.02,.01])
        a,r=quality(p,q)
        history.append([len(q),int(sum(r>20)),float(r.max()),float(a.min()),float(a.max())])
    keep,t=np.unique(q.ravel(),return_inverse=True)
    p,q=p[keep].astype('f').astype(float),t.reshape(-1,4)
    updated=[np.searchsorted(keep,row).tolist() for row in rings]
    shell(p,q)
    need(quality(p,q)[0].min()>0,'bad planar edit')
    return p,q,updated,history
