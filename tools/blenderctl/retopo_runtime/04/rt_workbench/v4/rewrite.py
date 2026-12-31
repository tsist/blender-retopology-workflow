"""Variable-connectivity optimization of a charged all-quad incidence graph.

Changes are proposed from actual vertex links, not from a pattern library.
Each bid prices the full affected fan including the neighbours of a moving
survivor. All point IDs are global across charts. No intermediate triangles.
"""
from collections import defaultdict
import numpy as np
from ..game.planar import _axes, _cost, _norm
from ..regrid.construct import quality
from ..regrid.source import need, shell

def summary(p,q):
    a,b=quality(p,q)
    d=np.bincount(q.ravel())
    d=d[d>0]
    return dict(Q=len(q),V=len(d),pole=int(sum(d!=4)),charge=int((4-d).sum()),
                high=int(d.max()),three=int(sum(d==3)),square=int(((d-4)**2).sum()),
                extreme=int(sum((a.min(1)<3)|(a.max(1)>177))),long=int(sum(b>20)),
                worst=float(b.max()),low=float(a.min()),upper=float(a.max()))

def _valence(d):
    return .78*(d!=4)+.21*(d-4.)**2+1.9*np.maximum(d-6.,0.)**2

def _constants(p,q,faces):
    # Null directions in the *combined* tangent constraints of incident charts.
    # A straight edge has one free direction, a flat vertex has two.
    n=_axes(p,q)
    A=np.zeros((len(p),3,3))
    M=n[:,:,None]*n[:,None,:]
    err=abs(((p[q]-p[q[:,0],None])*n[:,None]).sum(2)).max(1)
    gap=np.zeros(len(p))
    for j in range(4):
        np.add.at(A,q[:,j],M)
        np.maximum.at(gap,q[:,j],err)
    w,R=np.linalg.eigh(A)
    mask=(w<1.e-11)&(gap[:,None]<2.9e-5)
    P=(R*mask[:,None,:])@R.transpose(0,2,1)
    return n, P, mask.sum(1)

def _turns(q,d,locked,hand,n,p):
    pairs=[]
    for (a,b),(i,k) in hand.items():
        if a in locked or b in locked or min(d[a],d[b])<4:continue
        j,l=hand[b,a]
        if j<i or n[i]@n[j]<.99999995:continue
        u=q[i].tolist();v=q[j].tolist()
        ring=(u[k:]+u[:k])[:3]+(v[l:]+v[:l])[:3]
        if len(set(ring))==6:pairs.append((i,j,ring))
    if not pairs:return
    i,j,r=map(np.array,zip(*pairs))
    ok=np.max(abs(((p[r]-p[r[:,0],None])*n[i,None]).sum(2)),axis=1)<2.8e-5
    for k in (1,2):
        x=np.roll(r,k,axis=1)
        out=x[:,[[0,1,2,3],[3,4,5,0]]]
        for h in np.flatnonzero(ok):
            a,b=x[h,0],x[h,3]
            if a in locked or b in locked or (a,b) in hand or max(d[a],d[b])>=8:continue
            yield [i[h],j[h]],out[h].tolist(),[],[int(a),int(b)],'turn'

def _contracts(q,d,locked,stars,free):
    for i,row in enumerate(q.tolist()):
        for k,a in enumerate(row):
            b,c,e=row[k-2],row[k-1],row[k-3]
            if free[a]!=2 or max(d[a],d[b])>8 or d[a]+d[b]>11 or locked.intersection(row):continue
            old=stars[a]|stars[b]
            if len(old)!=d[a]+d[b]-1:continue
            if min(d[c],d[e])<4:continue
            out=[[b if x==a else x for x in q[f].tolist()] for f in sorted(old) if f!=i]
            yield sorted(old),out,[a],[b],'merge'

def _one(p,q,lock,pressure,allow_motion,shrink,rotate):
    stars=defaultdict(set);hand={}
    for i,row in enumerate(q.tolist()):
        for k,a in enumerate(row):
            stars[a].add(i)
            hand[a,row[k-1]]=i,k
    d=np.bincount(q.ravel(),minlength=len(p))
    n,P,free=_constants(p,q,stars)
    val=_cost(p[q],n)
    bins=defaultdict(list)
    def add(item):
        old,new,erase,mobile,kind=item
        # Include the full original fan of the survivor even for rotations.
        if kind=='turn':
            mobile=[u for u in mobile if free[u]>0 and u not in lock] if allow_motion else []
            # Do not pull a feature through a fold. Tangent projections
            # affect a single movable vertex per bid.
            if mobile:
                mobile=[max(mobile,key=lambda i:free[i])]
                addrows=sorted(stars[mobile[0]]-set(old))
                old=old+addrows
                new=new+[q[i].tolist() for i in addrows]
        b=mobile[0] if mobile else new[0][0]
        if len(old)>14:return
        bins[len(old),len(new),kind, bool(mobile and free[b] and allow_motion)].append((old,new,erase,b))
    if rotate:
        for row in _turns(q,d,lock,hand,n,p):add(row)
    if shrink:
        for row in _contracts(q,d,lock,stars,free):add(row)
    bids=[]
    for (m,j,kind,movable),bucket in bins.items():
        for start in range(0,len(bucket),1500):
            old,new,erase,b=map(np.asarray,zip(*bucket[start:start+1500]))
            before=q[old]
            i=np.arange(len(b))
            z=before.reshape(len(b),-1)
            # Exact delta of valence energy on all touched vertices.
            if kind=='merge':
                a=erase[:,0]
                row=before[i,((before==a[:,None,None]).any(2)&(before==b[:,None,None]).any(2)).argmax(1)]
                adj=row[(row!=a[:,None])&(row!=b[:,None])].reshape(len(a),2)
                energy=_valence(d[a])+_valence(d[b])-_valence(d[a]+d[b]-2)
                energy+=(_valence(d[adj])-_valence(d[adj]-1)).sum(1)
                # All changed faces are in the tangent plane of a.
                ref=n[old][(before!=a[:,None,None]).all(2)|(before!=b[:,None,None]).all(2)].reshape(len(b),j,3)
                axes=ref
            else:
                def pair(r):return r[:,0][(r[:,0,:,None]==r[:,1,None,:]).any(2)].reshape(-1,2)
                u,w=pair(before),pair(new)
                energy=(_valence(d[u])-_valence(d[u]-1)+_valence(d[w])-_valence(d[w]+1)).sum(1)
                axes=n[old]
            pts=p[new]
            cost=_cost(pts,axes).sum(1)
            opt=p[b].copy()
            if movable:
                mask=(new==b[:,None,None])
                near=np.roll(mask,1,axis=2)|np.roll(mask,-1,axis=2)
                dx=pts-p[b,None,None]
                # Each admissible location depends on the *new* graph.
                step=(dx*near[...,None]).sum((1,2))/np.maximum(near.sum((1,2))[:,None],1)
                step=(P[b]@step[...,None])[...,0]
                radius=np.where(near,_norm(dx),np.inf).min((1,2))
                step*=np.minimum(1.,.76*radius/np.maximum(_norm(step),1.e-12))[:,None]
                for u in (.33,.94):
                    moved=(p[b]+u*step).astype('f').astype(float)
                    test=np.where(mask[...,None],moved[:,None,None],pts)
                    trial=_cost(test,axes).sum(1)
                    good=trial<cost
                    opt[good]=moved[good]
                    cost[good]=trial[good]
            gain=val[old].sum(1)-cost+energy+(m-j)*pressure
            for h in np.flatnonzero((gain>1.e-4)&(cost<1.e10)):
                bids.append((gain[h],old[h],new[h],b[h],opt[h],kind))
    active=np.ones(len(q),bool)
    used=set();moves=defaultdict(int);max_shift=0.
    for gain,idx,faces,b,point,kind in sorted(bids,key=lambda x:-x[0]):
        keys=q[idx].ravel().tolist()
        if used.intersection(keys):continue
        used.update(keys)
        q[idx[:len(faces)]]=faces
        active[idx[len(faces):]]=False
        shift=float(np.linalg.norm(p[b]-point))
        if shift:
            moves['joint']+=1
            moves['mobile_ridge' if free[b]==1 else 'mobile_plane']+=1
            max_shift=max(max_shift,shift)
            p[b]=point
        moves[kind]+=1
    return q[active],dict(moves,max_shift=max_shift,n=len(used))

def propose(p,q,rings,cap,rounds=12,motion=True,shrink=True,rotate=True):
    p=np.asarray(p,'f').astype(float)
    q=np.asarray(q,dtype=np.int64).copy()
    info=summary(p,q)
    chi=info['V']-info['Q']
    lock=set(int(k) for row in rings for k in row)
    seq=[]
    if shrink and rotate:
        from . import pockets
        q,stats=pockets.solve(p,q,rings,cap)
        seq.append(dict(pockets=stats,Q=len(q),merge=stats.get('drop',0)))
    for step in range(rounds):
        weight=4.7 if len(q)>cap else 1.4
        q,entry=_one(p,q,lock,weight,motion,shrink,rotate)
        if not entry['n']:break
        seq.append(dict(entry,Q=len(q)))
    keep,mapping=np.unique(q,return_inverse=True)
    Q=len(q);V=len(keep)
    need(V-Q==chi and Q+sum(row.get('merge',0) for row in seq)==info['Q'],'unplanned surgery')
    rec=dict(Q=Q,V=V,capQ=cap,before=info,history=seq,after=summary(p,q))
    need(rec['after']['charge']==info['charge']==4*chi,'valence charge drift')
    return rec,(p,keep,mapping,rings)

def emit(state):
    p,keep,mapping,rings=state
    q=mapping.reshape(-1,4)
    x=p[keep]
    updated=[np.searchsorted(keep,row).tolist() for row in rings]
    shell(x,q)
    return x,q,updated
