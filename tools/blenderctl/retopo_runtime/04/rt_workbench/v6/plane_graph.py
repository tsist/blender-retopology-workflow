"""All-chart contraction of ordered diagonals; the boundary is a hard constraint."""
from collections import defaultdict
import numpy as np
from ..game.planar import _axes
from ..v4.rewrite import summary
from ..regrid.source import need,shell
from ..regrid.construct import quality

def _charts(p,q):
    normal=_axes(p,q)
    flat=np.abs(((p[q]-p[q[:,0],None])*normal[:,None]).sum(2)).max(1)<1.e-6
    edge={(a,b):j for j,f in enumerate(q.tolist()) for a,b in zip(f,f[1:]+f[:1])}
    done=set()
    for j in np.flatnonzero(flat):
        if j in done: continue
        group=[int(j)];done.add(j)
        n=normal[j]; origin=p[q[j,0]]
        for i in group:
            f=q[i].tolist()
            for a,b in zip(f,f[1:]+f[:1]):
                k=edge[b,a]
                if k in done or not flat[k] or n@normal[k]<1-1.e-9:continue
                if abs((p[q[k]]-origin)@n).max()<1.e-6:
                    group.append(k);done.add(k)
        if 16<=len(group)<=650:yield np.array(sorted(group)),n

def _bids(f,free,locked,d):
    # Same-colour diagonals along a strip. Cost is the final degree vector,
    # never the sum of costs of isolated collapses, which overcounts poles.
    rows=f.tolist()
    twin={(a,b):(i,k) for i,r in enumerate(rows) for k,(a,b) in enumerate(zip(r,r[1:]+r[:1]))}
    seen=set()
    for j,row in enumerate(rows):
        for a0 in range(4):
            if not free[row[a0]]:continue
            if any(locked[x] for x in row):continue
            for step in (1,-1):
                a=a0;i=j
                erase=[]; keep=[]; changed=[]; drop=[]
                for depth in range(18):
                    g=rows[i];x=g[a];y=g[a-2];l=g[a-1];r=g[a-3]
                    if (not free[x] or x in keep or y in erase or x in erase or y in keep
                        or i in drop or any(locked[z] for z in g)):break
                    erase.append(x);keep.append(y);changed.extend((l,r));drop.append(i)
                    sig=tuple(sorted(zip(erase,keep)))
                    if sig not in seen:
                        seen.add(sig)
                        e=np.array(erase);k=np.array(keep)
                        dt=d.copy();dt[k]+=d[e]-2;dt[e]=0;np.subtract.at(dt,changed,1)
                        ids=np.unique(keep+changed)
                        if dt[ids].min()>=3 and dt[ids].max()<=max(6,d[ids].max()):
                            pole=int((dt[ids]!=4).sum()-(d[ids]!=4).sum()-(d[e]!=4).sum())
                            ene=int(((dt[ids]-4)**2).sum()-((d[ids]-4)**2).sum()-((d[e]-4)**2).sum())
                            if pole<=3 and ene<=10:
                                yield pole,ene,e,k,drop.copy()
                    # Follow across the side containing the target and the
                    # free vertex of the next row, keeping consistent bias.
                    u=g[(a+step)%4]
                    key=(y,u) if step==1 else (u,y)
                    if key not in twin: break
                    i,h=twin[key];a=(h+1)%4 if step==1 else h

def _defects(z,cell,slack,cap):
    # Oriented angle at center b and length ratio for every ordered edge pair.
    x=z[cell]
    u=np.roll(x,-1,axis=-2)-x
    n=np.linalg.norm(u,axis=-1)
    v=np.roll(u,-1,axis=-2)
    cross=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    turn=cross-slack*n*np.roll(n,-1,axis=-1)
    ratio=n.max(-1)-cap*n.min(-1)
    return u,n,turn,ratio

def _project(z,cell,free,iterations,slack=.060,cap=19.55):
    # Joint Jacobi projection on all active corner inequalities. Each sweep
    # recomputes the active set on the complete chart, not an extracted disk.
    for j in range(iterations+1):
        u,n,a,r=_defects(z,cell,slack,cap)
        if j==iterations or (a.min()>=0 and r.max()<=0):break
        row,k=np.where(a<0)
        move=np.zeros_like(z);count=np.zeros(len(z))
        if len(row):
            ids=cell[row[:,None],(k[:,None]+np.arange(3))%4]
            left=u[row,k];right=u[row,(k+1)%4]
            # grad of cross(b-a,c-b) in a,b,c.
            g=np.stack((right,-(left+right),left),axis=1)[:,:,::-1]*[-1,1]
            g*=free[ids,None]
            w=1.08*(-a[row,k]+.004*n[row,k]*n[row,(k+1)%4])/np.maximum((g*g).sum((1,2)),1.e-20)
            np.add.at(move,ids,g*w[:,None,None])
            np.add.at(count,ids,1)
        row=np.flatnonzero(r>0)
        if len(row):
            lo=n[row].argmin(1);hi=n[row].argmax(1)
            ids=cell[row[:,None],np.stack([lo,(lo+1)%4,hi,(hi+1)%4],1)]
            l=u[row,lo]/np.maximum(n[row,lo,None],1.e-12)
            h=u[row,hi]/np.maximum(n[row,hi,None],1.e-12)
            g=np.stack((-cap*l,cap*l,h,-h),1)*free[ids,None]
            w=1.05*r[row]/np.maximum((g*g).sum((1,2)),1.e-20)
            np.add.at(move,ids,g*w[:,None,None]);np.add.at(count,ids,1)
        z+=move/np.maximum(1,count[:,None])
    return a.min(1),r

def _solve(p,f,free,lock,d,n):
    tangent=np.cross(n,np.eye(3)[abs(n).argmin()])
    tangent/=np.linalg.norm(tangent)
    basis=np.stack([tangent,np.cross(n,tangent)],axis=1)
    origin=p[0].copy()
    z=(p-origin)@basis
    free=free&~lock
    bid=[]
    for pole,ene,e,k,dead in _bids(f,free,lock,d):
        remap=np.arange(len(p));remap[e]=k
        g=remap[f]
        valid=np.ones(len(g),bool);valid[dead]=False
        g=g[valid]
        if np.any(np.diff(np.sort(g,axis=1),axis=1)==0):continue
        u,w,a,r=_defects(z,g,.054,19.98)
        # All anchored corners must be feasible before allocating a sweep.
        fi=~free[g]
        if np.any((a<0)&fi&np.roll(fi,-1,1)&np.roll(fi,-2,1)):continue
        if np.any((r>0)&fi.all(1)):continue
        energy=(a<0).sum()+(r>0).sum()
        bid.append((pole*.73+ene*.19+energy*.39-len(e)*1.6,g,e,k,pole))
    if not bid:return None
    batch=sorted(bid,key=lambda a:a[0])[:32]
    off=np.arange(len(batch))*len(p)
    start=np.cumsum([0]+[len(row[1]) for row in batch])
    cells=np.concatenate([row[1]+s for row,s in zip(batch,off)])
    x=np.tile(z,(len(batch),1))
    for pos,(_,g,e,k,pole) in enumerate(batch):
        h=free[k]
        x[k[h]+off[pos]]=.5*(z[e[h]]+z[k[h]])
    a,r=_project(x,cells,np.tile(free,len(batch)),16)
    output=[]
    for i,(price,g,e,k,pole) in enumerate(batch):
        if a[start[i]:start[i+1]].min()<-1.e-3 or r[start[i]:start[i+1]].max()>.014:continue
        h=p.copy()
        h[free]=(origin+x[off[i]:off[i]+len(p)][free]@basis.T).astype('f')
        angles,rat=quality(h,g)
        if angles.min()<3.17 or angles.max()>176.83 or rat.max()>19.95:continue
        deg=np.bincount(g.ravel(),minlength=len(p))
        edges=np.concatenate([g[:,:,None],np.roll(g,-1,1)[:,:,None]],2).reshape(-1,2)
        if len(np.unique(edges,axis=0))!=len(edges):continue
        output.append((price+.2*rat.max(),h,g,pole))
    return min(output,key=lambda row:row[0])[1:] if output else None

def condense(p,q,rings,reserve=0):
    lock=np.zeros(len(p),bool)
    for r in rings:lock[r]=True
    d=np.bincount(q.ravel(),minlength=len(p))
    active=np.ones(len(q),bool)
    p=p.copy();q=q.copy()
    log=[]
    for ids,n in sorted(_charts(p,q),key=lambda row:-len(row[0]))[:4]:
        key,back=np.unique(q[ids],return_inverse=True)
        f=back.reshape(-1,4)
        outside=d[key]-np.bincount(f.ravel(),minlength=len(key))
        free=outside==0
        if free.sum()<4:continue
        h=p[key].copy();start=summary(h,f)
        if start['extreme'] or start['worst']>30:continue
        best=None;guarded=None;delta=0;record=[]
        for j in range(38):
            if j and j%4==0:
                f=_balance(h,f,lock[key],outside,n)
            deg=outside+np.bincount(f.ravel(),minlength=len(h))
            answer=_solve(h,f,free,lock[key],deg,n)
            if answer is None:break
            h,f,change=answer
            delta=int(np.sum((deg>0)&(deg!=4))-np.sum(d[key]!=4))+int(change)
            record.append([len(f),delta])
            if delta<=0:best=(h,f.copy(),delta)
            if delta<=-reserve:guarded=(h,f.copy(),delta)
        final=_balance(h,f.copy(),lock[key],outside,n)
        balance=outside+np.bincount(final.ravel(),minlength=len(h))
        delta=int(np.sum((balance!=4)&(balance>0))-np.sum(d[key]!=4))
        if delta<=0 and len(final)<len(ids):best=(h,final,delta)
        if reserve>0 and guarded is not None and (best is None or best[2]>-reserve):
            best=guarded
        if best is not None:
            bh,bf,_=best
            bf=_balance(bh,bf.copy(),lock[key],outside,n)
            balance=outside+np.bincount(bf.ravel(),minlength=len(h))
            best=(bh,bf,int(np.sum((balance!=4)&(balance>0))-np.sum(d[key]!=4)))
        row=dict(domain=len(ids),inside=int(free.sum()),steps=record)
        log.append(row)
        if best is None:continue
        h,f,delta=best
        h=_fair(h,f,free&~lock[key],n)
        p[key]=h;q[ids[:len(f)]]=key[f];active[ids[len(f):]]=False
        d[key]=outside+np.bincount(f.ravel(),minlength=len(h))
        reserve=max(0,reserve+delta)
        row.update(new=len(f),pole_delta=delta)
    keep,remap=np.unique(q[active],return_inverse=True)
    return p[keep],remap.reshape(-1,4),[np.searchsorted(keep,row).tolist() for row in rings],log

def _balance(p,f,fixed,extra,n):
    # Resolve degree surplus on the remaining chart via disjoint turns of
    # adjacent quads, preserving both global coordinate and boundary lists.
    for _ in range(6):
        d=np.bincount(f.ravel(),minlength=len(p))+extra
        pairs={}
        charts=[]
        for i,g in enumerate(f.tolist()):
            for k,(a,b) in enumerate(zip(g,g[1:]+g[:1])):
                if (b,a) not in pairs:
                    pairs[a,b]=(i,(g+g)[k:k+4])
                    continue
                j,h=pairs[b,a]
                if min(d[a],d[b])<4 or max(d[a],d[b])<=4:continue
                outer=(g+g)[k+1:k+4]+[a]+h[2:]
                if len(set(outer))!=6 or fixed[outer].any():continue
                for step in (1,2):
                    v0=outer[step];v1=outer[step+3]
                    deg=d[[a,b,v0,v1]]
                    after=deg+[-1,-1,1,1]
                    delta=(deg!=4).sum()-(after!=4).sum()
                    sq=((deg-4)**2).sum()-((after-4)**2).sum()
                    if delta<0 or sq<0 or (delta==0 and sq<=0):continue
                    v=(outer*2)[step:step+6]
                    charts.append((i,j,delta+sq*.12,[v[:4],v[3:]+v[:1]]))
        if not charts:break
        g=np.array([t[-1] for t in charts]).reshape(-1,4)
        ang,ratio=quality(p,g)
        good=(ang.min(1)>3.6)&(ang.max(1)<176.4)&(ratio<19.4)&(_axes(p,g)@n>.99999)
        order=sorted(np.flatnonzero(good.reshape(-1,2).all(1)),key=lambda j:-charts[j][2])
        used=set()
        for k in order:
            i,j,_,v=charts[k]
            group=set(v[0]+v[1])
            if group&used:continue
            used.update(group);f[[i,j]]=v
        if not used:break
    return f

def _fair(p,f,free,n):
    # Elastic continuation with fixed perimeter and exact acceptance on
    # rounded coordinates. Rank by aggregate angular and stretch margins.
    tangent=np.cross(n,np.eye(3)[abs(n).argmin()])
    tangent/=np.linalg.norm(tangent)
    basis=np.stack([tangent,np.cross(n,tangent)],axis=1)
    z=(p-p[0])@basis
    def cost(h):
        a,r=quality(h,f)
        margin=np.minimum(a,180-a)
        if margin.min()<3.3 or r.max()>19.8 or (_axes(h,f)@n).min()<.99999:return np.inf
        return (1/np.maximum(.01,margin)**2).sum()+.002*(np.maximum(0.,r-12)**2).sum()
    candidates=[(cost(p),p)]
    for s,r in ((.12,16.),(.195,13.)):
        _project(z,f,free,26,s,r)
        trial=p.copy()
        trial[free]=(p[0]+z[free]@basis.T).astype('f')
        candidates.append((cost(trial),trial))
    return min(candidates,key=lambda item:item[0])[1]
