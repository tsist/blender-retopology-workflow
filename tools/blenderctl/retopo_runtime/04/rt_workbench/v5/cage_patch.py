"""Retile polygonal support disks with an elastic internal boundary.

Strictly planar parts only. Search over connected disk perimeters, including
patches that follow a collapsing tip away from its nearest planar neighbours.
"""
from collections import Counter,defaultdict
import numpy as np
from ..v4.pockets import _outline
from ..v4.rewrite import _constants
from ..regrid.construct import quality
from ..game.planar import _axes

def defects(x,n):
    u=np.roll(x,-1,-2)-x
    w=np.linalg.norm(u,axis=-1)
    d=(np.cross(u,np.roll(u,-1,-2))*n).sum(-1)
    t=d/np.maximum(w*np.roll(w,-1,-1),1.e-15)
    return t.min(-1),w.max(-1)/np.maximum(w.min(-1),1.e-12)

def sector_cost(x,n):
    s,r=defects(x,n)
    bad=(s<.054)|(r>29.97)
    return np.where(bad,1.e12,.02*r+.33/np.maximum(.003,s)+13*(r>19.65)+.2*np.maximum(r-17.,0.)**2)

def patch_quality(x,n):
    return sector_cost(x,n).sum(-1)

def _tutte(boundary,faces,w):
    # Prescribe uniform tension on interior links and independent boundary springs.
    n=len(boundary)
    k=int(faces.max())+1-n
    edges={(min(i,j),max(i,j))for row in faces.tolist() for i,j in zip(row,row[1:]+row[:1]) if max(i,j)>=n}
    A=np.zeros((len(w),k,k));B=np.zeros((len(w),k,3))
    for i,j in sorted(edges):
        if i<n:
            A[:,j-n,j-n]+=w
            B[:,j-n]+=w[:,None]*boundary[i]
        else:
            i-=n;j-=n
            A[:,i,i]+=1;A[:,j,j]+=1
            A[:,i,j]-=1;A[:,j,i]-=1
    return np.linalg.solve(A,B)

def _fan(x,normal):
    n=len(x)
    if not (6<=n<=16):return
    face=np.array([[i,(i+1)%n,(i+2)%n,n]for i in range(0,n,2)])
    x0=x.mean(0)
    # Sample the joint of the sectors inside the triangle hull of visible chords.
    pair=x[:,None]+x[None,:]-2*x0
    sample=(x0+pair.reshape(-1,3)[:,None]*[.11,.11,.11]).reshape(-1,3)
    sample=np.vstack([x0,sample,x0+1.95*(sample-x0),x0+3.2*(sample-x0)])
    for k in (0,1):
        f=face.copy();f[:,:3]=(f[:,:3]+k)%n
        z=np.empty((len(sample),n+1,3));z[:,:n]=x;z[:,n]=sample
        score=patch_quality(z[:,f],normal)
        i=score.argmin()
        if score[i]<1.e11:yield score[i],z[i,n:],f

def _shell(x,normal):
    n=len(x)
    if n<6:return
    outer=np.array([[i,(i+1)%n,n+(i+1)%n,n+i]for i in range(n)])
    inner=np.array([[(i+n-1)%n,i,i+1,i+2]if i==0 else [(-i-1)%n,(-i)%n,i+1,i+2] for i in range(n//2-1)])
    # A perimeter strip is connected to the joints of different diagonal paths.
    # Solve the block harmonic equations for each connectivity, retaining the
    # complete external boundary. No corner or interior knot is prescribed.
    w=np.array([.14,.4,1.,2.5,6.])
    trials=[]
    for roll in range(n//2):
        f=np.vstack([outer,(inner+roll)%n+n])
        c=_tutte(x,f,w)
        z=np.empty((len(c),2*n,3));z[:,:n]=x;z[:,n:]=c
        score=patch_quality(z[:,f],normal)
        i=score.argmin()
        if score[i]<1.e11:trials.append((score[i],c[i],f))
    if trials:yield min(trials,key=lambda a:a[0])

def _chain(q):
    directed={(u,v):i for i,row in enumerate(q.tolist())for u,v in zip(row,row[1:]+row[:1])}
    return [[directed[v,u] for u,v in zip(row,row[1:]+row[:1])] for row in q.tolist()]

def _disks(seed,adj,allowed,limit):
    seen={frozenset([seed])}; todo=[next(iter(seen))]
    for disk in todo:
        edge={j for i in disk for j in adj[i] if allowed[j]}-disk
        yield sorted(disk)
        if len(disk)==limit:continue
        for j in sorted(edge):
            proposal=disk|{j}
            if proposal in seen:continue
            seen.add(proposal)
            if len(todo)<65:todo.append(proposal)

def _try(p,q,seed,guards,credit,adj,d,mode):
    n=_axes(p,q)
    normal=n[seed]
    allowed=(n@normal>.99999998)&(np.abs((p[q]-p[q[seed,0]])@normal).max(1)<.000017)
    if guards:allowed&=~np.isin(q,list(guards)).any(1)
    if not allowed[seed]:return
    s,r=defects(p[q],n[:,None,:])
    ans=None
    for rows in _disks(seed,adj,allowed,10):
        loop=_outline(q[rows].tolist())
        if not loop or not (6<=len(loop)<=20):continue
        N=len(loop)
        if N%2:continue
        keep=np.array(loop);before=Counter(q[rows].ravel().tolist())
        erase=set(before)-set(loop)
        if any(d[i]!=before[i] for i in erase):continue
        base=d[keep]-[before[x] for x in loop]
        if np.any(base<1):continue
        src=p[keep]
        penalty=int(((s[rows]<.05234)|(r[rows]>30.)).sum())*180+int((r[rows]>20.).sum())*25
        for method in (_fan,_shell):
            if method==_shell and (mode=='star' or N-len(erase)>credit):continue
            for score,pts,idx in method(src,normal):
                # The boundary incidence, not just the patch valence, controls acceptance.
                v=np.bincount(idx.ravel())
                v[:N]+=base
                if v.min()<3 or v.max()>max(d.max(),7):continue
                price=len(pts)-len(erase)
                if price>credit or len(idx)!=len(rows)+price:continue
                pts=pts.astype('f').astype(float)
                outp=np.vstack([src,pts])
                score=patch_quality(outp[idx],normal)
                bid=penalty-1.1*price-score-.33*np.sum((v-4)**2)
                if bid<=0 or (ans and bid<=ans[0]):continue
                face=np.r_[keep,np.arange(len(pts))+len(p)][idx]
                ans=bid,rows,pts,face
    return ans

def improve(x,f,rings,mode='full'):
    p=x.copy();q=f.copy()
    guards={u for a in rings for u in a}
    credit=min(175,max(12,int(len(f)*.083)))
    stats=[]
    wanted=set()
    for step in range(16):
        a,b=quality(p,q)
        poor=(a.min(1)<3.01)|(a.max(1)>176.99)|(b>29.98)
        if not poor.any():break
        adj=_chain(q)
        d=np.bincount(q.ravel(),minlength=len(p))
        pending=sorted(np.flatnonzero(poor),key=lambda i:-b[i])
        for seed in pending[:24]:
            mark=tuple(q[seed])
            if mark in wanted:continue
            wanted.add(mark)
            result=_try(p,q,seed,guards,credit,adj,d,mode)
            if not result:continue
            _,rows,pts,face=result
            stats.append([len(rows),len(pts),len(face)])
            credit-=len(face)-len(rows)
            p=np.vstack([p,pts]);q=np.vstack([np.delete(q,rows,0),face])
            break
        else:break
    return p,q,stats
