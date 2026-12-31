"""Resolve long faces by paired cuts laid out on the whole surface dual."""
from heapq import heappush,heappop
import numpy as np
from ..game.planar import _axes
from ..regrid.construct import quality
from ..v4.rewrite import summary

def _across(face,left,right,mid,centre):
    # For an adjacent-edge turn, use the triangle of the two shared
    # midpoints and the opposite corner. No T junction and no folded ear.
    offset=left if (right-left)%4==1 or (right-left)%4==2 else right
    a,b,c,d=(face+face)[offset:offset+4]
    x=mid(a,b)
    if (right-left)%4==2:
        y=mid(c,d)
        return [[a,x,y,d],[x,b,c,y]]
    y=mid(b,c);m=centre(x,y,d)
    return [[x,b,y,m],[y,c,d,m],[d,a,x,m]]

def _route(p,q,mask,seed,axis,budget,degree):
    rows=q.tolist()
    edges={(a,b):(i,k) for i,row in enumerate(rows) for k,(a,b) in enumerate(zip(row,row[1:]+row[:1]))}
    def twin(i,k):return edges[rows[i][(k+1)%4],rows[i][k]]
    paths=[(0.,seed,axis,0,[])]
    seen={}
    while paths:
        cost,i,k,spend,hops=heappop(paths)
        if i==seed and hops:
            if k==axis:return hops
            continue
        if (i,k) in seen or not mask[i]:continue
        seen[i,k]=cost
        for h in (2,1,3):
            if not hops and h!=2:continue
            j=(k+h)%4
            extra=1 if h==2 else 2
            if spend+extra>budget:continue
            # Evaluate the complete trial split at float32 even during search.
            row=rows[i]
            if h!=2 and degree[row[((k if h==1 else j)+3)%4]]>=7:continue
            pts=p[row].tolist()
            def add(point):
                pts.append(np.array(point,'f').tolist())
                return len(pts)-1
            g=_across([0,1,2,3],k,j,lambda a,b:add((np.array(pts[a])+pts[b])*.5),
                lambda a,b,c:add((np.array(pts[a])+pts[b]+pts[c])/3))
            ang,ratio=quality(np.array(pts),np.array(g))
            if ang.min()<3.25 or ang.max()>176.75 or ratio.max()>19.65:continue
            z,w=twin(i,j)
            if z!=seed and (not mask[z] or any(t[0]==z for t in hops)):continue
            if z==seed and w!=axis:continue
            weight=extra+ratio.max()*.04+(1.4 if h!=2 else 0.)
            heappush(paths,(cost+weight,z,w,spend+extra,hops+[(i,k,j)]))

def route(p,q,rings,budget,poles,quote=False):
    if budget<6:return p,q,None
    n=_axes(p,q)
    mask=(abs(np.sum((p[q]-p[q[:,0],None])*n[:,None],2)).max(1)<8.e-6)
    if rings:mask &= ~np.isin(q,np.concatenate(rings)).any(1)
    a,r=quality(p,q)
    seed=int(r.argmax())
    if not mask[seed] or r[seed]<=20:return p,q,None
    lengths=np.linalg.norm(np.roll(p[q[seed]],-1,0)-p[q[seed]],axis=1)
    d=np.bincount(q.ravel(),minlength=len(p))
    path=_route(p,q,mask,seed,int(lengths.argmax()),min(budget,22),d)
    if not path:return p,q,dict(reason='no closed split',limit=budget)
    if quote:
        # Account for new trivalent turns and altered opposite corners
        # before selecting how much to spend on coarsening the flat charts.
        w=d.copy()
        turns=0
        for i,k,j in path:
            if (j-k)%4==2:continue
            idx=k if (j-k)%4==1 else j
            w[q[i,idx-1]]+=1
            turns+=1
        return p,q,dict(turns=turns,added=len(path)+turns,
                        reserve=max(0,int((w!=4).sum()-(d!=4).sum())+turns))
    coords=p.tolist();keys={};parts=[]
    def vertex(x):
        coords.append(np.array(x,'f').tolist())
        return len(coords)-1
    def mid(a,b):
        key=min(a,b),max(a,b)
        if key not in keys:keys[key]=vertex((p[a]+p[b])*.5)
        return keys[key]
    for i,k,j in path:
        parts.extend(_across(q[i].tolist(),k,j,mid,lambda a,b,c:vertex((np.array(coords[a])+coords[b]+coords[c])/3)))
    mask=np.ones(len(q),bool)
    mask[[i for i,_,_ in path]]=False
    h=np.array(coords);g=np.vstack([q[mask],parts])
    record=dict(added=len(g)-len(q),path=len(path),target=float(r[seed]),split=summary(h,g))
    if record['split']['pole']>poles:return p,q,dict(record,reason='pole budget')
    return h,g,record
