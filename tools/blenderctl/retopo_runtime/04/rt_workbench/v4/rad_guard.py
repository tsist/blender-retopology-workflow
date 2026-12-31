"""Adaptive knot insertion across both sides of a ruled rim and bevel."""
import numpy as np
from ..regrid import layout,regions
from ..regrid.source import need
from ..v2 import chords

def _trace(points,path):
    edge=np.diff(path,axis=0)
    delta=points[:,None]-path[:-1]
    t=np.clip((delta*edge).sum(-1)/np.maximum((edge*edge).sum(-1),1.e-14),0.,1.)
    k=np.linalg.norm(delta-t[:,:,None]*edge,axis=2).argmin(1)
    return path[k]+edge[k]*t[np.arange(len(k)),k,None]

def _critical(g,probes):
    keys=[k for k in g.patches if g.labels[k[0]] in ('perimeter','recess-wall','recess-bevel','stepped-bore')]
    if not keys:return []
    P,Q=layout.weld([g.patches[k] for k in keys])
    zones={i for k in keys for j in k for i in g.faces[j]}
    rows=[(o,d,target)for o,d,target,i in probes if i in zones and abs(d[2])<.1]
    hits=[]
    for shift in (0,1):
        tri=np.roll(Q,shift,axis=1)[:,[0,1,2,0,2,3]].reshape(-1,3)
        mesh=chords._planes(P,tri)
        for o,d,ref in rows:
            t,_=chords._intersections(mesh,o,d,ref[0]-.05,ref[1]+.05)
            if len(t)!=2:continue
            err=t-ref
            if max(abs(err).max(),abs(err[1]-err[0]))>.00995:hits.extend(o+t[:,None]*d)
    return hits

def _reissue(g,key,hits,probes):
    # The original panel contract has two vertical chains and a longer
    # bevel, sharing all but the two fan endpoints. Follow actual incidence
    # rather than relying on the order in the face buffer.
    P,Q=g.patches[key]
    edges=sorted({u for k in key for u in g.edges[k] if len(g.get(u))>4},
                 key=lambda u:float(g.get(u)[:,2].mean()))
    if len(edges)!=3:return {}
    A,B,C=[g.get(u) for u in edges]
    m=len(A)
    if len(B)!=m or len(C)!=m+2:return {}
    lines=[];index=[]
    for T in (A,B,C):
        row=T if regions.dist(T[0],A[0])<regions.dist(T[-1],A[0]) else T[::-1]
        ids=regions.dist(P[:,None],row).argmin(0)
        need(regions.dist(P[ids],row).max()<1.e-5,'inconsistent rim trace')
        lines.append(row);index.append(ids)
    A,B,C=lines
    pts=np.asarray(hits)
    dist=regions.dist(A[:,None,:2],pts[None,:,:2])
    near=dist.argmin(0)
    gap=regions.dist(A[1:],A[:-1])
    active=set()
    for i,j in enumerate(near):
        if j<2 or j>m-3:continue
        h=pts[i]
        if h[2]<A[j,2]-.0001 or h[2]>B[j,2]+.0001:continue
        if dist[j,i]>max(gap[j-1:j+1])*.6:continue
        if regions.dist(_trace(h[None,:2],A[:,:2])[0],h[:2])>.0001:continue
        active.add(int(j))
    if not active:return {}
    split={i for j in active for i in (j-1,j)}
    # A split arrives at *both* planar supports. Preserve their two
    # parities even when overlapping trigger neighborhoods merge.
    if len(split)%2:
        spare=set(range(1,m-2))-split
        need(spare,"no redundant span for a balanced transition")
        split.add(min(spare,key=lambda i:(min(abs(i-j) for j in split),-gap[i],i)))
    # Reissue the same number of ports to both adjacent planar regions.
    expanded=[]
    points=P.tolist()
    chains=[]
    for u,row,idx,offset in zip(edges,lines,index,[0,0,1]):
        raw=g.raw(u);change=sorted(x+offset for x in active)
        trace=_trace(row[change],raw)
        for x,pos in zip(change,trace):points[idx[x]]=pos.tolist()
        ids=[]
        for i,j in enumerate(idx):
            ids.append(j)
            if i-offset in split:
                mid=(row[i]+row[i+1])*.5
                ids.append(len(points))
                points.append(_trace(mid[None],raw)[0].tolist())
        expanded.append(ids)
    P1=np.array(points)
    order={tuple(sorted((a,b))):k for k,q in enumerate(Q.tolist()) for a,b in zip(q,q[1:]+q[:1])}
    cut=set();fresh=[]
    for i in sorted(split):
        for h in range(2):
            v=index[h];w=index[h+1]
            pos=order[tuple(sorted((v[i],v[i+1])))]
            old=Q[pos].tolist()
            corners=[v[i],v[i+1],w[i+1+h],w[i+h]]
            need(set(corners)==set(old),'discontinuous ruled rim')
            cut.add(pos)
            k=old.index(corners[0])
            reverse=old[(k+1)%4]!=corners[1]
            l=expanded[h];r=expanded[h+1]
            start=l.index(v[i])
            for j in (start,start+1):
                q=[l[j],l[j+1],r[j+1+h],r[j+h]]
                if reverse:q=q[::-1]
                if k%2!=int(reverse):q=q[1:]+q[:1]
                fresh.append(q)
    q=np.vstack((np.delete(Q,sorted(cut),0),fresh))
    # The contact lines are independent of planar topology. Correct the
    # new angular stations jointly, imposing identical top/base coordinates.
    arcs=np.array(expanded[:2]).T
    near=sorted(set(expanded[0].index(int(index[0][k])) for k in active))
    free=np.unique(np.ravel(np.array(near)[:,None]+np.arange(-2,3)))
    _correct(g,key,P1,q,arcs,free,probes)
    for u,ids in zip(edges,expanded):
        p=P1[ids]
        if regions.dist(p[0],g.get(u)[0])>.0001:p=p[::-1].copy()
        g.target[u]=p
    g.patches[key]=(P1,q)
    return dict(contact_knots=sorted(active),inserted=sorted(split),delta=len(q)-len(Q))

def condition(g,probes):
    hits=_critical(g,probes)
    if not hits:return []
    return [_reissue(g,key,hits,probes) for key in list(g.patches) if g.labels[key[0]]=='perimeter']


def _correct(g,key,P,q,arcs,free,probes):
    keys=[k for k in g.patches if k!=key and g.labels[k[0]] in ('recess-wall','recess-bevel','stepped-bore')]
    other,f=layout.weld([g.patches[k] for k in keys])
    zones={i for k in keys+[key] for j in k for i in g.faces[j]}
    rows=[(o,d,target)for o,d,target,i in probes if i in zones and abs(d[2])<.1]
    ids=arcs[free]
    labels=np.full(len(P)+len(other),-1)
    labels[ids]=np.arange(len(ids))[:,None]
    initial=P[ids[:,0],:2].copy()
    edge=min((u for k in key for u in g.edges[k] if len(g.get(u))>4),key=lambda u:g.get(u)[:,2].mean())
    src=g.raw(edge)[:,:2]
    for _ in range(8):
        A=[];C=[]
        for shift in (0,1):
            tri=np.roll(np.vstack((q,f+len(P))),shift,axis=1)[:,[0,1,2,0,2,3]].reshape(-1,3)
            a,n,u,w,_=chords._planes(np.vstack((P,other)),tri)
            for o,d,ref in rows:
                den=n@d
                t=chords._dot(a-o,n)/np.where(abs(den)>1.e-10,den,1.)
                k=np.flatnonzero((abs(den)>.1)&((abs(t-ref[0])<.05)|(abs(t-ref[1])<.05)))
                z=o+t[k,None]*d-a[k]
                b,c=chords._dot(u[k],z),chords._dot(w[k],z)
                weights=np.column_stack((1-b-c,b,c))
                valid=np.flatnonzero(weights.min(1)>=-1.e-8)
                if len(valid)!=2:continue
                order=valid[np.argsort(t[k[valid]])]
                k=k[order]
                res=t[k]-ref
                if abs(res).max()>.05:continue
                grad=weights[order,:,None]*(n[k,:2]/den[k,None])[:,None]
                mat=np.zeros((2,len(ids)+1,2))
                np.add.at(mat,(np.arange(2)[:,None],labels[tri[k]]),grad)
                mat=mat[:,:-1].reshape(2,-1)
                A.extend([mat[0],mat[1],mat[1]-mat[0]])
                C.extend([res[0],res[1],res[1]-res[0]])
        # Radii are handled by the axial system; open walls use full
        # source and candidate rail distances in both directions.
        path=P[arcs[:,0],:2]
        knots=labels[arcs[:,0]]
        for x,y in ((path,src),(src,path)):
            step=np.diff(y,axis=0)
            delta=x[:,None]-y[:-1]
            h=np.clip((delta*step).sum(2)/(step*step).sum(1),0.,1.)
            u=delta-h[:,:,None]*step
            j=np.linalg.norm(u,axis=2).argmin(1)
            row=np.arange(len(x));res=u[row,j]
            length=np.linalg.norm(res,axis=1)
            normal=res/np.maximum(length[:,None],1.e-10)
            mat=np.zeros((len(x),len(ids)+1,2))
            if x is path:mat[row,knots]=normal
            else:
                w=h[row,j,None]
                mat[row,knots[j]]+=normal*(w-1)
                mat[row,knots[j+1]]-=normal*w
            A.extend(mat[:,:-1].reshape(len(x),-1));C.extend(length)
        if not A or max(abs(np.array(C)))<.00985:break
        A=np.asarray(A);C=np.array(C)
        delta=np.zeros(A.shape[1])
        for j in range(20):
            bad=np.flatnonzero(abs(C+A@delta)>.00975)
            if not len(bad):break
            for i in bad:
                r=C[i]+A[i]@delta
                delta+=(max(-.00965,min(.00965,r))-r)*A[i]/max(A[i]@A[i],1.e-12)
        P[ids,:2]+=delta.reshape(-1,1,2)
        need(regions.dist(P[ids[:,0],:2],initial).max()<.02,'large wall correction')
