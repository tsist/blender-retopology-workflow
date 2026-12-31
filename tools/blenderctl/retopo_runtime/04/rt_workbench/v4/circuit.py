"""Redistribute slender planar transition cells by a closed dual walk.

Nodes are directed entries into actual faces, labelled by a *physical*
edge knot shared across sides. A turn must buy its interior Steiner point.
The other incident face of every cut is in the walk, including at a crease.
"""
import heapq
import numpy as np
from ..game.planar import _axes,_cost
from ..regrid.construct import quality
from ..regrid.source import need

def _options(p,q,flat,lock):
    ids=np.flatnonzero(flat)
    n=_axes(p,q)[ids]
    arcs={}
    for k in range(4):
        for step in (1,2) if k<2 else (1,):
            row=np.roll(q[ids],-k,axis=1)
            x=p[row]
            pos=(x[:,0]+x[:,1])*.5
            pos2=(x[:,step]+x[:,step+1])*.5
            if step==2:
                # A cross-cut can slide together on both sides.
                test=[]
                for ratio in (.5,.32,.68):
                    h=x[:,0]*(1-ratio)+x[:,1]*ratio
                    j=x[:,3]*(1-ratio)+x[:,2]*ratio
                    pair=np.stack([np.stack((x[:,0],h,j,x[:,3]),1),np.stack((h,x[:,1],x[:,2],j),1)],1)
                    test.append((_cost(pair,n[:,None]).sum(1),ratio))
                best=np.stack([a for a,r in test],1).argmin(1)
                for r,(cost,val) in enumerate(test):
                    for j in np.flatnonzero((cost<9)&((best==r)|(r==0))):
                        a,c,d,e=map(int,row[j])
                        if {a,c,d,e}&lock:continue
                        t=round(val*100)
                        arcs[int(ids[j]),k,t,(k+step)%4,100-t]=float(cost[j]),None
            else:
                # Place the joint vertex by minimizing the signed scaled
                # Jacobian penalty of all three sectors.
                center=np.zeros_like(pos)
                low=np.full(len(x),1.e15)
                for u in (.31,.46,.62):
                    H=x[:,1]+u*(x[:,3]-x[:,1])
                    three=np.stack([np.stack(t,1) for t in ((x[:,0],pos,H,x[:,3]),(pos,x[:,1],pos2,H),(H,pos2,x[:,2],x[:,3]))],1)
                    c=_cost(three,n[:,None]).sum(1)
                    good=c<low
                    low[good]=c[good];center[good]=H[good]
                for j in np.flatnonzero(low<12):
                    if set(row[j,:3])&lock:continue
                    arcs[int(ids[j]),k,50,(k+step)%4,50]=float(low[j]),center[j].copy()
    return arcs

def _walk(seed,adj,opposite,occupied):
    i,a,u,b,w=seed
    start=opposite[i,b]+(100-w,)
    goal=(i,a,u)
    todo=[(0.,start)];parent={start:None}
    dist={start:0.}
    while todo:
        cost,v=heapq.heappop(todo)
        if dist[v]<cost:continue
        if v==goal:
            result=[seed]
            used={i}
            while parent[v]:
                v,arc=parent[v]
                if v[0] in used:return
                used.add(v[0])
                result.append(arc)
            return result
        if v[0]==i or v[0] in occupied or cost>19:continue
        for toll,key,k,s in adj.get(v,()):
            dst=opposite[v[0],k]+(100-s,)
            new=cost+toll
            if new>=dist.get(dst,1.e12):continue
            dist[dst]=new;parent[dst]=(v,key)
            heapq.heappush(todo,(new,dst))

def solve(p,q,rings,credit):
    n=_axes(p,q)
    flat=np.max(np.abs(((p[q]-p[q[:,0],None])*n[:,None]).sum(2)),1)<2.7e-5
    a,b=quality(p,q)
    lock={v for r in rings for v in r}
    start=np.flatnonzero(flat&(b>20))
    if not len(start) or credit<3:return p,q,{}
    table=q.tolist()
    hand={(x,row[(k+1)%4]):(i,k) for i,row in enumerate(table) for k,x in enumerate(row)}
    opposite={key:hand[y,x] for (x,y),key in hand.items()}
    arcs=_options(p,q,flat,lock)
    adj={};seeds={}
    for key,(cost,C) in arcs.items():
        i,x,u,y,w=key
        price=(1+int(C is not None))*(.3 if b[i]>20 else 1.)+.045*cost
        adj.setdefault((i,x,u),[]).append((price,key,y,w))
        adj.setdefault((i,y,w),[]).append((price,key,x,u))
        if b[i]>20:seeds.setdefault(i,[]).append(key)
    used=set();made=[];pieces=[];log=[]
    for i in start[np.argsort(-b[start])]:
        if i in used:continue
        best=None
        for key in seeds.get(i,[]):
            path=_walk(key,adj,opposite,used)
            if not path:continue
            charge=sum(1+(arcs[e][1] is not None) for e in path)
            if len(made)+charge>credit:continue
            value=sum(float(b[e[0]]-19) for e in path if b[e[0]]>20)/charge
            if best is None or value>best[0]:best=value,path,charge
        if best is None:continue
        _,path,charge=best
        cuts={};book=len(made)
        def vertex(pt):
            made.append(pt)
            return len(p)+len(made)-1
        def cut(a,b,t):
            name=(a,b,t) if a<b else (b,a,100-t)
            if name not in cuts:cuts[name]=vertex((p[a]*(100-t)+p[b]*t)*.01)
            return cuts[name]
        for e in path:
            f,k,u,l,w=e
            used.add(f)
            A,B,C,D=np.roll(q[f],-k).tolist()
            X=cut(A,B,u)
            center=arcs[e][1]
            if center is None:
                Y=cut(C,D,w)
                pieces.extend([[A,X,Y,D],[X,B,C,Y]])
            else:
                Y=cut(B,C,w);Z=vertex(center)
                pieces.extend([[A,X,Z,D],[X,B,Y,Z],[Z,Y,C,D]])
        need(len(made)==book+charge,'unpaired dual path knot')
        log.append([len(path),charge])
    if not pieces:return p,q,{}
    x=np.vstack([p,made]).astype('f').astype(float)
    y=np.vstack([np.delete(q,list(used),axis=0),pieces])
    need(len(y)==len(q)+len(made),'cut count drift')
    return x,y,dict(knots=len(made),walks=log,removed=len(used))
