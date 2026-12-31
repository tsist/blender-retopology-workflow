"""Conservative shared stations for high-incidence chords."""
import numpy as np
from rt_workbench.v3 import stacks as s
from rt_workbench.regrid.source import need,shell
from rt_workbench.regrid import saddle
emit=s.emit

def _post(g,rows):
    center=np.mean([r['center'] for r in rows],axis=0)
    foot=len(rows[0]['loop'])
    count=len(rows[2]['loop'])
    foot+=int((foot-count)%2)
    raw,_=s.bands._fit_rings(g.v,g.f,rows,center,foot,count)
    for j in (0,1):
        source=g.v[rows[j]['loop']]
        x=source[np.argsort(s.bands.angle(source[:,:2]-center))]
        if len(x)<foot:x=np.vstack([x,(x[0]+x[-1])*.5])
        raw[j]=x
    zones=[]
    for a,b in zip(rows,rows[1:]):
        ids=set(a['loop'])|set(b['loop'])
        matches=[i for i in g.faces if set(np.unique(g.f[g.faces[i]]))==ids]
        need(len(matches)==1,'incomplete axial chart')
        zones+=matches
    for path in g.paths[zones[0]]:
        if path[0][1][0] in rows[0]['loop']:
            g.share(path[0][0],raw[0])
    target=int(np.ceil(np.pi/np.arccos(1-.012/rows[-1]['radius'])))
    target+=(count-target)%2
    low,err=s.stations._fit(g,rows,center,target)
    need(err<.00994,'inner land tolerance')
    middle,rot=s.stations._bridge(raw[4],low[0],center)
    low=[np.roll(x,rot,axis=0) for x in low]
    s.stations._lower(g,zones,rows,low)
    for u in g.edges[zones[-1]]:
        if g.other(zones[-1],u) not in zones:g.tangent[g.other(zones[-1],u)]=u
    for i in zones:g.labels[i]='stepped-annulus'
    low.insert(2,(low[1]+low[2])*.5)
    top=raw[:3]+[(raw[2]+raw[3])*.5]+raw[3:5]
    circuit=top+[middle]+low
    g.groups.extend(top[2:]+low[:-1])
    g.logs.setdefault('posts',[]).append(dict(regions=zones,segments=list(map(len,circuit))))
    return tuple(zones),circuit

def _reissue(g,i,p,q):
    del g.patches[i,]
    label=g.labels.pop(i)
    for u in g.edges[i]:
        g.target.pop(u,None)
        for k in (g.arcs[u][0],g.arcs[u][-1]):g.controls.pop(k,None)
    g.consume(i,p,q,label)

def _accurate(g):
    for i,kind in list(g.labels.items()):
        if kind=='shoulder':
            arcs=sorted(g.edges[i],key=lambda u:len(g.raw(u)),reverse=True)[:2]
            a,b=map(g.raw,arcs)
            b=s.ruled.join(a,b)
            p,q=s.ruled.walk([a,b])
            old,_=g.patches[i,]
            for edge in (a,b):
                for x in edge[[0,-1]]:
                    pos=old[np.linalg.norm(old-x,axis=1).argmin()].copy()
                    for pair in g.patches.values():
                        pts=pair[0];pts[np.linalg.norm(pts-pos,axis=1)<.000001]=x
                    for u,pts in g.target.items():pts[np.linalg.norm(pts-pos,axis=1)<.000001]=x
            _reissue(g,i,p,q)
        if kind!='intersection' or i in g.normal:continue
        p,q=g.patches[i,]
        lo,hi=p[:,2].min(),p[:,2].max()
        cells=np.sum(abs(p[q,2]-lo)<.00001,1)==2
        cells&=np.sum(abs(p[q,2]-hi)<.00001,1)==2
        if cells.sum()<3:continue
        a,b=[max((g.raw(u) for u in g.edges[i] if abs(g.raw(u)[:,2]-z).max()<.00001),key=len) for z in (lo,hi)]
        a=a[np.argsort(a[:,0])];b=b[np.argsort(b[:,0])]
        off=(len(a)-len(b))//2
        low,high=[np.unique(q[cells])[abs(p[np.unique(q[cells]),2]-z)<.00001] for z in (lo,hi)]
        low=low[np.argsort(p[low,0])]; high=high[np.argsort(p[high,0])]
        a=a[off+1:-off-1]; b=b[1:-1]
        a=np.vstack((p[low[0]],a,p[low[-1]]))
        b=np.vstack((p[high[0]],b,p[high[-1]]))
        keep,inv=np.unique(q[~cells],return_inverse=True)
        strip,faces=s.ruled.walk([a,b])
        old=p[q[cells][0]]
        if np.cross(old[1]-old[0],old[2]-old[0])[1]>0:faces=faces[:,[0,3,2,1]]
        # Choose the real source diagonal when it exists.
        arcs={tuple(sorted((u,v))) for tri in g.f[g.faces[i]].tolist() for u,v in zip(tri,tri[1:]+tri[:1])}
        idx=[int(np.argmin(np.linalg.norm(g.v-x,axis=1))) for x in strip]
        for j,f in enumerate(faces):
            if tuple(sorted((idx[f[1]],idx[f[3]]))) in arcs:faces[j]=np.roll(f,1)
        _reissue(g,i,*s.layout.weld([(p[keep],inv.reshape(-1,4)),(strip,faces)]))

def plan(v,t):
    g=s.regions.Partition(v,t,len(t));g.groups=[];g.tangent={}
    rows=s.bands.stacks(v,t,s.features.circles(v,t))
    need(rows,'no stepped frames')
    columns=dict(_post(g,r) for r in rows)
    s._curves(g,True)
    _accurate(g)
    s._corridors(g,12.)
    s.domains.route(g)
    for i in g.aprons:g.reserve([i],*s.domains.plane(g,i),'apron')
    s.domains.route(g)
    bill=[s._entry(g,key,sum(map(len,rows[1:-1])),'annular') for key,rows in columns.items()]
    for ids,(pts,_) in g.patches.items():
        b=sum(len(g.get(u))-1 for i in ids for u in g.edges[i] if g.other(i,u) not in ids)
        bill.append(s._entry(g,ids,len(pts)-b,g.labels[ids[0]]))
    plane=[]
    for i in sorted(set(g.faces)-set(g.labels)):
        row,_,chart=min(s._plane_offers(g,i,True),key=lambda a:a[1]+a[0]['Q'])
        bill.append(row);plane.append(chart)
    Q=sum(a['Q'] for a in bill);chi=len(v)-len(t)//2
    cap=min(len(t)*2//5,len(v)*4//5-chi)
    rec=dict(Q=Q,V=Q+chi,T=2*Q,capQ=cap,domains=bill,diagnostic=Q>cap,variant='conservative',rings=list(map(len,g.groups)))
    return rec,(tuple(columns.values()),tuple(g.patches.values()),plane,g.groups,Q,Q+chi)
