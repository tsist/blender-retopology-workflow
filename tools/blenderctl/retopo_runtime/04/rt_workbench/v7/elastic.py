"""Bidirectional edit safety: tangent-space optimization of chord clearance.

All lengths are in millimetres. A nonlinear displacement can bend a chord
even if its endpoints remain fixed. At each corner use the altitude over
the longest side of the incident triangle and the spacing of all three
samples, rather than checking the mean face normal on the changed mesh.
"""
import numpy as np
from ..v4 import rewrite,design
from ..regrid import intersect,distance,source
from ..game.planar import _axes

def dot(a,b):return np.einsum('...i,...i->...',a,b)

def _tangent(p,q,n,locked):
    # PCA over the complete support, rejecting creases and long tails.
    a=q.ravel()
    x=p[q].reshape(-1,3)
    C=np.zeros((len(p),3,3))
    for j in range(1,4):
        d=p[np.roll(q,j,1).ravel()]-x
        np.add.at(C,a,d[:,:,None]*d[:,None,:])
    w,R=np.linalg.eigh(C)
    axis=R[:,:,0]
    largest=np.zeros(len(p))
    normal=np.ones(len(p))
    for j in range(1,4):
        d=p[np.roll(q,j,1).ravel()]-x
        np.maximum.at(largest,a,abs(dot(d,axis[a])))
    np.minimum.at(normal,a,abs(dot(axis[a],n.repeat(4,0))))
    permit=(largest<.0018)&(normal>.966)&~locked
    P=(np.eye(3)-axis[:,:,None]*axis[:,None,:])*permit[:,None,None]
    return P,permit

def _field(x,center,radius,axes):
    d=x[:,axes]-center
    r=np.maximum(1e-10,np.linalg.norm(d,axis=1))
    unit=d/r[:,None]
    k=np.array([.30,.56,.74,1.,1.28])[:,None]*radius
    t=np.clip((r-radius*1.08)/k,0.,1.)
    amp=.035*(1-3*t*t+2*t**3)
    slope=-.035*6*t*(1-t)/k
    vel=np.zeros((len(k),*x.shape))
    vel[:,:,axes]=amp[:,:,None]*unit[None]
    return np.concatenate([x[None],x+vel,x-vel]),(amp,slope,unit,r)

def _pull(g,state,axes):
    amp,slope,unit,r=state
    grad=g.sum(0)
    a=(g[1:1+len(amp)]-g[1+len(amp):])[:,:,axes]
    grad[:,axes]+=(a*(amp/r)[:,:,None]).sum(0)+(dot(a,unit)*(slope-amp/r)).sum(0)[:,None]*unit
    return grad

def _corners(x,q,n):
    a,b,c=x[:,q].transpose(2,0,1,3)
    return dot(np.cross(b-a,c-a),n)

def _cycle(x,q,n,P,axes,O,R):
    tests,_=_field(x,O,R,axes)
    tri=q[:,[[3,0,1],[0,1,2],[1,2,3],[2,3,0]]].reshape(-1,3)
    normal=n.repeat(4,0)
    ar=_corners(tests,tri,normal)
    bad=ar.min(0)<.25*ar[0]
    if not bad.any():return x,0,0
    count=int((ar.min(0)<=0).sum())
    if not count:return x,0,0
    free=np.trace(P,axis1=1,axis2=2)>1.
    active=np.zeros(len(x),bool)
    active[tri[bad]]=True
    for _ in range(4):
        active[q[active[q].any(1)]]=True
        active&=free
    mask=active[q].any(1).repeat(4)
    if not mask.any() or mask.sum()>16000:return x,count,count
    unchanged=int((ar[:,~mask].min(0)<=0).sum())
    ids,g=np.unique(tri[mask],return_inverse=True)
    g=g.reshape(-1,3)
    B=P[ids]*active[ids,None,None]
    normal=normal[mask]
    base=x[ids]; ar=ar[:,mask]
    length=np.linalg.norm(base[g]-np.roll(base[g],1,1),axis=2)
    scale=length.max(1)
    face=g[:,1].reshape(-1,4)
    angle=np.minimum(.054,.96*ar[0]/(length[:,2]*length[:,1]))
    lengths=length[:,2].reshape(-1,4)
    limit=np.maximum(19.90,lengths.max(1)/lengths.min(1))
    target=np.minimum(ar[0]*.42,.003*scale)
    target=np.maximum(target,np.minimum(.12*ar[0],.02*scale))
    floor=np.minimum(.82*ar[0],target)
    importance=1./np.maximum(.0004*scale, np.minimum(ar[0], .005*scale))
    # Preserve initially acceptable edge ratios and signed corner angles.
    def project(y):return np.einsum('ijk,ik->ij',B,y)
    def obj(move):
        samples,state=_field(base+move,O,R,axes)
        a=_corners(samples,g,normal)
        raw=np.minimum(0,(a-target)*importance)
        raw[0]=np.minimum(0,(a[0]-floor)*importance)*5
        dx=np.zeros_like(samples)
        row,col=np.nonzero(raw)
        val=raw[row,col]*importance[col]
        val[row==0]*=5
        if len(row):
            v=samples[row[:,None],g[col]]
            grad=np.cross(normal[col,None,:],np.roll(v,1,1)-np.roll(v,-1,1))
            np.add.at(dx,(row[:,None],g[col]),grad*val[:,None,None])
        # Fade in two extra one-sided shape terms at the design envelope.
        # They do not move a safe, unedited point by themselves.
        pts=samples[0,g]
        u=pts[:,0]-pts[:,1]; v=pts[:,2]-pts[:,1]
        A=np.linalg.norm(u,axis=1); C=np.linalg.norm(v,axis=1)
        b=np.minimum(0,(a[0]-angle*A*C)*importance)
        cells=np.flatnonzero(b)
        if len(cells):
            z=pts[cells]
            grad=np.cross(normal[cells,None,:],np.roll(z,1,1)-np.roll(z,-1,1))
            f=angle[cells,None]*((C[cells]/A[cells])[:,None]*u[cells])
            h=angle[cells,None]*((A[cells]/C[cells])[:,None]*v[cells])
            grad[:,0]-=f
            grad[:,2]-=h
            grad[:,1]+=f+h
            np.add.at(dx[0],g[cells],grad*(b[cells]*importance[cells])[:,None,None])
        y=samples[0,face]
        diff=y-np.roll(y,-1,1)
        d=np.linalg.norm(diff,axis=2)
        j=d.argmax(1); i=d.argmin(1)
        rows=np.arange(len(face))
        penalty=np.minimum(0,(d[rows,i]-d[rows,j]/limit)/.002)
        h=np.flatnonzero(penalty)
        if len(h):
            for col,val in ((i[h],1.),(j[h],-1./limit[h])):
                g0=diff[h,col]*(penalty[h]*val/(.002*d[h,col]))[:,None]
                np.add.at(dx[0],face[h,col],g0)
                np.add.at(dx[0],face[h,(col+1)%4],-g0)
        reg=.1
        grad=project(_pull(dx,state,axes)+reg*move)
        return .5*((raw**2).sum()+(b**2).sum()+(penalty**2).sum()+reg*(move**2).sum()),grad
    y=np.zeros_like(base)
    f,d=obj(y)
    # Projected limited-memory BFGS, sparse active gradients only.
    history=[]
    def inner(a,b):return np.einsum('ij,ij->',a,b)
    for k in range(450):
        if f<.00001:break
        z=d.copy()
        alpha=[]
        for s,t,w in reversed(history):
            a=w*inner(s,z)
            alpha.append(a)
            z-=a*t
        if history:
            s,t,w=history[-1]
            z/=max(1.e-12,w*inner(t,t))
        else:z*=.005/max(np.abs(z).max(),1.e-15)
        for (s,t,w),a in zip(history,alpha[::-1]):z+=s*(a-w*inner(t,z))
        for step in (1.,.33,.11,.03,.008,.001,.0001):
            yy=y-step*z
            ff,dd=obj(yy)
            if ff<f:break
        else:break
        t=dd-d; s=yy-y
        dotprod=inner(t,s)
        if dotprod>1.e-15:
            history.append((s,t,1./dotprod))
            history=history[-15:]
        y,d,f=yy,dd,ff
    res=(base+y).astype('f').astype(float)
    ar2=_corners(_field(res,O,R,axes)[0],g,normal)
    remain=unchanged+int((ar2.min(0)<=0).sum())
    if (ar2[0]>.03*ar[0]).all() and remain<count and not ((ar.min(0)>0)&(ar2.min(0)<=0)).any():
        x[ids]=res
        return x,count,remain
    return x,count,count

def _stress(v,t,p,q,rings):
    from ..regrid import features
    x=np.asarray(p,'f').astype(float)
    locked=np.zeros(len(p),bool)
    for loop in rings:locked[loop]=True
    n=_axes(x,q)
    P,free=_tangent(x,q,n,locked)
    log=[]
    for rot in ((0,1,2),(1,2,0),(2,0,1)):
        rows=features.circles(v[:,rot],t)
        done=[]
        for row in sorted(rows,key=lambda a:a['radius']):
            O=np.array(row['center'])
            R=row['radius']
            if any(np.linalg.norm(O-a)<.001 and R<1.30*b for a,b in done):continue
            done.append((O,R))
            axes=list(rot[:2])
            mask=np.linalg.norm(x[:,axes]-O,axis=1)<R*2.5
            # Include whole neighbouring stars, including far endpoints
            # whose displacement is zero but which can slide in the slab.
            for _ in range(5):
                mask[q[mask[q].any(1)]]=True
                mask&=free
            use=(mask[q]|(np.linalg.norm(x[:,axes]-O,axis=1)<R*2.5)[q]).any(1)
            ids,g=np.unique(q[use],return_inverse=True)
            if not len(ids):continue
            y,b,a=_cycle(x[ids],g.reshape(-1,4),n[use],P[ids]*mask[ids,None,None],axes,O,R)
            if b:
                x[ids]=y
                log.append((b,a))
    return x,log

def improve(v,t,p,q,rings,plan):
    if len(q)>36000:return p,q,rings,plan
    if rings and plan.get('method')!='local wall corridors':return p,q,rings,plan
    before=rewrite.summary(p,q)
    if not before['extreme'] and not before['long']:return p,q,rings,plan
    log=dict(before=before)
    try:
        x,eff=_stress(np.asarray(v,float),t,p,q,rings)
        log.update(stress=eff,changed=int((x!=np.asarray(p,'f')).any(1).sum()))
        if not log['changed']:return p,q,rings,dict(plan,elastic=log)
        # Fixed connectivity, no new poles. Test both diagonals; the actual
        # host is responsible for checking its mixed diagonal convention.
        from ..v2 import chords
        lines=chords.prepare(v,t,128) if rings else []
        stats=design._quality(x,q,rings,distance.TriangleIndex(v,t),len(p)-len(q),lines)
        source.need(stats['outside']<=plan.get('selection',{}).get('outside',0),'surface distance')
        other=q[:,[1,2,3,1,3,0]].reshape(-1,3)
        alt=intersect.audit(x,other)
        if alt['hits']:
            # The input may already contain an issue specific to the unused
            # diagonal. Carry this warning only for byte-identical triangles
            # with an exhaustive unchanged pair list. Never discount host hits.
            raw=np.asarray(p,'f').astype(float)
            old=intersect.audit(raw,other)
            source.need(alt['hits']==len(alt['pairs'])==old['hits'] and
                        sorted(alt['pairs'])==sorted(old['pairs']),'alternate contact')
            ids=np.unique(other[np.asarray(alt['pairs'])])
            source.need(np.array_equal(raw[ids],x[ids]),'moved alternate contact')
            log['existing_alternate_pairs']=alt['pairs']
        source.need(stats['worst']<=max(30,before['worst']+1e-6),'peak aspect')
        log['retained']=True
        return x,q,rings,dict(plan,selection=stats,elastic=log)
    except design.FAIL as e:log['reason']=str(e)[:160]
    return p,q,rings,dict(plan,elastic=log)
