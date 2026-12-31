"""Charge the full chart cost after exhausting geometric edge contractions.

Check both triangle graphs independently. Flattening a rounded corner is
forbidden. First protect fragile stars, then correct precision loss at host
precision within a bounded Euclidean displacement. This is a proposal, not
an error certificate: every assembled proposal must still be measured.
"""
import numpy as np
from . import pair,planar
from ..regrid import construct,source


def condition(p,q,bound=.0026):
    normals=planar._axes(p,q)
    current=p.copy()
    for target in (.03,.006,.0006,.00006):
        for _ in range(50):
            x=current.astype('f').astype(float)[q]
            edge=np.roll(x,-1,axis=1)-x
            length=planar._norm(edge)
            turn=np.einsum('ijk,ik->ij',np.cross(edge,np.roll(edge,-1,axis=1)),normals)
            right=np.roll(length,-1,axis=1)
            missing=target*length*right-turn
            i,j=np.nonzero(missing>0)
            if not len(i):break
            k=(j[:,None]+np.arange(3))%4
            xyz=x[i[:,None],k]
            gradient=np.cross(normals[i,None],np.roll(xyz,1,axis=1)-np.roll(xyz,-1,axis=1))
            energy=np.maximum(np.einsum('ijk,ijk->i',gradient,gradient),1e-20)
            step=gradient*(1.24*missing[i,j]/energy)[:,None,None]
            np.add.at(current,q[i[:,None],k],step)
            diff=current-p
            current=p+diff*np.minimum(1.,bound/np.maximum(planar._norm(diff),1e-12))[:,None]
    return current.astype('f').astype(float)


def project_corners(original,q,delta=1.e-4,radius=.00195):
    """Resolve shared turn constraints sequentially in the affected one-ring.
    The linearization is renewed at the actual f32 coordinates. Bound work
    for very large nearly-degenerate CAD exports rather than fitting a sliver
    indefinitely. The resulting support margin is measured, not assumed.
    """
    axes=planar._axes(original,q)
    p=original.copy()
    for _ in range(12):
        x=p.astype('f').astype(float)
        edge=x[np.roll(q,-1,axis=1)]-x[q]
        d=planar._norm(edge)
        longer=np.maximum(d,np.roll(d,-1,1))
        turns=np.einsum('ijk,ik->ij',np.cross(edge,np.roll(edge,-1,axis=1)),axes)
        residual=delta*longer-turns
        invalid=np.any(residual>0,axis=1)
        if not invalid.any():break
        near=np.isin(q,q[invalid]).any(1)
        i,j=np.nonzero(near[:,None] & (residual>-.005*(d+np.roll(d,-1,1))))
        ids=q[i[:,None],(j[:,None]+np.arange(3))%4]
        tri=x[ids]
        grad=np.cross(axes[i,None,:],np.roll(tri,1,1)-np.roll(tri,-1,1))
        denom=np.maximum(np.einsum('ijk,ijk->i',grad,grad),1.e-24)
        gap=residual[i,j]+.06*delta*longer[i,j]
        for _ in range(min(60,max(2,20000//len(ids)))):
            changed=False
            for indices,normal,need,scale in zip(ids,grad,gap,denom):
                missing=need-np.sum(normal*(p[indices]-x[indices]))
                if missing>1.e-13:
                    p[indices]+=normal*(missing/scale)
                    changed=True
            if not changed:break
        step=p-original
        p=original+step*np.minimum(1.,radius/np.maximum(planar._norm(step),1.e-12))[:,None]
    return p.astype('f').astype(float)



def alternative(v,t,fit,flips,with_origin=False):
    cells,report=pair._match(v,t,fit)
    adj,cuts,report['odd']=pair._route(cells)
    jogs,report['cycle_savings']=pair._shorten(v,cells,adj,cuts,fit)
    p,q,forms=pair._divide(v,cells,adj,cuts,jogs)
    angles=construct.quality(p,q)[0]
    bad=(angles.min(1)<1.)|(angles.max(1)>179.)
    lock=set(q[bad].ravel().tolist())
    points=len(p)
    steps=[]
    for _ in range(15):
        q=planar._sweep(p,q,lock,True)
        steps.append(len(q))
        if len(steps)>1 and steps[-1]==steps[-2]:break
    keep,inv=np.unique(q.ravel(),return_inverse=True)
    q=inv.reshape(-1,4)
    p=p[keep]
    x=project_corners(condition(p,q),q)
    source.need(construct.quality(x,q)[0].min()>0,'nonconvex after f32 correction')
    seam=sum(map(len,cuts))//2
    report.update(method='flat contraction and constrained turns',flips=flips,templates=forms,
         seam_points=seam,interior_points=points-len(v)-seam,kite_points=4*forms.get('(3, 1)',0),
         removed=points-len(x),steps=steps,protected=len(lock),
         max_shift_mm=float(planar._norm(x-p).max()))
    return (x,q,report,p) if with_origin else (x,q,report)



def reconnect(p,t):
    """Recover thin planar triangles before subdivision and metre quantization.
    Only exchange a shared diagonal in an embedded strictly convex patch.
    Require concordant normals, new minimum altitude gain, unchanged boundary
    and tiny absolute distance from the support plane. No vertex motion.
    """
    t=t.copy()
    count=0
    norm=planar._norm
    for _ in range(4):
        xyz=p[t]
        area=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        length=norm(np.roll(xyz,-1,1)-xyz)
        height=norm(area)/np.maximum(length.max(1),1.e-16)
        at_risk=np.nonzero(height<np.maximum(.00015,.005*length.max(1)))[0]
        if not len(at_risk):break
        linked={(x[j-1],x[j]):(k,x[j-2]) for k,x in enumerate(t.tolist()) for j in range(3)}
        changed=set()
        for i in at_risk[height[at_risk].argsort(kind='stable')]:
            if i in changed:continue
            k=length[i].argmax()
            a,b,c=t[i,(k+np.arange(3))%3]
            j,d=linked[b,a]
            if j in changed or (c,d) in linked:continue
            cells=np.array([[c,a,d],[c,d,b]])
            v=p[cells]
            cross=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
            ref=planar._normal(area[j])
            if ref@area[i]<.999999*norm(area[i]):continue
            if abs((p[c]-p[a])@ref)>2.e-6:continue
            if np.any(cross@ref<.999999*norm(cross)):continue
            alt=norm(cross)/np.maximum(norm(np.roll(v,-1,1)-v).max(1),1.e-16)
            if min(alt)<=max(2*min(height[i],height[j]),.00015):continue
            t[[i,j]]=cells
            changed.update((i,j))
            linked[c,d]=linked[d,c]=None
            count+=1
        if not changed:break
    return t,count



def spread(x,q):
    """Redistribute short interior edges tangentially on nearly planar fans."""
    norm=planar._norm
    x=x.copy()
    links=planar._links(q)
    axis=planar._axes(x,q)
    def score(points,directions):
        edge=np.roll(points,-1,-2)-points
        ln=norm(edge)
        turns=np.sum(np.cross(edge,np.roll(edge,-1,-2))*directions[...,None,:],-1)
        sin=turns/np.maximum(ln*np.roll(ln,-1,-1),1.e-16)
        support=turns/np.maximum(ln,np.roll(ln,-1,-1))
        ratio=ln.max(-1)/np.maximum(ln.min(-1),1.e-16)
        cost=(np.maximum(0,.06-sin.min(-1))*32)**2+np.log1p(ratio)**2+.1*ratio
        return np.where(support.min(-1)>.00008,cost,1.e8).sum(-1)
    a,r=construct.quality(x,q)
    candidates=q[(r>20)|(a.min(1)<1)|(a.max(1)>179)]
    ids,counts=np.unique(candidates,return_counts=True)
    fans=[]
    for i in ids[(-counts).argsort(kind='stable')][:1200]:
        rows=links[i]
        n=axis[rows]
        if (n@n[0]).min()<.9997:continue
        pts=x[q[rows]]
        ref=planar._normal(np.cross(pts[:,2]-pts[:,0],pts[:,3]-pts[:,1]).sum(0))
        u=planar._normal(np.cross(ref,np.eye(3)[abs(ref).argmin()]))
        phi=np.pi*np.arange(16)/8
        vec=np.cos(phi[:,None])*u+np.sin(phi[:,None])*np.cross(ref,u)
        width=norm(pts-x[i]).max()
        size=np.minimum(width*np.array([.24,.08,.025,.006,.001]),.42)
        delta=(vec[:,None]*size[None,:,None]).reshape(-1,3)
        delta=delta[np.abs(delta@n.T).max(1)<.00045]
        if len(delta):fans.append((i,q[rows],n,x[i].copy(),delta))
    for _ in range(4):
        for i,cells,axes,origin,delta in fans:
            trial=(x[i]+delta).astype('f').astype(float)
            trial=trial[(np.abs((trial-origin)@axes.T).max(1)<.00055)&(norm(trial-origin)<.45)]
            if not len(trial):continue
            pts=x[cells]
            new=np.where((cells==i)[None,:,:,None],trial[:,None,None,:],pts)
            costs=score(new,axes)
            k=costs.argmin()
            if costs[k]<score(pts,axes)-1.e-5:x[i]=trial[k]
    return x
