"""Runtime simplification in millimetres. No fixture names or gauges.

The point-to-plane quote underestimates errors where a ray runs nearly
parallel to a moving wall. Use a pair of surface correspondences to displace
only free survivors and charge the actual, re-encoded geometry afterwards.
"""
import numpy as np

from ..v5 import reduce5 as rd, reduce5_bid as bid, features
from ..regrid import distance, source

def price(v,t,level,opts,contact=None,sections=False):
    # A single common allowance avoids a wave advancing coarse faces while a
    # more accurate alternative still exists on the opposite side of a bore.
    locks,_=rd._guards(v,t,level,opts)
    target=max(0,(len(t)-opts['capT']+1)//2)
    tol=(.0104,.032,.088)[level]
    if contact is not None:locks[contact]=True
    local=None
    stations=0
    if sections:
        # Independent holes can share the same axial station, but a small
        # contact must not borrow the displacement allowance of another.
        from ..regrid.features import circles
        marked=np.zeros(len(v),bool)
        for axis in range(3):
            x=v[:,[(axis+1)%3,(axis+2)%3,axis]]
            for row in circles(x,t,.00025):
                marked[row['loop']]=True
                stations+=1
        source.need(stations>=2,'no repeated axial sections')
        local=np.where(marked,.0036,tol)
    p,f,ids,live,waves=bid._collapse(v,t,locks,tol,target,local)
    source.need(len(f)==len(t)-2*sum(waves),'broken runtime ledger')
    q,cast=rd.stabilize(p,f,locks[live])
    return q,f,locks[live],ids,dict(method='common support bands',source_T=len(t),
              stations=stations,max_quote_mm=tol,contractions=sum(waves),waves=waves,cast=cast)


def landmarks(points,faces):
    # Both the old and new diagonals of a quadrilateral matter. Include
    # midpoints from all actual edges and the interior of every triangle.
    n=len(points)
    e=np.concatenate([faces[:,[j,(j+1)%3]] for j in range(3)])
    e=e[e[:,0]<e[:,1]]
    i=np.arange(n)
    ids=np.vstack((np.stack((i,i,i),1),e[:,[0,1,1]],faces))
    weights=np.repeat(np.array([[1.,0,0],[.5,.5,0],[1/3]*3]),[n,len(e),len(faces)],axis=0)
    return ids,weights

def balance(v,t,p,f,pins,master=None):
    """Alternating surface supports and a local damped least-squares step.

    Each reference point projects to one fixed barycentric support during
    the step. In the other direction a candidate sample keeps its own fixed
    barycentric support. Re-estimate correspondences after moving the mesh.
    The displacement limit is measured from the untuned candidate.
    """
    rest,alpha=landmarks(v,t)
    probe=features.transfer(v,rest,alpha)
    ref=distance.TriangleIndex(v,t)
    ids,beta=landmarks(p,f)
    # Respect the support of each axis-aligned datum while optimizing the
    # other two coordinates. This also avoids lateral motion of a thin lip.
    normal=rd.float_guard._unit(p[f])
    mask=np.broadcast_to(np.asarray(pins,bool)[:,None],p.shape).copy()
    for col in f.T:np.logical_or.at(mask,col,abs(normal)>.9999999)
    masterindex=distance.TriangleIndex(*master) if master is not None else None
    out=p.copy()
    log=[]
    for _ in range(3):
        sample=features.transfer(out,ids,beta)
        frame=distance.TriangleIndex(out,f)
        width=.0018
        # All inequalities are in normal-distance units. The maximum over
        # the sampled supports controls each step, not an average RMS.
        lhs=np.zeros_like(p)
        diag=np.zeros(len(p))
        def step(s,x,adjust,origin=False,weight=1.):
            dist,face=s.nearest(x)
            hit=np.flatnonzero(dist>width)
            if not len(hit):return float(dist.max())
            w0=x[hit]
            if origin:
                h,b,_=features.project(out,f,w0,s)
                diff=w0-features.transfer(out,h,b)
            else:
                h=ids[hit]
                b=beta[hit]
                if adjust is None:
                    diff=-(s.normal[face[hit]]*np.einsum('ij,ij->i',w0-s.corners[0][face[hit]],s.normal[face[hit]])[:,None])
                else:
                    g,r,_=features.project(*adjust,w0,s)
                    diff=features.transfer(adjust[0],g,r)-w0
            # Huber-like saturation protects an entire adjacent stationary
            # patch against the leverage of one oblique grazing facet.
            length=np.linalg.norm(diff,axis=1)
            scale=np.clip(length/width-1.,0.,4.)*weight
            for k in range(3):
                a=scale*b[:,k]
                np.add.at(diag,h[:,k],a)
                np.add.at(lhs,h[:,k],diff*a[:,None])
            return float(dist.max())
        forward=step(frame,probe,None,True)
        reverse=step(ref,sample,(v,t))
        mr=step(masterindex,sample,None,weight=.22) if masterindex is not None else None
        log.append([forward,reverse,mr])
        if max(forward,reverse)<.0025:break
        offset=out-p+lhs*(.79/np.maximum(diag,1.e-9))[:,None]
        offset[mask]=0.
        radius=min(.012,max(forward,reverse)*.45)
        point=p+offset*np.minimum(1,radius/np.maximum(np.linalg.norm(offset,axis=1),1.e-9))[:,None]
        if np.max(abs(point-out))<1e-6:break
        out=point
    out,cast=rd.stabilize(out,f,mask.all(1))
    return out,dict(iterations=log,cast=cast,peak_move_mm=float(np.linalg.norm(out-p,axis=1).max()))
