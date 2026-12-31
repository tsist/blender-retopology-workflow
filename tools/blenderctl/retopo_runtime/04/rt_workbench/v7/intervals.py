"""Wall and clearance constraints from the input surface, before pricing any LOD.

All coordinates are millimetres. Never consult external inspection fixtures.
A sorted ray intersects alternating solid and free intervals. Hold both end
positions and differences, not just the distance to one of the surfaces.
"""
import numpy as np
from ..v5.reduce5 import _meter_xyz
from ..regrid.source import need

LIMIT=.01
def lattice(p,f,budget=1100):
    """Sample each dominant projection both by face and projected area."""
    a,b,c=p[f].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    orient=np.argmax(abs(normal),axis=1)
    lines=[]
    for axis in range(3):
        j,k=(axis+1)%3,(axis+2)%3
        ids=np.flatnonzero(orient==axis)
        if not len(ids):
            lines.append(np.empty((0,2)))
            continue
        mid=(a[ids]+b[ids]+c[ids])/3.
        uv=mid[:,[j,k]]
        order=np.lexsort((uv[:,1],uv[:,0]))
        if len(ids)>budget:
            cdf=np.cumsum(abs(normal[ids[order],axis]))
            u=(np.arange(budget//2)+.5)/(budget//2)
            order=order[np.unique(np.r_[np.searchsorted(cdf,cdf[-1]*u),(len(order)*u).astype(int)])]
        lines.append(np.unique(uv[order],axis=0))
    return lines

def crosscuts(p,f,lines):
    """Vectorized projected point-location. Each chunk has bounded work."""
    xyz=p[f]
    n=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    mag=np.linalg.norm(n,axis=1)
    out=[]
    offset=0
    for ax,ray in enumerate(lines):
        i,j=(ax+1)%3,(ax+2)%3
        xy=xyz[:,:,[i,j]]
        low=xy.min(1)-1.e-9;high=xy.max(1)+1.e-9
        eligible=abs(n[:,ax])>1.e-10*mag
        for it in range(0,len(ray),96):
            z=ray[it:it+96]
            cand=np.flatnonzero(eligible&(low[:,0]<=z[-1,0])&(high[:,0]>=z[0,0]))
            u=z[:,0,None];v=z[:,1,None]
            r,t=np.where((low[cand,0]<=u)&(u<=high[cand,0])&(low[cand,1]<=v)&(v<=high[cand,1]))
            ids=cand[t]
            if not len(r):continue
            q=xy[ids]-z[r,None]
            x,y=q[:,:,0],q[:,:,1]
            area=x*np.roll(y,-1,1)-y*np.roll(x,-1,1)
            bary=np.roll(area,-1,1)/n[ids,ax,None]
            valid=bary.min(1)>=-2.e-9
            r,ids,bary=r[valid],ids[valid],bary[valid]
            s=np.einsum('ij,ij->i',xyz[ids,:,ax],bary)
            out.append((r+it+offset,s,ids,bary,n[ids,ax]/mag[ids],n[ids]/n[ids,ax,None]))
        offset+=len(ray)
    need(len(out)>0,'no supported wall intersections')
    line,value,face,w,cos,grad=[np.concatenate(x) for x in zip(*out)]
    a=np.lexsort((-abs(cos),value,line))
    keep=np.r_[True,(np.diff(line[a])!=0)|(np.diff(value[a])>1.e-7)]
    a=a[keep]
    return line[a],value[a],face[a],w[a],cos[a],grad[a]

def _bad(test,rows,count):
    return np.bincount(rows[test],minlength=count)>0

class Sections:
    def __init__(self,p,f,lines=None):
        self.lines=lines if lines is not None else lattice(p,f)
        self.size=sum(map(len,self.lines))
        i,z,j,w,c,g=crosscuts(p,f,self.lines)
        n=np.bincount(i,minlength=self.size)
        even=(np.arange(len(i))-(np.cumsum(n)-n)[i])%2==0
        # A tangency in the reference gives no single-valued derivative.
        # Preserve counts of excluded lines and do not certify such cases.
        ambiguous=_bad((even!=(c<0))|(abs(c)<.04),i,len(n))
        keep=(n>0)&(n%2==0)&~ambiguous
        self.use=keep
        self.n=n
        self.i=i;self.z=z;self.sign=c<0
        self.source=f[j]
        self.summary=dict(lines=len(n),usable=int(keep.sum()),ambiguous=int((~keep).sum()),
            interfaces=int(n[keep].sum()),gaps=int((n[keep]//2-1).sum()))
        need(keep.any(),'no stable oriented intervals')

    def evaluate(self,p,f,system=False):
        i,z,j,w,c,g=crosscuts(p,f,self.lines)
        n=np.bincount(i,minlength=self.size)
        ok=self.use&(n==self.n)
        ref=ok[self.i]
        q=ok[i]
        wrong=np.zeros(len(n),bool)
        wrong[i[q][(c[q]<0)!=self.sign[ref]]]=True
        ok&=~wrong
        ref=ok[self.i]
        h=np.flatnonzero(ok[i])
        err=z[h]-self.z[ref]
        lines=i[h]
        pairs=np.flatnonzero(np.diff(lines)==0)
        d=np.diff(err)[pairs]
        solid=c[h[pairs]]<0
        def peak(x):return float(np.max(abs(x),initial=0.))
        miss=self.use&~ok
        pos=abs(err)>LIMIT
        wide=abs(d)>LIMIT
        violated=miss.copy()
        violated[lines[pos]]=True
        violated[lines[pairs[wide]]]=True
        log=dict(**self.summary,miss=int(miss.sum()),end_over=int(pos.sum()),
            thickness_over=int((wide&solid).sum()),clearance_over=int((wide&~solid).sum()),
            peak_end=peak(err),peak_wall=peak(d[solid]),peak_gap=peak(d[~solid]),
            failed_lines=int(violated.sum()),feasible=bool(not violated.any()))
        if not system:return log
        # For x=sum(w_i p_i) on a fixed line, dt/dp_i=w_i*n/(n.d).
        # Both ends of one inequality can share vertices.
        tri=f[j[h]]
        jac=w[h,:,None]*g[h,None,:]
        a=np.flatnonzero(abs(err)>.0078);b=pairs[abs(d)>.0078]
        ids=np.vstack((np.hstack((tri[a],tri[a])),np.hstack((tri[b],tri[b+1]))))
        J=np.concatenate((np.concatenate((jac[a],np.zeros_like(jac[a])),axis=1),
                          np.concatenate((-jac[b],jac[b+1]),axis=1)))
        e=np.r_[err[a],err[b+1]-err[b]]
        return log,ids,J,e,np.unique(self.source[violated[self.i]])

def quality(log):
    return log['miss'],log['failed_lines'],log['thickness_over']+log['clearance_over'],max(log['peak_end'],log['peak_wall'],log['peak_gap'])

def project(section,p,f,pinned,limit,extra=None):
    """Bounded projection onto simultaneous interval slabs with re-casting.

    Rows share endpoints, so after each local projection use its new position
    for all subsequent inequalities. Do not modify fixed components.
    """
    rest=p.astype('f').astype(float)
    x=rest.copy()
    stages=[]
    best=None
    for step in range(4):
        log,ids,J,e,_=section.evaluate(_meter_xyz(x),f,True)
        rank=quality(log)
        if extra is not None:
            other,oid,oj,oe,_=extra.evaluate(_meter_xyz(x),f,True)
            ids=np.vstack((ids,oid));J=np.vstack((J,oj));e=np.r_[e,oe]
            rank=tuple(np.add(rank,quality(other)))
        stages.append([int(rank[0]),int(rank[1]),float(rank[-1])])
        if best is None or rank<best[0]:best=rank,x.copy()
        if not len(ids) or step==3 or not rank[1]:break
        J=J.copy()
        J[pinned[ids]]=0.
        # Vectorized, disjoint sets. A vertex cannot move twice per set.
        # Combine duplicated support entries first for short edges.
        for col in range(3,6):
            for k in range(3):
                m=ids[:,col]==ids[:,k]
                J[m,k]+=J[m,col];J[m,col]=0
        den=(J*J).sum((1,2))
        work=(den>1.e-14)&(np.abs(e)<max(.15,limit*6))
        delta=np.zeros_like(rest)
        for it in range(18):
            residual=e+np.einsum('ijk,ijk->i',J,delta[ids])
            cost=(abs(residual)-.0084)/np.sqrt(np.maximum(den,1.e-12))
            use=np.flatnonzero(work&(cost>1e-8))
            if not len(use):break
            order=use[np.argsort(-cost[use],kind='stable')]
            ranknum=np.arange(len(order))
            first=np.full(len(x)+1,len(order))
            vids=np.where((J[order]!=0).any(2),ids[order],len(x))
            np.minimum.at(first,vids.ravel(),np.repeat(ranknum,6))
            first[-1]=len(order)
            rows=order[first[vids].min(1)==ranknum]
            gap=residual[rows]-np.clip(residual[rows],-.00835,.00835)
            d=-J[rows]*(gap/den[rows])[:,None,None]
            np.add.at(delta,ids[rows].ravel(),d.reshape(-1,3))
            np.clip(delta,rest-x-limit,rest-x+limit,out=delta)
        y=(x+delta).astype('f').astype(float)
        if np.array_equal(x,y):break
        x=y
    return best[1],dict(trace=stages,move=float(abs(best[1]-rest).max()))
