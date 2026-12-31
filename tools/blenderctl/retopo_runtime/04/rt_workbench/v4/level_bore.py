"""Delete redundant cylindrical stations while sharing both planar land edges."""
import numpy as np
from ..v3 import tiers

def _arcs(x,fixed,tol):
    # On each orthogonal axis, both monotone original and candidate polylines
    # are affine between adjacent original knot abscissae. Their discrepancy
    # can be maximized at these abscissae without discretizing the angle.
    n=len(x)
    chain=np.concatenate((x,x[:1]))
    best=[(0,0.,(-1,))]
    for j in range(1,n+1):
        options=[]
        for i in range(j-1,-1,-1):
            if i+1<j and (i+1) in fixed:break
            span=chain[j]-chain[i]
            err=0.
            if j>i+1:
                if np.any(abs(span)<1.e-10):break
                seq=chain[i:j+1]-chain[i]
                if (np.diff(seq,axis=0)*span<0.).any():break
                err=float(np.max(abs(seq[:,0]*span[1]-seq[:,1]*span[0]))/min(abs(span)))
                if err>tol:continue
            a,b,path=best[i]
            options.append((a+1,max(b,err),path+(i,)))
        best.append(min(options))
    return np.asarray(best[-1][-1][1:]),best[-1][1]

def _shifted(x,centre,fixed,tol):
    """Jointly relax generator positions and find a shortest admissible path.

    Pin all tangencies of the projected boundary. Between two such knots the
    old graph is monotone for both principal cuts. Test every breakpoint of
    either graph, including new displaced knots. No uniform segment template.
    """
    n=len(x)
    diff=np.roll(x,-1,0)-x
    anchors=set(np.flatnonzero((np.roll(diff,1,0)*diff<=0).any(1)).tolist())|fixed|{0}
    radial=x-centre
    radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1.e-12)
    edge=np.abs(diff/np.maximum(np.linalg.norm(diff,axis=1)[:,None],1.e-12)).min(1)
    # The steeper adjacent segment constrains the moving knot near tangencies.
    reach=tol*.95*np.minimum(edge,np.roll(edge,1))
    reach[sorted(anchors)]=0.
    trial=x+reach[:,None]*radial
    origin=np.vstack([x,x[0]])
    moved=np.vstack([trial,trial[0]])
    path=[]
    worst=0.
    for a,b in zip(sorted(anchors),sorted(anchors)[1:]+[n]):
        raw=origin[a:b+1]
        target=moved[a:b+1]
        sign=np.sign(raw[-1]-raw[0])
        src=raw*sign
        dst=target*sign
        if np.any(np.diff(src,axis=0)<1.e-11):return None
        # Heights on each projected source at the moving knots.
        values=np.column_stack([np.interp(dst[:,k],src[:,k],src[:,1-k]) for k in (0,1)])
        peak=np.abs(values-dst[:,::-1]).max(1)
        peak[((dst<src[0])|(dst>src[-1])).any(1)]=np.inf
        best=[(0,0.,())]
        for j in range(1,len(raw)):
            starts=[]
            for i in range(j-1,-1,-1):
                shift=dst[j]-dst[i]
                if np.min(shift)<1.e-11 or max(peak[i],peak[j])>tol or best[i] is None:continue
                # A projected old knot can move across a new endpoint.
                # Both bracketing intervals therefore test their own support.
                err=max(peak[i],peak[j])
                for u in (0,1):
                    q=src[:,u]
                    idx=(q>dst[i,u])&(q<dst[j,u])
                    h=dst[i,1-u]+(q[idx]-dst[i,u])*(shift[1-u]/shift[u])
                    err=max(err,float(np.max(abs(h-src[idx,1-u]),initial=0.)))
                    if err>tol:break
                if err>tol:continue
                count,price,knots=best[i]
                starts.append((count+1,max(price,err),knots+(a+i,)))
            best.append(min(starts) if starts else None)
        if best[-1] is None:return None
        path.extend(best[-1][2])
        worst=max(worst,best[-1][1])
    return np.asarray(path),trial-x,float(worst)

def jobs(p,f):
    selected=[]
    pins=np.zeros(len(p),bool)
    for axis in range(3):
        for x,rows,ids,fixed in tiers._paths(p,f,axis):
            m=len(rows[0]['loop'])
            if m>768 or not all(len(row['loop'])==m for row in rows):continue
            if np.ptp([row['radius'] for row in rows])>.00004:continue
            ring=np.asarray(rows[0]['loop'])
            xy=x[ring,:2]
            # All existing interior stations must lie on the same generators.
            rims=[]
            for row in rows:
                q=np.asarray(row['loop'])
                nearest=np.argmin(np.sum((x[q,:2]-xy[:,None])**2,axis=-1),1)
                rim=q[nearest]
                if (len(np.unique(rim))<m or np.linalg.norm(x[rim,:2]-xy,axis=1).max()>.00004 or
                    np.ptp(x[rim,2])>.00004 or pins[rim].any()):break
                rims.append(rim)
            if len(rims)!=len(rows):continue
            # Only consecutive sections of the same untwisted wall.
            z=np.array([x[r[0],2] for r in rims])
            if np.any(np.diff(z)*(z[-1]-z[0])<.000001):continue
            seq=np.full(len(p),-999)
            seq[np.asarray(rims)]=np.arange(m)
            diff=(np.diff(np.c_[seq[f[ids]],seq[f[ids,0]]],axis=1))%m
            if ((diff>1)&(diff<m-1)).any():continue
            keep=set(np.flatnonzero(np.isin(np.asarray(rims),fixed).any(0)).tolist())
            take,peak=_arcs(xy,keep,.00418)
            motion=np.zeros_like(xy)
            if m<512:
                offset=_shifted(xy,rows[0]['center'],keep,.00418)
                if offset and len(offset[0])<len(take):take,motion,peak=offset
            if len(take)<4 or len(take)*2>=len(rows)*m:continue
            index=np.argmin(np.sum((xy[:,None]-xy[take])**2,axis=2),1)
            reg=[]
            for rim in [rims[0],rims[-1]]:
                use=rim[take]
                xy_new=x[use].copy()
                xy_new[:,:2]+=motion[take]
                reg.append((rim,use,use[index],np.roll(xy_new,-axis,1)))
            i,j=ring[:2]
            dirs=f[ids]
            flip=not ((dirs==i)&(np.roll(dirs,-1,1)==j)).any()
            delta=m*len(rows)-2*len(take)
            meta=dict(before=[m]*len(rows),after=len(take),delta_V=delta,depth_mm=peak,max_shift_mm=float(np.max(np.linalg.norm(motion[take],axis=1))),
                      axis=(2-axis)%3,removed_stations=len(rows)-2)
            trial=(reg,ids,flip,meta)
            if not tiers._compatible(p,f,selected+[trial]):continue
            pins[np.asarray(rims)]=True
            selected.append(trial)
    return selected,pins
