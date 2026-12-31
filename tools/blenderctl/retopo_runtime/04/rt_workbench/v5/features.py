"""Stable rest-space correspondence, with no reference mesh in the draw scenes."""
import numpy as np
import hashlib
from ..regrid.distance import TriangleIndex
from ..regrid.source import need

def token(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()

def project(x,faces,points,index=None):
    """Exact closest triangle with a clamped edge fallback for exterior feet."""
    if index is None:index=TriangleIndex(x,faces)
    distance,which=index.nearest(points)
    support=faces[which].astype(np.int32)
    a,b,c=x[support].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    den=np.einsum('ij,ij->i',n,n)
    need((den>0).all(),'degenerate support')
    def dot(u,v):return np.einsum('ij,ij->i',u,v)
    y=dot(np.cross(points-a,c-a),n)/den
    z=dot(np.cross(b-a,points-a),n)/den
    w=np.column_stack((1-y-z,y,z))
    best=np.where(w.min(1)>=0,distance,np.inf)
    for i,(l,r) in enumerate(((a,b),(b,c),(c,a))):
        d=r-l
        k=(dot(points-l,d)/dot(d,d)).clip(0,1)
        err=np.linalg.norm(l+k[:,None]*d-points,axis=1)
        take=err<best
        best[take]=err[take]
        w[take]=0.
        w[take,i]=1-k[take]
        w[take,(i+1)%3]=k[take]
    need(np.allclose(w.sum(1),1.,atol=1e-10) and w.min()>=0,'invalid attachment')
    need(np.abs(best-distance).max()<1.e-6,'closest-point mismatch')
    return support,w,distance

def transfer(d,ids,w):
    return np.einsum('ijk,ij->ik',d[ids],w)

def describe(v,t):
    """Patch IDs are the initial minimum incident face of a smooth connected region.
    All indices survive position-only edits. Crease curves separate patch supports.
    """
    n=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    n/=np.linalg.norm(n,axis=1)[:,None]
    edges=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    a=np.sort(edges,axis=1).astype(np.int64)
    ix=np.argsort(a[:,0]*len(v)+a[:,1],kind='stable').reshape(-1,2)
    need(np.array_equal(edges[ix[:,0]],edges[ix[:,1],::-1]),'bad shell or edge')
    l,r=(ix//3).T
    cos=(n[l]*n[r]).sum(1)
    creases=edges[ix[cos<np.cos(np.deg2rad(32)),0]]
    gram=np.zeros((len(v),3,3))
    dyad=n[:,:,None]*n[:,None,:]
    for f in t.T:np.add.at(gram,f,dyad)
    # Do not classify a densely sampled curved ridge as a hard three-way corner.
    protected=(np.linalg.eigvalsh(gram)[:,0]>.17)&(np.bincount(creases.ravel(),minlength=len(v))>=3)
    def chart(cut):
        group=np.arange(len(t),dtype=np.int32)
        u=l[cos>=cut];z=r[cos>=cut]
        while True:
            i,j=group[u],group[z];m=i!=j
            if not m.any():break
            np.minimum.at(group,np.maximum(i[m],j[m]),np.minimum(i[m],j[m]))
            group=group[group]
        return group
    planar=chart(1.-2.e-9)
    smooth=chart(np.cos(np.deg2rad(32)))
    lengths=np.bincount(planar)
    count=np.bincount(smooth)
    # Measure plane residual relative to the first supporting triangle.
    residual=np.max(np.abs(((v[t]-v[t[planar,0]][:,None])*n[planar,None]).sum(2)),axis=1)
    return dict(protected=protected,crease=creases,charts=smooth,planes=planar),dict(
        hard_corners=int(protected.sum()),creases=len(creases),patches=int((count>0).sum()),
        multi_face_planes=int((lengths>=2).sum()),max_plane_residual_mm=float(residual.max()),
        patch_hash=token(smooth),plane_hash=token(planar),corner_hash=token(protected))
