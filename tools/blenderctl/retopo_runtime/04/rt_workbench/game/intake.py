"""Read unmarked geometric sources. All optimization is in millimeters."""
from pathlib import Path
import hashlib,re,struct
from collections import defaultdict,Counter
import numpy as np
from ..regrid.source import shell,need
from ..regrid.intersect import audit


def unpack(data,fmt):
    if fmt=='.stl':
        need(len(data)>=84 and len(data)==84+50*struct.unpack_from('<I',data,80)[0],
             'expected binary STL')
        records=np.frombuffer(data,offset=84,dtype='<3f4,(3,3)<f4,<u2')
        need(len(records)>0 and records['f2'][0] in (0,32768) and np.all(records['f2']==records['f2'][0]) and b'COLOR=' not in data[:80], 'STL attributes require preservation')
        xyz=records['f1'].reshape(-1,3)
        v,j=np.unique(xyz,axis=0,return_inverse=True)
        return v.astype(float),j.reshape(-1,3)
    need(fmt=='.ply','expected unmarked binary STL or XYZ triangle PLY')
    head,sep,buf=data.partition(b'end_header\n')
    header=[line for line in head.splitlines() if not line.startswith(b'comment ')]
    need(sep and len(header)==8 and header[:2]==[b'ply',b'format binary_little_endian 1.0']
         and header[3:6]==[b'property float '+s for s in (b'x',b'y',b'z')]
         and re.fullmatch(rb'element vertex \d+',header[2]) and re.fullmatch(rb'element face \d+',header[6])
         and re.fullmatch(rb'property list uchar (u?int) vertex_indices',header[7]),
         'unsupported PLY encoding or protected attributes')
    n,m=[int(header[i].split()[-1]) for i in (2,6)]
    need(len(buf)==12*n+13*m,'wrong PLY byte count')
    v=np.frombuffer(buf,'<f4',count=n*3).reshape(-1,3)
    tri=np.frombuffer(buf,dtype='u1,3<u4',offset=n*12)
    need(np.all(tri['f0']==3),'triangulated PLY required')
    return v.astype(float),tri['f1'].astype(int)


def prepare(v,f,*,stitch=False):
    v,f=np.asarray(v,float),np.asarray(f)
    need(v.ndim==2 and v.shape[1]==3 and len(v)>=4 and np.isfinite(v).all()
         and f.ndim==2 and f.shape[1]==3 and f.dtype.kind in 'iu'
         and len(f)>=4 and f.min()>=0 and f.max()<len(v),'invalid coordinate or index')
    half=Counter((a,b) for x in f.tolist() for a,b in zip(x,x[1:]+x[:1]))
    need(max(half.values())==1,'repeated or inconsistently oriented edges')
    open_edges=[u for u in half if u[::-1] not in half]
    report=dict(raw_V=len(v),raw_T=len(f),open_edges=len(open_edges),pairs=[],max_shift_mm=0.)
    if open_edges:
        need(stitch,f'{len(open_edges)} unmatched boundary edges; automatic closure disabled')
        # Only numerical cracks. Each open edge must have exactly one opposing mate.
        eps=min(.00005,np.linalg.norm(np.ptp(v,axis=0))*6e-7)
        report.update(tolerance_mm=float(eps),boundary=open_edges)
        need(len(open_edges)<=4096,'too many unmatched edges for unique seam proof')
        edges=np.asarray(open_edges)
        adj=defaultdict(set)
        for a,b in open_edges:
            matches=np.where((np.linalg.norm(v[edges[:,1]]-v[a],axis=1)<=eps)&
                             (np.linalg.norm(v[edges[:,0]]-v[b],axis=1)<=eps))[0]
            need(len(matches)==1 and open_edges[matches[0]]!=(a,b),
                 'open design or ambiguous pairing at edge '+str((a,b)))
            d,c=open_edges[matches[0]]
            for x,y in ((a,c),(b,d)):
                if x!=y:adj[x].add(y)
        ids=np.arange(len(v))
        v=v.copy()
        for a,links in sorted(adj.items()):
            need(len(links)==1,'ambiguous seam endpoint')
            b=min(links)
            if a<b:
                ids[b]=a
                error=float(np.linalg.norm(v[a]-v[b])/2)
                report['pairs'].append([a,b,error])
                v[a]=(v[a]+v[b])*.5
                report['max_shift_mm']=max(error,report['max_shift_mm'])
        keep=np.flatnonzero(ids==np.arange(len(v)))
        v,f=v[keep],np.searchsorted(keep,ids[f])
    # deterministic oriented face order, including on arbitrary triangle permutations
    f=np.take_along_axis(f,(f.argmin(1)[:,None]+np.arange(3))%3,axis=1)
    f=f[np.lexsort(f.T[::-1])]
    stats=shell(v,f)
    hit=audit(v,f)
    need(not hit['hits'],'source self-contact '+str(hit['pairs'][:2]))
    stats['quad_budget']=min(stats['V']*4//5-stats['chi'],stats['T']*2//5)
    report.update(clean=stats,extent_mm=np.ptp(v,axis=0).tolist(),contacts=hit['hits'])
    return v,f,report


def read(path,unit,*,expected=None,stitch=False):
    need(unit in ('mm','m'),'explicit unit mm or m required')
    path=Path(path)
    raw=path.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    need(expected is None or sha==expected.lower(),'source bytes changed')
    v,f=unpack(raw,path.suffix.lower())
    v,f,report=prepare(v*(1000 if unit=='m' else 1),f,stitch=stitch)
    if path.suffix.lower()=='.stl':report['uniform_attribute_word']=int.from_bytes(raw[132:134],'little')
    report.update(sha256=sha,unit=unit,stitch=bool(stitch))
    return v,f,report


def graph(v,f,degrees=25.):
    # Independent of world axes. Chains end at junctions even on branched features.
    x,y,z=v[f].transpose(1,0,2)
    n=np.cross(y-x,z-x)
    n/=np.linalg.norm(n,axis=1)[:,None]
    owner={(a,b):i for i,t in enumerate(f.tolist()) for a,b in zip(t,t[1:]+t[:1])}
    links=defaultdict(set)
    smooth=defaultdict(list)
    planes=defaultdict(list)
    cutoff=np.cos(np.radians(degrees))
    for (a,b),i in owner.items():
        j=owner[b,a]
        dot=n[i]@n[j]
        if dot<cutoff:links[a].add(b)
        else:smooth[i].append(j)
        if dot>=1.-1e-8:planes[i].append(j)
    chains=[]
    for a in sorted(links,key=lambda i:(len(links[i])==2,i)):
        while links[a]:
            row=[a]
            while links[row[-1]]:
                u=row[-1]
                b=min(links[u])
                links[b].remove(u)
                links[u].remove(b)
                row.append(b)
                if b==a or len(links[b])!=1:break
            chains.append(row)
    def parts(adj):
        seen=set()
        for i in range(len(f)):
            if i in seen:continue
            todo=[i];seen.add(i)
            for k in todo:
                for j in adj[k]:
                    if j not in seen:
                        seen.add(j);todo.append(j)
            yield todo
    return chains,list(parts(smooth)),list(parts(planes))
