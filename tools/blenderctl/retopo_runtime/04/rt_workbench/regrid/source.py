"""Strict binary STL ingestion, canonical oriented triangles and closed-shell budget."""
import hashlib
import struct
from pathlib import Path
import numpy as np


def need(ok, why):
    if not ok:
        raise ValueError(why)


def shell(points, faces):
    v = np.asarray(points, float)
    need(len(v) >= 4 and v.shape == (len(v),3) and np.isfinite(v).all(), "invalid vertex")
    need(len(np.unique(v,axis=0)) == len(v), "coincident vertex")
    successors = [{} for _ in v]
    n = len(faces)
    count = 0
    volume = 0.
    for face in faces:
        f = list(map(int,face))
        need(len(f) >= 3 and min(f)>=0 and max(f)<len(v) and len(set(f))==len(f), "invalid polygon")
        count += len(f)
        for i,x in enumerate(f):
            link = successors[x]
            need(f[i-1] not in link, "duplicate directed edge")
            link[f[i-1]] = f[(i+1)%len(f)]
    # A single closed link at every vertex rules out pinched fans and open edges.
    for link in successors:
        need(len(link)>=3, "loose or low-valence vertex")
        x = first = next(iter(link))
        seen = set()
        while x in link and x not in seen:
            seen.add(x)
            x = link[x]
        need(x==first and len(seen)==len(link), "open or split fan")
    seen, stack = {0}, [0]
    while stack:
        diff = successors[stack.pop()].keys() - seen
        seen.update(diff)
        stack.extend(diff)
    need(len(seen)==len(v), "multiple shells")
    triangles = np.array([(f[0],b,c) for f in faces for b,c in zip(f[1:],f[2:])])
    a,b,c = (v[triangles[:,i]]-v.mean(axis=0) for i in range(3))
    normal = np.cross(b-a,c-a)
    need(np.linalg.norm(normal,axis=1).min()>1e-10, "degenerate triangle")
    volume = float(np.sum(a*normal)/6)
    need(volume>0, "inward shell")
    chi = len(v)-count//2+n
    return dict(V=len(v), E=count//2, F=n, T=len(triangles), chi=chi,
                volume_mm3=volume, quads=sum(len(f)==4 for f in faces),
                ceiling=min((len(triangles)-1)//2, len(v)-chi-1))


def read(path, expected=None):
    path = Path(path)
    need(path.suffix.lower()=='.stl', "binary STL input only")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    need(expected is None or digest==expected.lower(), "input bytes changed")
    need(len(raw)>=84 and len(raw)==84+50*struct.unpack_from('<I',raw,80)[0], "invalid binary STL size")
    xyz = np.frombuffer(raw, dtype='<3f4,(3,3)<f4,<u2', offset=84)['f1'].reshape(-1,3)
    v, inv = np.unique(xyz, axis=0, return_inverse=True)
    t = inv.reshape(-1,3)
    f = np.take_along_axis(t,(np.argmin(t,axis=1)[:,None]+np.arange(3))%3,axis=1)
    f = f[np.lexsort(f.T[::-1])]
    return v.astype(float), f, dict(shell(v,f), sha256=digest,unit="mm")


def reduced(source, result):
    need(result['chi']==source['chi'] and result['T']<source['T'] and result['V']<source['V'],
         "topology changed or no real reduction")
    need(result['F']==result['quads'] and result['T']==2*result['F'] and result['F']<=source['ceiling'],
         "pure quad budget exceeded")
