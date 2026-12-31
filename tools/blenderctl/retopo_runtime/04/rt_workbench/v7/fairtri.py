"""Planar runtime triangulation. Apply once, before binding a frozen rest tier.

Only for closed oriented unmarked mechanical meshes (mm, flat shading).
Never remesh a deformed tier. No feature data, edit IDs or UVs are inferred.
"""
from collections import deque
import math
import numpy as np

_MIN = math.sin(math.radians(3))


def _quality(a, b, c):
    x, y, z = b[0]-a[0], b[1]-a[1], b[2]-a[2]
    u, v, w = c[0]-a[0], c[1]-a[1], c[2]-a[2]
    nx, ny, nz = y*w-z*v, z*u-x*w, x*v-y*u
    cross = math.hypot(nx, ny, nz)
    if cross <= 1.e-10:
        return None
    s, m, l = sorted((math.dist(a,b), math.dist(b,c), math.dist(c,a)))
    # The smallest angle is also the one with the smallest sine.
    return (nx/cross, ny/cross, nz/cross), cross/(l*m), l/s


def _edges(a,b,c):
    return ((a,b), (b,c), (c,a))


def _corner(a,b,c):
    return ((a,b,c), (b,c,a), (c,a,b))


def _measure(q):
    return dict(long=sum(x[2]>20 for x in q), extreme=sum(x[1]<_MIN for x in q),
                peak=max(x[2] for x in q), min_deg=math.degrees(math.asin(min(x[1] for x in q))))


def _pair_score(r,s):
    return (int(r[2]>20)+int(s[2]>20)+int(r[1]<_MIN)+int(s[1]<_MIN),
            max(r[2],s[2],1/r[1],1/s[1]), -min(r[1],s[1]))


def _flat(p, t, rule):
    xyz = p.tolist()
    # Keep the *actual* float32 metre surface coplanar as well.
    game = ((p*.001).astype('f').astype(float)*1000).tolist()
    faces = list(map(tuple, t.tolist()))
    q = [_quality(xyz[a],xyz[b],xyz[c]) for a,b,c in faces]
    if None in q:
        return t, dict(skipped='degenerate input')
    pre = _measure(q)
    incident = {(a,b):(i,c) for i,f in enumerate(faces) for a,b,c in _corner(*f)}
    if len(incident)!=3*len(faces) or any((b,a) not in incident for a,b in incident):
        return t,dict(skipped='requires oriented closed triangles')
    edges = deque((a,b) for a,b in incident if a<b)
    swaps = 0
    while edges and swaps < 8*len(faces):
        a,b = edges.popleft()
        if (a,b) not in incident or (b,a) not in incident:
            continue
        i,c = incident[a,b]
        j,d = incident[b,a]
        if c==d or (c,d) in incident or (d,c) in incident:
            continue
        x,y = q[i],q[j]
        if math.dist(x[0],y[0])>1.e-11:
            continue
        u = _quality(xyz[c],xyz[d],xyz[b])
        v = _quality(xyz[d],xyz[c],xyz[a])
        if not u or not v or max(math.dist(x[0],u[0]),math.dist(x[0],v[0]))>1.e-11:
            continue
        if rule=='angle':
            if min(u[1],v[1]) <= min(x[1],y[1])+1.e-12:
                continue
        elif _pair_score(u,v)>=_pair_score(x,y):
            continue
        l1 = _quality(game[a],game[b],game[c])
        l2 = _quality(game[b],game[a],game[d])
        if not l1 or not l2 or math.dist(l1[0],l2[0])>1.e-10:
            continue
        s1 = _quality(game[c],game[d],game[b])
        s2 = _quality(game[d],game[c],game[a])
        if not s1 or not s2 or max(math.dist(l1[0],s1[0]),math.dist(l1[0],s2[0]))>1.e-10:
            continue
        del incident[a,b], incident[b,a]
        for k,f,r in ((i,(c,d,b),u), (j,(d,c,a),v)):
            faces[k], q[k] = f,r
            for s,h,z in _corner(*f):
                incident[s,h] = k,z
                if z!=a and z!=b:
                    edges.append((s,h))
        swaps += 1
    return np.array(faces,dtype=t.dtype),dict(rule=rule,swaps=swaps,before=pre,after=_measure(q))


def _patches(p,t):
    """Retriangulate small disks spanning the worst fan tails by interval DP."""
    xyz = p.tolist()
    game = ((p*.001).astype('f').astype(float)*1000).tolist()
    faces = list(map(tuple, t.tolist()))
    q = [_quality(xyz[a],xyz[b],xyz[c]) for a,b,c in faces]
    g = [_quality(game[a],game[b],game[c]) for a,b,c in faces]
    pre = _measure(q)
    if None in g:
        return t,dict(disks=0,changed=0,before=pre,after=pre)
    incident = {(a,b):(i,c) for i,f in enumerate(faces) for a,b,c in _corner(*f)}
    accepted = seen = 0
    floor = min(v[1] for v in q)
    low = min(v[1] for v in g)
    def cost(v):
        return int(v[2]>20),int(v[1]<_MIN),v[2],1/v[1]
    def join(x,y):
        return x[0]+y[0],x[1]+y[1],max(x[2],y[2]),max(x[3],y[3])
    zero=(0,0,0.,0.)
    for seed in sorted(range(len(q)),key=lambda i:-q[i][2])[:64]:
        if q[seed][2]<=20:
            continue
        n,h=q[seed][0],g[seed][0]
        ring=list(faces[seed])
        ids=[seed]
        # Adding only unseen corners preserves a disk with no interior point.
        # Bound the cubic interval search to a dozen nearby boundary edges.
        while len(ring)<13:
            extend=[]
            for j,b in enumerate(ring):
                a=ring[j-1]
                i,z=incident[b,a]
                if z in ring or math.dist(q[i][0],n)>1.e-11 or math.dist(g[i][0],h)>1.e-10:
                    continue
                extend.append((math.dist(xyz[a],xyz[b]),j,i,z))
            if not extend:break
            _,j,i,z=max(extend)
            ring.insert(j,z)
            ids.append(i)
        if len(ids)<3:continue
        seen+=1
        size=len(ring)
        # Each entry fills one oriented boundary chain and its closing chord.
        # Positive orientation of every triangle and a simple disk boundary
        # give unit coverage. Forbid chords already occupied outside the disk.
        table={(k,k+1):(zero,[]) for k in range(size-1)}
        for gap in range(2,size):
            for i in range(size-gap):
                j=i+gap
                a,c=ring[i],ring[j]
                if gap<size-1 and (a,c) in incident and (incident[a,c][0] not in ids or incident[c,a][0] not in ids):
                    continue
                best=None
                for k in range(i+1,j):
                    if (i,k) not in table or (k,j) not in table:continue
                    b=ring[k]
                    u=_quality(xyz[a],xyz[b],xyz[c])
                    if not u or math.dist(u[0],n)>1.e-11 or u[1]<floor:continue
                    v=_quality(game[a],game[b],game[c])
                    if not v or math.dist(v[0],h)>1.e-10 or v[1]<low:continue
                    left,l=table[i,k]
                    right,r=table[k,j]
                    score=join(cost(u),join(left,right))
                    if best is None or score<best[0]:
                        best=score,l+r+[((a,b,c),u,v)]
                if best:table[i,j]=best
        if (0,size-1) not in table:continue
        value,replacement=table[0,size-1]
        old=zero
        for i in ids:old=join(old,cost(q[i]))
        if value[:3]>=old[:3] or any(x>y for x,y in zip(value[:3],old[:3])):continue
        for i in ids:
            for e in _edges(*faces[i]):del incident[e]
        for i,(f,u,v) in zip(ids,replacement):
            faces[i],q[i],g[i]=f,u,v
            for x,y,z in _corner(*f):incident[x,y]=i,z
        accepted+=1
    return np.array(faces,dtype=t.dtype),dict(disks=seen,changed=accepted,before=pre,after=_measure(q))


def _profile(y,z):
    a=y[z]
    d=np.sort(np.linalg.norm(a-np.roll(a,1,axis=1),axis=2),axis=1)
    area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)
    ratio=d[:,2]/d[:,0]
    sine=area/(d[:,1]*d[:,2])
    return int((ratio>20).sum()),int((sine<_MIN).sum()),float(ratio.max()),-float(sine.min())


def _audit(p,t,f):
    from ..game import glb
    split = []
    for y in (p, (p*.001).astype('f').astype(float)*1000):
        old, new = glb._normal(y[t]), glb._normal(y[f])
        if np.max(abs(new-old))>1.e-9:
            raise ValueError('face direction changed')
        if y is p:
            split=[len(glb._split(y,z)[0]) for z in (t,f)]
            if split[1]>split[0]:
                raise ValueError('flat shading cost increased')
        elif any(v>u+1.e-10 for u,v in zip(_profile(y,t),_profile(y,f))):
            raise ValueError('metre quality regression')
    return split


def improve(p,t):
    """Return replacement rest indices and diagnostics, leaving both inputs intact."""
    p,t=np.asarray(p,float),np.asarray(t)
    f,d=_flat(p,t,'score')
    d['applied']=False
    if not d.get('swaps'):
        return t,d
    if d['after']['long']:
        f,region=_patches(p,f)
        d.update(disks=region['disks'],retriangulated=region['changed'],after=region['after'])
    before,after=d['before'],d['after']
    try:
        if (after['long']>before['long'] or after['extreme']>before['extreme'] or
            after['peak']>before['peak']+1.e-9 or after['min_deg']+1.e-9<before['min_deg']):
            raise ValueError('quality regression')
        d['split']=_audit(p,t,f)
        d['applied']=True
        return f,d
    except ValueError as e:
        d.update(applied=False,rejected=str(e),attempted=after,after=before)
        return t,d
