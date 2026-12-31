# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure chart kernel adapted from the project's local patch tools.

Only the validated bridge and single-hole templates are needed at runtime.
The edge sweep is also used to validate the selected source before replacement.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import dist, isfinite, sqrt, floor


class Rejected(ValueError):
    """Input or candidate cannot satisfy the stated constraints."""


def require(ok, why):
    if not ok:
        raise Rejected(why)


def points(vs):
    pts = tuple(tuple(float(x) for x in p) for p in vs)
    require(all(len(p) == 3 and all(map(isfinite, p)) for p in pts), 'invalid 3D coordinates')
    return pts


def mix(a, b, t):
    return tuple(x + t * (y-x) for x,y in zip(a,b))


def sub(a, b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a, b):
    x,y,z = a
    u,v,w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def mean(pts):
    return tuple(sum(axis)/len(axis) for axis in zip(*pts))


def pairs(q):
    return zip(q, q[1:] + q[:1])


def edge(i,j):
    return (i,j) if i < j else (j,i)


def topology(n, qs):
    users = defaultdict(list)
    links = [set() for _ in range(n)]
    for k,q in enumerate(qs):
        require(len(q)==len(set(q))==4 and all(type(i) is int and 0<=i<n for i in q), 'bad quad')
        for i,j in pairs(q):
            used = users[edge(i,j)]
            require(not used or (len(used)==1 and used[0][1:]==(j,i)), 'non-manifold or reversed seam')
            used.append((k,i,j))
            links[i].add(j)
            links[j].add(i)
    border = defaultdict(int)
    for (i,j), uses in users.items():
        if len(uses)==1:
            border[i]+=1
            border[j]+=1
    require(border and all(x==2 for x in border.values()), 'boundary has branches or is closed in 3D')
    seen = set()
    todo = [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(links[i]-seen)
    require(len(seen)==n, 'disconnected or unused points')
    return users,links,frozenset(border)


def normal(v, q):
    a,b,c,d = (v[i] for i in q)
    return cross(sub(c,a),sub(d,b))


def local_chart(v,qs,edges):
    # Restrict a patch to a graph over one dominant coordinate plane.
    overall=mean([normal(v,q) for q in qs])
    axis=max(range(3),key=lambda j:abs(overall[j]))
    side=1 if overall[axis]>0 else -1
    xy=[(p[(axis+1)%3],side*p[(axis+2)%3]) for p in v]
    extent=max(max(c)-min(c) for c in zip(*xy))
    require(0<extent<1e70, 'invalid chart extent')
    tol=extent*1e-10
    def det(a,b,c):
        x,y=xy[a];u,w=xy[b];r,s=xy[c]
        return (u-x)*(s-y)-(w-y)*(r-x)
    for q in qs:
        for k,i in enumerate(q):
            j=q[(k+1)%4]
            length=dist(xy[i],xy[j])
            scale=length*dist(xy[q[k-1]],xy[i])
            require(length>tol and det(q[k-1], i,j)>max(tol*tol,scale*1e-8),
                    'fold, concavity or degenerate corner')
    check_edges(xy,edges,tol)


def check_edges(xy,edges,tol):
    """Sweep non-adjacent projected edges, including T joints and collinear overlap."""
    def det(a,b,c):
        x,y=xy[a];u,w=xy[b];r,s=xy[c]
        return (u-x)*(s-y)-(w-y)*(r-x)
    boxes=[]
    for a,b in edges:
        x,y=xy[a];u,w=xy[b]
        boxes.append((min(x,u),max(x,u),min(y,w),max(y,w),a,b))
    active=[]
    budget=3000000
    for lo,hi,bot,top,a,b in sorted(boxes):
        budget-=len(active)
        require(budget>=0, '边投影相互遮挡过多，请缩小选区或分块处理')
        active=[e for e in active if e[0]>=lo-tol]
        for _,ll,hh,c,d in active:
            if hh<bot-tol or ll>top+tol:
                continue
            if a in (c,d) or b in (c,d):
                i = a if a in (c,d) else b
                j = b if i==a else a
                k = d if i==c else c
                require(abs(det(i,j,k))>tol*tol or dot(sub(xy[j],xy[i]),sub(xy[k],xy[i]))<0,
                        'coincident outgoing edges')
                continue
            def apart(x,y,z,t):
                r,s=det(x,y,z),det(x,y,t)
                eps=tol*dist(xy[x],xy[y])
                return min(r,s)>eps or max(r,s)<-eps
            require(apart(a,b,c,d) or apart(c,d,a,b), 'projected overlap or T junction')
        active.append((hi,bot,top,a,b))


@dataclass(frozen=True)
class Patch:
    vertices: tuple
    faces: tuple

    def __post_init__(self):
        v=points(self.vertices)
        qs=tuple(tuple(q) for q in self.faces)
        require(v and qs,'empty patch')
        edges,links,border=topology(len(v),qs)
        local_chart(v,qs,edges)
        object.__setattr__(self,'vertices',v)
        object.__setattr__(self,'faces',qs)

    def boundary(self):
        return topology(len(self.vertices),self.faces)[2]

    def poles(self):
        _,links,border=topology(len(self.vertices),self.faces)
        return {i:len(a) for i,a in enumerate(links) if i not in border and len(a)!=4}

def _at(path,u,closed):
    n=len(path) if closed else len(path)-1
    x=u*n
    i=min(n-1,floor(x))
    return mix(path[i],path[(i+1)%len(path)],x-i)


def bridge(a,b,*,closed=False,rows=4,offset=0,locked_counts=None):
    """Between co-directed chains. A band of 2→4 cells absorbs even count differences."""
    a,b=points(a),points(b)
    m,n=len(a)-int(not closed),len(b)-int(not closed)
    require(min(m,n)>=(3 if closed else 1), 'insufficient samples')
    require((m+n)%2==0, 'odd boundary; locked counts cannot be zipped with quads')
    require(locked_counts is None or tuple(locked_counts)==(m,n),'requested change to a locked segment count')
    require(type(rows) is int and rows>0 and type(offset) is int and offset>=0,'invalid rows or offset')
    if m>n:
        p=bridge(b,a,closed=closed,rows=rows,offset=offset)
        return Patch(p.vertices,[q[::-1] for q in p.faces])
    delta=(n-m)//2
    require(2*delta<=m and (not delta or rows>=3),'insert another strip: transition exceeds one band')
    require(offset+2*delta<=m,'transition exceeds strip end')
    # Increasing density in selected two-cell blocks, with a surrounding row on each side.
    # A closed hole needs the transitions around the circumference. Grouping
    # all of them on one side can fold the opposite wall of a narrow annulus.
    special=({int((i+.5)*m/delta)-1 for i in range(delta)}
             if closed else {offset+2*i for i in range(delta)})
    cuts=[]
    i=j=0
    while i<m:
        cuts.append((i,j,i in special))
        if i in special: i+=2; j+=4
        else: i+=1; j+=1
    split=(rows-1)//2
    vs=[];qs=[];grid=[]
    for r in range(rows+1):
        count=m if r<=split else n
        row=[]
        raised={j+2 for i,j,yes in cuts if yes and r==split+1}
        for k in range(count+int(not closed)):
            if r==0: p=a[k]
            elif r==rows: p=b[k]
            else:
                u=k/count
                t=(r+(0.42 if k in raised else 0))/rows
                p=mix(_at(a,u,closed),_at(b,u,closed),t)
            row.append(len(vs)); vs.append(p)
        if closed: row.append(row[0])
        grid.append(row)
    for r in range(rows):
        l,h=grid[r],grid[r+1]
        if r==split:
            for i,j,yes in cuts:
                if not yes:qs.append((l[i],l[i+1],h[j+1],h[j]))
                else:
                    qs.extend(((l[i],l[i+1],h[j+1],h[j]),
                               (l[i+1],h[j+3],h[j+2],h[j+1]),
                               (l[i+1],l[i+2],h[j+4],h[j+3])))
        else:
            qs.extend((l[i],l[i+1],h[i+1],h[i]) for i in range(len(l)-1))
    return Patch(vs,qs)


def perforated(outer,inner,*,rows=4,offset=0,locked_counts=None):
    """One planar hole. Outer and inner rings have matching winding and start rays, no duplicate end."""
    outer,inner=points(outer),points(inner)
    p=bridge(outer,inner,closed=True,rows=rows,offset=offset,locked_counts=locked_counts)
    vs=p.vertices
    ref=normal(vs,p.faces[0])
    span=max(dist(vs[0],x) for x in vs)
    require(all(abs(dot(ref,sub(x,vs[0])))<=1e-8*span*sqrt(dot(ref,ref)) for x in vs),'expected a planar plate')
    def area(ring):
        return abs(sum(dot(ref,cross(sub(a,vs[0]),sub(b,vs[0]))) for a,b in pairs(ring)))
    require(area(outer)>area(inner),'outer loop must enclose the hole')
    return p
