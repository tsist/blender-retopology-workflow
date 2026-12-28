"""Rebuild one regular revolved sheet. Pure coordinate input, no scene writes.

Rings share all their vertices with neighboring bands. Inputs are triangles
and/or quads of a full rotation. Explicitly reject holes, caps on axis, unequal
sampling, skewed seams or multiple sheets instead of guessing correspondences.
"""
from math import atan2, cos, dist, fsum, hypot, isfinite, sin, sqrt, tau


class Conflict(ValueError):
    """A protected or ambiguous edit. No result has been committed."""


def require(ok, message):
    if not ok:
        raise Conflict(message)


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def scale(a, k):
    return tuple(k*x for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    x,y,z = a
    u,v,w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


def unit(a):
    norm = hypot(*a)
    require(isfinite(norm) and norm > 0, "undefined axis or radial direction")
    return scale(a, 1/norm)


def point(p):
    try:
        q = tuple(map(float, p))
    except (TypeError,ValueError,OverflowError) as error:
        raise Conflict("invalid xyz triple") from error
    require(len(q)==3 and all(map(isfinite, q)), "expected a finite xyz triple")
    return q


def canonical(face):
    i = face.index(min(face))
    return face[i:]+face[:i]


def topology(vs, fs):
    neighbors = [set() for _ in vs]
    directed = {}
    lookup = {}
    for i, face in enumerate(fs):
        require(len(face) in (3,4) and all(type(v) is int and 0 <= v < len(vs) for v in face)
                and len(set(face)) == len(face), f"invalid triangle or quad at {i}")
        for a,b in zip(face, face[1:]+face[:1]):
            require((a,b) not in directed, f"duplicate directed edge {a},{b}")
            directed[a,b] = i
            neighbors[a].add(b)
            neighbors[b].add(a)
        lookup[canonical(face)] = i
    require(fs and all(neighbors), "empty mesh or loose points")
    return neighbors, directed, lookup


def estimate_axis(points, directed, eps):
    # An open end lies in a plane perpendicular to the axis, even if the
    # distribution of all vertices happens to have isotropic covariance.
    border = {}
    for a,b in directed:
        if (b,a) not in directed:
            require(a not in border, "branching boundary")
            border[a] = b
    if border:
        i = start = min(border)
        area = [0.,0.,0.]
        for _ in range(len(border)):
            require(i in border, "broken boundary")
            j = border[i]
            area = add(area, cross(sub(points[i],points[start]),sub(points[j],points[start])))
            i = j
            if i == start:
                break
        require(i==start and hypot(*area)>eps*eps, "undefined boundary plane")
        axis = unit(area)
    else:
        # For regular coaxial samples the two transverse variances coincide.
        # Removing the trace gives the axial eigenvalue twice the magnitude
        # of either other eigenvalue. Supply an axis if all three coincide.
        cov = [[fsum(p[i]*p[j] for p in points)/len(points) for j in range(3)] for i in range(3)]
        mean = sum(cov[i][i] for i in range(3))/3
        for i in range(3):
            cov[i][i] -= mean
        axis = max(cov, key=lambda row: hypot(*row))
        require(hypot(*axis)>eps*sqrt(mean), "ambiguous axis; provide axis explicitly")
        for _ in range(36):
            axis = unit(tuple(dot(row,axis) for row in cov))
    return axis if axis[max(range(3),key=lambda i:abs(axis[i]))]>0 else scale(axis,-1)


def recover(points, axis, anchor, neighbors, eps):
    """Find loops from actual same-profile edges, then check angular registration."""
    axial = [dot(p,axis) for p in points]
    radial = [sub(p,scale(axis,h)) for p,h in zip(points,axial)]
    radii = [hypot(*p) for p in radial]
    require(min(radii)>eps, "axis vertex or cap not supported")
    u = unit(radial[anchor])
    v = cross(axis,u)
    coords = list(zip(radii,axial))
    loops = []
    profile = []
    ids = [-1]*len(points)
    for seed in range(len(points)):
        if ids[seed] != -1:
            continue
        cycle = []
        stack = [seed]
        ids[seed] = len(loops)
        while stack:
            i = stack.pop()
            require(dist(coords[seed],coords[i]) <= eps, "ambiguous ring or accumulated drift")
            cycle.append(i)
            same = [j for j in neighbors[i] if dist(coords[i],coords[j])<=eps]
            require(len(same)==2, f"expected two angular neighbors at vertex {i}")
            for j in same:
                if ids[j] == -1:
                    ids[j] = len(loops)
                    stack.append(j)
        n = len(cycle)
        require(n>=3 and (not loops or len(loops[0])==n), "unequal source ring counts")
        radius, h = (fsum(row)/n for row in zip(*(coords[i] for i in cycle)))
        require(radius*sin(tau/(2*n))>eps, "angular spacing below tolerance")
        ordered = [None]*n
        for i in cycle:
            angle = atan2(dot(radial[i], v),dot(radial[i], u))
            k = round(angle*n/tau)%n
            t = k*tau/n
            ideal = add(scale(u,radius*cos(t)),scale(v,radius*sin(t)))
            require(ordered[k] is None and dist(radial[i],ideal)<=eps,
                    f"twisted seam or irregular angular spacing at vertex {i}")
            ordered[k] = i
        loops.append(ordered)
        profile.append((radius,h))
    graph = [{ids[j] for i in ring for j in neighbors[i]}-{k} for k,ring in enumerate(loops)]
    require(all(1<=len(g)<=2 for g in graph), "profile has isolated or branching rings")
    ends = [k for k,g in enumerate(graph) if len(g)==1]
    require(len(ends) in (0,2), "multiple open sheets")
    candidates = ends or range(len(graph))
    inner = min(profile[k][0] for k in candidates)
    start = min((k for k in candidates if profile[k][0]<=inner+eps),key=lambda k: profile[k][1])
    order = [start]
    visited = {start}
    while len(order)<len(graph):
        nxt = graph[order[-1]]-visited
        require(nxt, "disconnected profile")
        k = min(nxt,key=lambda j:profile[j])
        order.append(k)
        visited.add(k)
    closed = not ends
    require(not closed or start in graph[order[-1]], "profile does not close")
    return [loops[i] for i in order], [profile[i] for i in order], closed, u, v, radial


def validate_bands(rings, pairs, directed, fs, lookup):
    # Keep the authored direction. A reversed winding must remain reversed.
    a,b = rings[0][:2]
    next_ids = set(rings[1])
    forward = (a,b) in directed and bool(next_ids.intersection(fs[directed[a,b]]))
    if not forward:
        for ring in rings:
            ring[1:] = ring[:0:-1]
    # Cover every source cell exactly once. Diagonals may alternate.
    tri_counts = []
    for j,k in pairs:
        split = 0
        for i in range(len(rings[j])):
            a,b,c,d = rings[j][i-1],rings[j][i],rings[k][i],rings[k][i-1]
            options = [((a,b,c,d),), ((a,b,c),(a,c,d)), ((a,b,d),(b,c,d))]
            for cells in options:
                keys = [canonical(face) for face in cells]
                if all(key in lookup for key in keys):
                    for key in keys:
                        del lookup[key]
                    split += len(keys)-1
                    break
            else:
                raise Conflict(f"missing or crossed cell in band {j}, sector {(i-1)%len(rings[j])}")
        tri_counts.append(split)
    require(not lookup, "unmatched faces outside the regular bands")
    return forward, tri_counts


def validate_section(section,pairs,eps):
    # Reject collisions in the generating section before building geometry.
    def orient(a,b,c):
        return ((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/dist(a,b)
    for idx,(i,j) in enumerate(pairs):
        a,b = section[i],section[j]
        require(dist(a,b)>eps, f"collapsed band {i}")
        for k,l in pairs[:idx]:
            c,d = section[k],section[l]
            if i==l or j==k:
                x,o,y = (c,a,b) if i==l else (a,b,d)
                require(abs(orient(x,o,y))>eps or dot(sub(x,o),sub(y,o))<0,
                        f"folded bands {i},{k}")
                continue
            if any(max(a[q],b[q])+eps<min(c[q],d[q]) or max(c[q],d[q])+eps<min(a[q],b[q])
                   for q in (0,1)):
                continue
            def separated(x,y,w,z):
                u,v = orient(x,y,w),orient(x,y,z)
                return min(u,v)>eps or max(u,v)<-eps
            require(separated(a,b,c,d) or separated(c,d,a,b),f"intersecting bands {i},{k}")


def propagate(counts, links, requests, locked=()):
    """Coordinate equal-count boundaries along any graph of quad patches.

    IDs are consecutive, starting at zero. A link (a,b) represents one
    equal-count constraint, such as two opposite sides of a regular grid.
    Adjacent patches use the same ID for their common edge. Independent
    families retain their own counts. Never resolve a conflict by rounding.
    """
    old = list(counts)
    lock = list(locked)
    require(isinstance(requests,dict), "expected boundary ID to count mapping")
    def valid_id(i):
        return type(i) is int and 0<=i<len(old)
    require(old and all(valid_id(i) for i in [*lock,*requests]), "invalid boundary ID")
    require(all(type(n) is int and n>0 for n in [*old,*requests.values()]),
            "segment counts must be positive integers")
    graph = [set() for _ in old]
    for edge in links:
        require(len(edge)==2 and all(valid_id(i) for i in edge), "invalid count link")
        a,b = edge
        graph[a].add(b)
        graph[b].add(a)
    seen = set()
    result = old.copy()
    groups = []
    lock = set(lock)
    for k in range(len(old)):
        if k in seen:
            continue
        todo = [k]
        seen.add(k)
        group = []
        while todo:
            i = todo.pop()
            group.append(i)
            for j in graph[i]:
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        group.sort()
        wanted = {i:requests[i] for i in group if i in requests}
        protected = {i:old[i] for i in group if i in lock}
        fixed = set(wanted.values()) | set(protected.values())
        if len(fixed)>1:
            raise Conflict(f"inconsistent shared counts {wanted}, locked boundaries {protected}")
        if not fixed:
            fixed = {old[i] for i in group}
            require(len(fixed)==1, f"ambiguous counts in {group}; specify a count")
        n, = fixed
        for i in group:
            result[i] = n
        groups.append(dict(boundaries=group,segments=n,requested=sorted(wanted),
                           locked=sorted(protected)))
    return dict(counts=result,groups=groups,changed=[i for i,n in enumerate(result) if n!=old[i]])


def rebuild(vertices, faces, segments, radius_delta=0.0, locked=(), *, anchor=0,
            axis=None, tolerance=None):
    """Resample a full shell in local meters. No mutation, including on failure.

    'anchor' is a source vertex index defining the zero-angle ray. 'axis' is
    an optional xyz direction through the centroid. 'segments' is a count
    or a mapping {source ring ID: count}. All directions along one unbroken
    family of quad strips must agree. 'locked' names zero-based ring IDs
    from preview. A lock protects positions and count, not face diagonals.
    Radius change is applied to the outermost loop(s) only.
    """
    try:
        vs = [point(p) for p in vertices]
        fs = [tuple(f) for f in faces]
        locked = list(locked)
    except TypeError as error:
        raise Conflict("expected iterable coordinates, faces and locked ring IDs") from error
    require(type(anchor) is int and 0<=anchor<len(vs), "invalid anchor")
    require(type(radius_delta) in (int,float) and abs(radius_delta)<3.4e38, "invalid radial edit")
    require(tolerance is None or type(tolerance) in (int,float), "invalid profile tolerance")
    origin = tuple(fsum(values)/len(vs) for values in zip(*vs))
    pts = [sub(p,origin) for p in vs]
    span = max(hypot(*p) for p in pts)
    eps = span*1.e-5 if tolerance is None else float(tolerance)
    require(isfinite(eps) and 0<eps<span, "invalid profile tolerance")
    neighbors, directed, lookup = topology(vs,fs)
    axis = estimate_axis(pts,directed,eps) if axis is None else unit(point(axis))
    source, section, closed, u, v, radial = recover(pts,axis,anchor,neighbors,eps)
    count, previous = len(source),len(source[0])
    require(count<=2048, "profile too large for intersection check")
    pairs = [(j,(j+1)%count) for j in range(count if closed else count-1)]
    forward, splits = validate_bands(source,pairs,directed,fs,lookup)
    if not forward:
        v = scale(v,-1)
    validate_section(section,pairs,eps)
    requests = dict(segments) if isinstance(segments,dict) else {0:segments}
    require(requests and all(type(i) is int and 0<=i<count for i in [*requests,*locked]),
            "invalid ring index or missing segment request")
    require(all(type(n) is int and 3<=n<=8192 for n in requests.values()),"expected 3..8192 segments")
    propagation = propagate([previous]*count,pairs,requests,locked)
    n = propagation["counts"][0]
    require(n*count<=1_000_000,"output would exceed vertex budget")
    top = max(r for r,h in section)
    outer = [j for j,(r,h) in enumerate(section) if top-r<=eps]
    affected = [j for j in range(count) if n!=previous or (j in outer and radius_delta)]
    conflicts = sorted(set(locked).intersection(affected))
    require(not conflicts, f"locked rings {conflicts}: cannot apply {previous}->{n} or radius change")
    new = [(r+(radius_delta if j in outer else 0.),h) for j,(r,h) in enumerate(section)]
    require(min(r for r,h in new)*sin(tau/(2*n))>eps, "collapsed radius or angular spacing")
    if radius_delta:
        require(all(r<top+radius_delta-eps for j,(r,h) in enumerate(section) if j not in outer),
                "outer radius would pass another ring")
        validate_section(new,pairs,eps)
    rings = [list(range(j*n,(j+1)*n)) for j in range(count)]
    output = []
    for j,(r,h) in enumerate(new):
        center = add(origin,scale(axis,h))
        for i in range(n):
            # Retain exact coordinates on rays present in both samplings.
            index, remainder = divmod(i*previous,n)
            if not remainder:
                src = source[j][index]
                pos = vs[src]
                if radius_delta and j in outer:
                    pos = add(pos,scale(unit(radial[src]),radius_delta))
            else:
                angle = tau*i/n
                pos = add(center,add(scale(u,r*cos(angle)),scale(v,r*sin(angle))))
            require(max(map(abs,pos))<3.4e38, "output exceeds Blender coordinate range")
            output.append(pos)
    if radius_delta < 0:
        # Shared rays retain their exact source offsets. A safe mean section
        # can still invert the wall locally, even after changing segment count.
        outside = set(outer)
        for i in range(n):
            angle = tau*i/n
            ray = add(scale(u,cos(angle)),scale(v,sin(angle)))
            min_outer = float("inf")
            max_inner = 0.
            for j,ring in enumerate(rings):
                rel = sub(output[ring[i]],origin)
                if j in outside:
                    # Signed projection catches a corner moved through the axis.
                    min_outer = min(min_outer,dot(rel,ray))
                else:
                    max_inner = max(max_inner,hypot(*cross(axis,rel)))
            require(min_outer-max_inner>eps,
                    f"insufficient radial clearance at sector {i}: "
                    f"outer {min_outer:.9g}, inner {max_inner:.9g}, tolerance {eps:.9g}")
    polys = []
    bands = []
    for j,k in pairs:
        first = len(polys)
        for i in range(n):
            a = (i+1)%n
            polys.append((rings[j][i],rings[j][a],rings[k][a],rings[k][i]))
        geometry = j in affected or k in affected
        topology_changed = bool(splits[j] or n!=previous)
        bands.append(dict(id=j,rings=[j,k],segments=n,first_face=first,face_count=n,
                          joined_pairs=splits[j] if n==previous else 0,source_split_cells=splits[j],
                          geometry_changed=geometry,topology_changed=topology_changed,
                          affected=geometry or topology_changed))
    profile = [dict(id=j,radius=r,original_radius=section[j][0],axial=h,
                    start=rings[j][0],source_start=source[j][0],segments=n,
                    incident_bands=[a for a,b in pairs if j in (a,b)])
               for j,(r,h) in enumerate(new)]
    preview = dict(origin=origin,axis=axis,closed=closed,anchor=anchor,phase=u,
                   winding=1 if forward else -1,tolerance=eps,source_segments=previous,
                   segments=n,requested_rings=sorted(requests),locked=sorted(set(locked)),
                   outer_rings=outer,radius_delta=radius_delta,affected_rings=affected,
                   propagation=propagation,
                   affected_bands=[b["id"] for b in bands if b["affected"]],
                   geometry_bands=[b["id"] for b in bands if b["geometry_changed"]],
                   topology_bands=[b["id"] for b in bands if b["topology_changed"]],
                   boundary_rings=[] if closed else [0,count-1],profile=profile,bands=bands)
    return dict(vertices=output,faces=polys,rings=rings,source_rings=source,preview=preview)
