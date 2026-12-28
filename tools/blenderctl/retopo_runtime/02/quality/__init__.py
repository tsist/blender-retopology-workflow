"""Read-only comparison of two Blender Mesh objects in world millimetres.

Face indices refer to object.data, not an implicit modifier evaluation.
No ID creation, transforms, context changes or operator calls. See README.md.
"""
from collections import Counter, defaultdict
import math
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

_LIMIT = 12


def _get(collection, name, size=1, dtype=np.int32):
    values = np.empty(len(collection)*size, dtype)
    collection.foreach_get(name, values)
    return values if size == 1 else values.reshape(-1, size)


def _groups(count, pairs):
    """Union by size. Order the result by first element, not union order."""
    parent = [-1] * count
    def root(i):
        while parent[i] >= 0:
            if parent[parent[i]] >= 0:
                parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        a, b = root(int(i)), root(int(j))
        if a != b:
            if parent[a] > parent[b]:
                a, b = b, a
            parent[a] += parent[b]
            parent[b] = a
    keys = {}
    return np.fromiter((keys.setdefault(root(i), len(keys)) for i in range(count)),
                       dtype=np.int32, count=count)


def _representatives(ids, xyz):
    return [dict(face=int(i), position_mm=xyz[i].tolist()) for i in ids[:_LIMIT]]


def _closest(points, triangles):
    """Refine a BVH triangle hit in float64. Stable on long, thin triangles."""
    a,b,c = triangles.transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    def dot(x,y):
        return np.einsum('ij,ij->i',x,y)
    inside = np.ones(len(points),dtype=bool)
    nearest = np.zeros_like(points)
    best = np.full(len(points), np.inf)
    for u,v in ((a,b),(b,c),(c,a)):
        edge = v-u
        r = points-u
        inside &= dot(np.cross(edge,r),normal)>=0
        along = np.clip(dot(r,edge)/np.maximum(dot(edge,edge),1e-300),0,1)
        q = u + along[:,None]*edge
        d = dot(q-points,q-points)
        mask = d < best
        nearest[mask] = q[mask]
        best[mask] = d[mask]
    depth = dot(normal,points-a)/np.maximum(dot(normal,normal),1e-300)
    nearest[inside] = (points-normal*depth[:,None])[inside]
    return nearest


class _Surface:
    def __init__(self, ob, scale, origin):
        if ob.type != 'MESH' or ob.mode != 'OBJECT':
            raise ValueError("Pass mesh objects in Object Mode")
        mesh = ob.data
        matrix = np.asarray(ob.matrix_world, dtype=np.float64)
        self.xyz = (_get(mesh.vertices, "co", 3, np.float32) @
                    matrix[:3, :3].T + matrix[:3, 3]) * scale
        if not np.isfinite(self.xyz).all():
            raise ValueError("Nonfinite world coordinates")
        if origin is None:
            origin = self.xyz.mean(axis=0) if len(self.xyz) else np.zeros(3)
        self.origin = origin
        self.count = n = len(mesh.polygons)
        starts = _get(mesh.polygons, "loop_start")
        vertex = _get(mesh.loops, "vertex_index")
        edge = _get(mesh.loops, "edge_index")
        lengths = np.diff(np.append(starts, len(edge)))
        if np.any(lengths < 3):
            raise ValueError("Invalid polygon loop count")
        faces = np.repeat(np.arange(n,dtype=np.int32), lengths)
        ordered = np.argsort(edge,kind='stable')
        links = np.flatnonzero(np.diff(edge[ordered]) == 0)
        left, right = ordered[links], ordered[links+1]
        self.comp = _groups(n, zip(faces[left], faces[right]))
        nc = int(self.comp.max()) + 1 if n else 0
        self.first = np.full(len(self.xyz), -1, np.int32)
        self.first[vertex[::-1]] = faces[::-1]
        self.centers = np.add.reduceat(self.xyz[vertex], starts, axis=0)/lengths[:, None]
        if not np.isfinite(self.centers).all():
            raise ValueError("Invalid polygon centers")

        # Count topological boundary chains by component. Closed tunnels have no
        # boundary edges: Euler characteristic is checked independently below.
        deg = np.bincount(edge, minlength=len(mesh.edges))
        comp_corner = self.comp[faces]
        edge_owner = np.full(len(deg), -1, np.int32)
        edge_owner[edge] = comp_corner
        real = edge_owner >= 0
        endpoints = _get(mesh.edges, "vertices", 2)
        boundary = np.flatnonzero(deg == 1)
        b_parts = edge_owner[boundary]
        chain_first = []
        branches = []
        nv = len(self.xyz)
        if len(boundary):
            key = b_parts[:,None].astype(np.int64)*len(self.xyz)+endpoints[boundary]
            nodes, inv, bdegree = np.unique(key, return_inverse=True, return_counts=True)
            inv = inv.reshape(-1,2)
            chains = _groups(len(bdegree), inv)
            _, chain_first = np.unique(chains[inv[:,0]],return_index=True)
            branches = [(int(nodes[i] % nv), int(nodes[i] // nv), int(bdegree[i]))
                        for i in np.flatnonzero(bdegree != 2)]
        vkeys = np.unique(comp_corner.astype(np.int64)*len(self.xyz)+vertex)
        # Distinguish coincident coordinates with distinct indices (legal)
        # from one shared index used by separate edge-connected sheets.
        members = np.bincount(vkeys % max(1,nv),minlength=nv)
        shared = {}
        if (members > 1).any():
            for i in np.flatnonzero(members[vertex] > 1):
                shared.setdefault(int(vertex[i]),{}).setdefault(int(comp_corner[i]),int(faces[i]))
        isolated = np.flatnonzero(np.bincount(endpoints.ravel(),minlength=nv)==0)
        loose = np.flatnonzero(~real)
        self.events = dict(shared_component_vertices=shared, isolated_vertices=isolated,
                           boundary_branch_vertices=branches, loose_edges=loose)
        self.endpoints = endpoints
        vc = np.bincount(vkeys//max(1,len(self.xyz)), minlength=nc)
        ec = np.bincount(edge_owner[real], minlength=nc)
        fc = np.bincount(self.comp, minlength=nc)
        self.euler = vc-ec+fc
        self.boundary = np.bincount(b_parts, minlength=nc)
        self.openings = np.bincount(b_parts[chain_first], minlength=nc)
        self.part_count = nc
        conflicts = left[(vertex[left] == vertex[right]) & (deg[edge[left]] == 2)]
        self.face_count = fc

        tri = _get(mesh.loop_triangles, "vertices", 3)
        owner = _get(mesh.loop_triangles, "polygon_index")
        a,b,c = (self.xyz[tri[:,i]] for i in range(3))
        normal = np.cross(b-a,c-a)
        area = np.linalg.norm(normal,axis=1)*0.5
        valid = area > 1e-15
        self.owner = owner[valid]
        self.tri = tri[valid]
        self.locator = None
        # Arithmetic centers of concave and twisted faces may not lie on the
        # input surface. Project them onto their own tessellation, never a
        # different face of a nearby layer.
        check = np.flatnonzero(valid & (lengths[owner]>3))
        if len(check):
            face_ids = owner[check]
            centers = self.centers[face_ids]
            q = _closest(centers,self.xyz[tri[check]])
            distances = np.linalg.norm(q-centers,axis=1)
            order = np.lexsort((distances,face_ids))
            ids, first_ids = np.unique(face_ids[order],return_index=True)
            self.centers[ids] = q[order[first_ids]]
        area_face = np.bincount(owner,weights=area,minlength=n)
        self.area = area_face
        bad = np.flatnonzero(area_face <= 1e-6)
        self.normal = np.zeros((n,3))
        np.add.at(self.normal, owner, normal)
        self.normal /= np.maximum(np.linalg.norm(self.normal,axis=1)[:,None],1e-30)
        self.tree = (BVHTree.FromPolygons(self.xyz-origin,self.tri,all_triangles=True)
                     if valid.any() else None)
        self.details = dict(vertices=len(mesh.vertices),faces=n,quads=int((lengths==4).sum()),
            components=nc, boundary_edges=len(boundary), openings=len(chain_first),
            nonmanifold_edges=int((deg>2).sum()),
            euler=int(self.euler.sum()), isolated_or_wire_vertices=int((self.first<0).sum()),
            degenerate_faces=len(bad),
            degenerate_examples=_representatives(bad,self.centers),
            winding_conflicts=len(conflicts),
            winding_examples=_representatives(faces[conflicts],self.centers),
            opening_examples=[dict(component=int(b_parts[k]),
                position_mm=self.xyz[endpoints[boundary[k]]].mean(axis=0).tolist())
                for k in chain_first[:_LIMIT]])

        for kind, events in self.events.items():
            self.details[kind] = len(events)
            examples = []
            for event in events:
                examples.append(self.example(kind,event))
                if len(examples) == _LIMIT:
                    break
            self.details[kind+'_examples'] = examples

    def signature(self,kind,event,components):
        # Compare world-space incidence rather than mesh indices or just totals.
        # An unrelated fix must not hide a new weld elsewhere.
        def location(i):
            return tuple(self.xyz[i].round(6))
        if kind == 'loose_edges':
            return tuple(sorted(location(i) for i in self.endpoints[event]))
        if kind == 'boundary_branch_vertices':
            i,component,degree = event
            return (location(i),components.get(component,-1),degree)
        if kind == 'shared_component_vertices':
            owners = self.events[kind][event]
            return (location(event),tuple(sorted(components.get(i,-1) for i in owners)))
        return location(event)

    def example(self,kind,event):
        if kind == 'loose_edges':
            ids = self.endpoints[event]
            return dict(edge=int(event), vertices=ids.tolist(),
                        position_mm=self.xyz[ids].mean(axis=0).tolist())
        if kind == 'boundary_branch_vertices':
            i,component,degree = event
            return dict(vertex=i,component=component,boundary_degree=degree,
                        position_mm=self.xyz[i].tolist())
        info = dict(vertex=int(event),position_mm=self.xyz[event].tolist())
        if kind == 'shared_component_vertices':
            owners = self.events[kind][event]
            comp = sorted(owners)[:_LIMIT]
            info.update(component_count=len(owners), components=comp,
                        faces=[owners[i] for i in comp])
        return info

    def refine(self,points, candidates, hits, near, dist):
        # BVH single-precision triangle tests can miss slivers in a pair of
        # almost coincident layers. Include nearest triangle centroid as a
        # second candidate and compare true point-to-triangle distances.
        if not len(candidates):
            return
        if self.locator is None:
            self.locator = KDTree(len(self.tri))
            for start in range(0,len(self.tri),65536):
                centers = self.xyz[self.tri[start:start+65536]].mean(axis=1)
                for i,p in enumerate(centers-self.origin):
                    self.locator.insert(p,start+i)
            self.locator.balance()
        for begin in range(0,len(candidates),65536):
            ids = candidates[begin:begin+65536]
            idx = np.fromiter((j for _,j,_ in map(self.locator.find,points[ids]-self.origin)),
                              dtype=np.int32,count=len(ids))
            q = _closest(points[ids], self.xyz[self.tri[idx]])
            d = np.linalg.norm(points[ids]-q,axis=1)
            better = d < dist[ids]
            selected = ids[better]
            dist[selected] = d[better]
            near[selected] = q[better]
            hits[selected] = self.owner[idx[better]]


def _direction(a,b,reverse):
    nv = len(a.xyz)
    points = np.concatenate((a.xyz,a.centers))
    count = len(points)
    dist = np.full(count, np.inf)
    hit = np.full(count, -1, np.int32)
    near = np.full((count,3),np.nan)
    if b.tree:
        for begin in range(0,count,65536):
            sample = points[begin:begin+65536]
            ids = np.fromiter((idx if idx is not None else -1 for _,_,idx,_ in
                map(b.tree.find_nearest, sample-a.origin)),dtype=np.int32,count=len(sample))
            chosen = np.flatnonzero(ids>=0)
            triangles = ids[chosen]
            dest = begin+chosen
            q = _closest(points[dest], b.xyz[b.tri[triangles]])
            dist[dest] = np.linalg.norm(points[dest]-q,axis=1)
            near[dest] = q
            hit[dest] = b.owner[triangles]
        b.refine(points,np.flatnonzero(dist>1e-8), hit, near, dist)
    def describe(i):
        f = int(a.first[i]) if i<nv else i-nv
        pair = [f if f>=0 else None, int(hit[i]) if hit[i]>=0 else None]
        if reverse:
            pair.reverse()
        return dict(source_face=pair[0],candidate_face=pair[1],
                    sample_kind='vertex' if i<nv else 'face_center',
                    sample_index=i if i<nv else i-nv,position_mm=points[i].tolist(),
                    nearest_mm=near[i].tolist() if hit[i]>=0 else None,
                    error_mm=float(dist[i]) if hit[i]>=0 else None)
    def stats(start,end):
        data = dist[start:end]
        worst = describe(start+int(data.argmax())) if len(data) else None
        values = data[np.isfinite(data)]
        return dict(count=len(data),unmatched=len(data)-len(values),
            p95_mm=float(np.percentile(values,95)) if len(values) else None,
            max_mm=float(values.max()) if len(values) else None,
            rms_mm=float(np.sqrt(np.mean(values**2))) if len(values) else None,
            worst=worst)
    result = stats(0,count)
    result['vertices'] = stats(0,nv)
    result['face_centers'] = stats(nv,count)
    tf = hit[nv:]
    ids = np.flatnonzero(tf>=0)
    opposed = ids[np.einsum('ij,ij->i',a.normal[ids],b.normal[tf[ids]]) < -0.5]
    result['opposed_faces'] = len(opposed)
    result['opposed_examples'] = [describe(nv+int(i)) for i in opposed[:_LIMIT]]
    vote = defaultdict(Counter)
    for i,j in zip(a.comp[ids], b.comp[tf[ids]]):
        vote[int(i)][int(j)] += 1
    best = {i: max(n, key=n.get) for i,n in vote.items()}
    # Distinguish a split shell from an entirely uncovered one. The modal
    # assignment alone cannot tell if a smaller part survived inside a merge.
    covered = np.bincount(b.comp[tf[ids]],minlength=b.part_count)
    worst_face = np.full(a.part_count,-1,dtype=np.int32)
    maximum = np.zeros(a.part_count,dtype=np.float64)
    np.maximum.at(maximum,a.comp,dist[nv:])
    bad = np.flatnonzero(maximum[a.comp]==dist[nv:])
    worst_face[a.comp[bad]] = bad
    result['component_worst'] = [dict(component=int(i), **describe(nv+int(worst_face[i])))
        for i in np.argsort(-maximum,kind='stable')[:_LIMIT]]
    arrays = dict(position_mm=points,nearest_mm=near,error_mm=dist,other_face=hit,
        first_incident_face=a.first,vertex_count=nv,face_component=a.comp,
        opposed_faces=opposed,worst_face_by_component=worst_face,
        hits_per_opposite_component=covered)
    return result,best,arrays


def _compare(a,b,ab,ba,direct,back):
    # Bidirectional modal voting suppresses isolated nearest matches across a seam.
    into = defaultdict(list)
    out = defaultdict(list)
    for i,j in ab.items():
        into[j].append(i)
    for j,i in ba.items():
        out[i].append(j)
    absent = np.flatnonzero(back['hits_per_opposite_component']==0).tolist()
    extra = np.flatnonzero(direct['hits_per_opposite_component']==0).tolist()
    merged = [j for j in into if len(into[j])>1]
    split = [i for i in out if len(out[i])>1]
    af,bf = direct['worst_face_by_component'],back['worst_face_by_component']
    changes=[]
    pairs=[]
    for i,j in ab.items():
        if ba.get(j)!=i:
            continue
        x = dict(source_component=i,candidate_component=j,
            source_face=int(af[i]),candidate_face=int(bf[j]),
            source_boundary_edges=int(a.boundary[i]),candidate_boundary_edges=int(b.boundary[j]),
            source_openings=int(a.openings[i]),candidate_openings=int(b.openings[j]),
            source_euler=int(a.euler[i]),candidate_euler=int(b.euler[j]))
        pairs.append(x)
        if a.openings[i]!=b.openings[j] or a.euler[i]!=b.euler[j]:
            changes.append(x)
    def location(i,m,ff):
        return dict(component=i,face=int(ff[i]),position_mm=m.centers[ff[i]].tolist())
    t = dict(missing_components=len(absent),extra_components=len(extra),
        missing_examples=[location(i,a,af) for i in absent[:_LIMIT]],
        extra_examples=[location(j,b,bf) for j in extra[:_LIMIT]],
        merged_components=len(merged),split_components=len(split),
        merged_examples=[dict(candidate_component=j,source_components=into[j][:_LIMIT])
                         for j in merged[:_LIMIT]],
        split_examples=[dict(source_component=i,candidate_components=out[i][:_LIMIT])
                        for i in split[:_LIMIT]],
        changed_openings_or_euler=len(changes),changed_examples=changes[:_LIMIT],
        reciprocal_pairs=len(pairs),pair_examples=pairs[:_LIMIT])
    # Component IDs on the two objects may differ. Match each existing defect
    # at most once, requiring a reciprocal vote for component-specific events.
    source_ids = {i:i for i in range(a.part_count)}
    mapping = {j:i for j,i in ba.items() if ab.get(i)==j}
    for kind, events in b.events.items():
        known = Counter(a.signature(kind,e,source_ids) for e in a.events[kind])
        new_count = 0
        examples = []
        for event in events:
            key = b.signature(kind,event,mapping)
            if known[key]:
                known[key] -= 1
            else:
                new_count += 1
                if len(examples)<_LIMIT:
                    examples.append(b.example(kind,event))
        t['new_'+kind] = new_count
        t['new_'+kind+'_examples'] = examples
    return t,pairs

def evaluate_full(source, candidate, *, mm_per_unit=None, tolerance_mm=0.1):
    """Return (compact report, all NumPy hits). See README for array ordering."""
    if mm_per_unit is None:
        import bpy
        mm_per_unit = bpy.context.scene.unit_settings.scale_length*1000
    if not math.isfinite(mm_per_unit) or mm_per_unit<=0:
        raise ValueError("mm_per_unit must be positive and finite")
    if not math.isfinite(tolerance_mm) or tolerance_mm<0:
        raise ValueError("tolerance_mm must be finite and nonnegative")
    a = _Surface(source,mm_per_unit,None)
    b = _Surface(candidate,mm_per_unit,a.origin)
    fwd,ab,direct = _direction(a,b,False)
    rev,ba,back = _direction(b,a,True)
    topology,pairs = _compare(a,b,ab,ba,direct,back)
    alerts = [k for k in ('missing_components','extra_components','merged_components',
        'split_components','changed_openings_or_euler') if topology[k]]
    for k in ('winding_conflicts','degenerate_faces','nonmanifold_edges'):
        if b.details[k]:
            alerts.append(k)
    for kind in b.events:
        if topology['new_'+kind]:
            alerts.append(kind)
    if not a.tree or not b.tree:
        alerts.append('empty_surface')
    if fwd['opposed_faces'] or rev['opposed_faces']:
        alerts.append('opposed_faces')
    for key,item in [('source_to_candidate',fwd),('candidate_to_source',rev)]:
        if item['unmatched'] or (item['max_mm'] or 0)>tolerance_mm:
            alerts.append(key)
    return (dict(source=a.details,candidate=b.details,
            source_to_candidate=fwd,candidate_to_source=rev,topology=topology,
            alerts=alerts,mm_per_unit=float(mm_per_unit),tolerance_mm=float(tolerance_mm)),
            dict(source_to_candidate=direct,candidate_to_source=back,component_pairs=pairs))


def evaluate(source,candidate,*,mm_per_unit=None,tolerance_mm=0.1):
    """JSON-safe diagnostics, with capped examples and no per-point tables."""
    return evaluate_full(source,candidate,mm_per_unit=mm_per_unit,
                         tolerance_mm=tolerance_mm)[0]
