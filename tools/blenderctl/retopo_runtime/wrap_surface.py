"""Ordered, region-constrained surface fit for Blender 5.3. Coordinates are world metres.

Read the base cage, never an evaluated pose. Pass a registered target mesh or
{slot: N x 6 sample XYZ + outward normal}. A material map explicitly allows
projection layers. Excluded layers can follow through edge diffusion. Pin them
with fixed to keep them stationary. Use on a separate single-user working copy.
"""
from operator import index
from time import perf_counter

import numpy as np
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree


def _finite(a, what):
    if not np.isfinite(a).all():
        raise ValueError(f'{what}: non-finite input')
    return a


def _read(obj):
    if obj.type != 'MESH' or obj.mode != 'OBJECT' or not len(obj.data.vertices):
        raise ValueError('Expected a nonempty object-mode base mesh')
    v = np.empty((len(obj.data.vertices),3),np.float32)
    obj.data.vertices.foreach_get('co',v.ravel())
    mat = np.array(obj.matrix_world)
    if abs(np.linalg.det(mat[:3,:3])) < 1e-12:
        raise ValueError('Singular object transform')
    return _finite(v @ mat[:3,:3].T + mat[:3,3],obj.name)


def _faces(obj):
    obj.data.calc_loop_triangles()
    tris = obj.data.loop_triangles
    if not len(tris):
        raise ValueError('No triangles')
    return np.array([p.vertices[:] for p in tris]), np.array([p.material_index for p in tris])


def _mask(obj, selection, what):
    n = len(obj.data.vertices)
    mask = np.zeros(n,bool)
    if isinstance(selection,str):
        group = obj.vertex_groups.get(selection)
        if group is None:
            raise ValueError(f'{what}: missing vertex group {selection}')
        mask[:] = [any(g.group==group.index and g.weight>0 for g in v.groups)
                   for v in obj.data.vertices]
    else:
        for i in selection:
            if isinstance(i,(bool,np.bool_)) or not 0 <= index(i) < n:
                raise ValueError(f'{what}: invalid vertex index')
            mask[i] = True
    if not mask.any():
        raise ValueError(f'{what}: empty selection')
    return mask


def _tree(points):
    tree = KDTree(len(points))
    for i,p in enumerate(points):
        tree.insert(p,i)
    tree.balance()
    return tree


def _norm(v):
    return np.linalg.norm(v,axis=1)


def _normal_vectors(v, faces):
    a,b,c = faces.T
    return np.cross(v[b]-v[a],v[c]-v[a])


def _intersections(pos, faces):
    tree = BVHTree.FromPolygons(pos.tolist(),faces.tolist(),all_triangles=True)
    return {(i,j) for i,j in tree.overlap(tree) if i<j and
            not set(faces[i]).intersection(faces[j])}


def _prepare(obj, delta):
    m = obj.data
    if m.users != 1 or m.library or obj.library or (m.shape_keys and m.shape_keys.users!=1):
        raise ValueError(f'{obj.name}: make a local single-user mesh and keys first')
    inc = delta @ np.linalg.inv(np.array(obj.matrix_world)[:3,:3]).T
    blocks = [m.vertices]
    if m.shape_keys:
        blocks += [k.data for k in m.shape_keys.key_blocks]
    old,new = [],[]
    for data in blocks:
        if len(data)!=len(inc):
            raise ValueError('Shape key size mismatch')
        raw = np.empty(inc.shape,np.float32)
        data.foreach_get('co',raw.ravel())
        old.append(raw)
        out = (raw+inc).astype(np.float32)
        out[~delta.any(axis=1)] = raw[~delta.any(axis=1)]
        new.append(_finite(out,obj.name))
    if len(old)>1 and not np.array_equal(old[0],old[1]):
        raise ValueError('Mesh and basis differ. Synchronize the editable cage before fitting.')
    err = max(float(np.max(abs((a.astype(float)-b)-inc))) for a,b in zip(new,old))
    return obj,blocks,old,new,err


def _write(entries, rollback=False):
    for obj,blocks,old,new,_ in entries:
        for data,arr in zip(blocks,old if rollback else new):
            data.foreach_set('co',arr.ravel())
        obj.data.update()


def wrap(source, target, *, material_map=None, fixed=None, editable=None, follow=(),
         landmarks=None, align_height=False, symmetry=False, max_distance=0.012,
         iterations=8, smooth=4, apply=False, normal_cos=0.48):
    """Solve a normal-gated point-to-plane fit. Return a JSON-compatible summary.

    fixed/editable are source index iterables or positive-weight group names.
    None means no extra lock / full edit scope. Explicitly empty scopes fail.
    landmarks maps source indices to registered world positions (soft pins).
    align_height scales about world origin and matches ground Z, assumes common XY.
    symmetry pairs close reflected source points about world X=0.
    follow lists additional single-user child meshes to offset coherently.
    The method requires nearby, similarly posed shapes. It neither rescales rigs
    nor certifies expression contact, coverage, or collisions with accessories.
    """
    start = perf_counter()
    if type(apply) is not bool or type(symmetry) is not bool or type(align_height) is not bool:
        raise ValueError('Use booleans for apply, symmetry and align_height')
    if not 1<=index(iterations)<=100 or not 0<=index(smooth)<=100:
        raise ValueError('Invalid iteration count')
    if not 0 < max_distance < np.inf or not 0<=normal_cos<1:
        raise ValueError('Invalid search limits')
    xyz = _read(source)
    f,slots = _faces(source)
    n = len(xyz)
    follow = list(follow)
    if target is source or any(o is source or o is target or o in follow[:i] for i,o in enumerate(follow)):
        raise ValueError('Distinct source, target and follow objects required')
    eligible = _mask(source,editable,'editable') if editable is not None else np.ones(n,bool)
    if fixed is not None:
        eligible &= ~_mask(source,fixed,'fixed')
    if not eligible.any():
        raise ValueError('No editable vertices after locks')
    if material_map is None:
        material_map = {int(s):int(s) for s in np.unique(slots)}
    pairs = [(int(i),int(j)) for i,j in material_map.items()]
    if not pairs or len(set(i for i,_ in pairs))!=len(pairs):
        raise ValueError('Expected a nonempty unambiguous material map')
    wanted = {j for _,j in pairs}
    cloud = isinstance(target,dict)
    if cloud:
        samples = {}
        for k in wanted:
            if k not in target:
                raise ValueError(f'Missing target slot {k}')
            a = _finite(np.asarray(target[k],float),k)
            if a.ndim!=2 or a.shape[1]!=6 or not len(a) or (_norm(a[:,3:])<1.e-8).any():
                raise ValueError('Expected N x 6 positions and nonzero outward normals')
            samples[k] = a
        extent = np.concatenate([a[:,2] for a in samples.values()])
    else:
        tpos = _read(target)
        tf,ts = _faces(target)
        if not wanted.issubset(set(ts)):
            raise ValueError('Missing target region')
        extent = tpos[np.unique(tf[np.isin(ts,list(wanted))]),2]
    src_z = xyz[np.unique(f[np.isin(slots,[i for i,_ in pairs])]),2]
    if not len(src_z):
        raise ValueError('No source region')
    scale, offset = 1.,0.
    if align_height:
        if np.ptp(extent)<1.e-6 or np.ptp(src_z)<1.e-6:
            raise ValueError('Height on mapped surface is degenerate')
        scale = float(np.ptp(src_z)/np.ptp(extent))
        offset = float(src_z.min()-scale*extent.min())
    targets = {}
    for k in wanted:
        if cloud:
            p = samples[k][:,:3]*scale+[0,0,offset]
            v = samples[k][:,3:]
            targets[k] = (_tree(p),v/_norm(v)[:,None])
        else:
            targets[k] = (BVHTree.FromPolygons((tpos*scale+[0,0,offset]).tolist(),
                          tf[ts==k].tolist(),all_triangles=True),None)
    orig = _normal_vectors(xyz,f)
    reg = []
    external = np.zeros(n,bool)
    for i,j in pairs:
        sub = slots==i
        if not sub.any():
            raise ValueError(f'Missing source region {i}')
        normal = np.zeros_like(xyz)
        for column in f[sub].T:
            np.add.at(normal,column,orig[sub])
        length = _norm(normal)
        external |= length>1e-13
        ids = np.flatnonzero((length>1e-13)&eligible)
        if len(ids):
            reg.append((i,ids,normal[ids]/length[ids,None],*targets[j]))
    if not reg:
        raise ValueError('No editable projected region')
    # Diffusion must not leak across an omitted material region. Vertices on
    # a shared border still belong to the mapped slot, pin them when required.
    eligible &= external
    pins = {}
    for k,v in (landmarks or {}).items():
        i = int(k)
        a = _finite(np.asarray(v,float),'landmark')
        if not 0<=i<n or not eligible[i] or i in pins or a.shape!=(3,) or np.linalg.norm(a-xyz[i])>max_distance:
            raise ValueError('Invalid, locked, duplicate or out-of-range landmark')
        pins[i] = a-xyz[i]
    edge = np.array([e.vertices[:] for e in source.data.edges])
    r,c = np.concatenate([edge,edge[:,::-1]]).T
    degree = np.maximum(np.bincount(r,minlength=n),1)[:,None]
    def mean(field):
        return np.column_stack([np.bincount(r,weights=x[c],minlength=n)
                                for x in field.T])/degree
    if symmetry:
        kd = _tree(xyz)
        mirror = np.array([-1,1,1])
        matches = [kd.find(p) for p in xyz*mirror]
        mid = np.array([x[1] for x in matches])
        matched = (np.array([x[2] for x in matches]) < .00025)&eligible&eligible[mid]&(mid[mid]==np.arange(n))
    def constrain(field):
        if symmetry:
            field[matched] = (field[matched]+field[mid[matched]]*mirror)*.5
        field[~eligible] = 0.
        return field
    before_hits = _intersections(xyz,f)
    delta = np.zeros_like(xyz)
    coverage = {}
    for step in range(iterations):
        corr = np.zeros_like(xyz)
        count = np.zeros(n)
        pos = xyz+delta
        for i,ids,normal,tree,normals in reg:
            if normals is None:
                hits = [tree.find_nearest(p) for p in pos[ids]]
                if any(h[0] is None for h in hits):
                    raise ValueError('Empty target BVH')
                q = np.array([x[0] for x in hits])
                u = np.array([x[1] for x in hits])
            else:
                hits = [tree.find(p) for p in pos[ids]]
                q = np.array([x[0] for x in hits])
                u = normals[[x[1] for x in hits]]
            dx = q-pos[ids]
            good = (_norm(dx)<=max_distance)&(np.sum(normal*u,axis=1)>=normal_cos)
            valid = ids[good]
            coverage[int(i)] = [int(good.sum()),len(good)]
            if not len(valid):
                raise ValueError(f'No compatible correspondences in source slot {i}')
            corr[valid] += np.sum(dx[good]*u[good],axis=1)[:,None]*u[good]
            count[valid] += 1
        delta += .86*corr/np.maximum(count[:,None],1)
        for k,v in pins.items():
            delta[k] = v
        for _ in range(smooth):
            delta = constrain(.40*delta+.60*mean(delta))
            for k,v in pins.items():
                delta[k] = v
        delta = constrain(delta)
    # Local backoff if a triangle flips, collapses, stretches severely or adds
    # a self-contact. A rejected area never forces a global retopology change.
    orig_len = _norm(orig)
    edge_len = _norm(xyz[edge[:,0]]-xyz[edge[:,1]])
    backoff = set()
    for attempt in range(18):
        pos = xyz+delta
        tri = _normal_vectors(pos,f)
        badface = (np.sum(tri*orig,axis=1)<.22*orig_len**2)&(orig_len>1.e-13)
        lengths = _norm(pos[edge[:,0]]-pos[edge[:,1]])
        badedge = ((lengths<.65*edge_len)|(lengths>1.50*edge_len))&(edge_len>1.e-7)
        added = _intersections(pos,f)-before_hits
        if not badface.any() and not badedge.any() and not added:
            break
        bad = np.zeros(n,bool)
        bad[f[badface]] = True
        bad[edge[badedge]] = True
        if added:
            bad[f[np.array(list(added)).ravel()]] = True
        backoff.update(np.flatnonzero(bad).tolist())
        weight = bad.astype(float)[:,None]
        for _ in range(3):
            weight = np.maximum(weight,.60*mean(weight))
        delta *= 1.-(.55 if attempt<5 else 1.)*weight
        constrain(delta)
    else:
        raise ValueError('Contact or distortion could not be resolved. Lock the affected region.')
    if _norm(delta).max()>max_distance:
        raise ValueError('Displacement exceeds search radius. Register the target first.')
    entries = [_prepare(source,delta)]
    if follow:
        ids = np.flatnonzero(external)
        tree = _tree(xyz[ids])
        for obj in follow:
            shifts = []
            for point in _read(obj):
                hits = tree.find_n(point,min(6,len(ids)))
                if hits[0][2]>max_distance:
                    raise ValueError(f'{obj.name}: follower beyond search radius')
                shifts.append(np.average(delta[ids[[h[1] for h in hits]]],axis=0,
                                       weights=[1/max(h[2],1.e-6)**2 for h in hits]))
            entries.append(_prepare(obj,np.array(shifts)))
    if apply:
        try:
            _write(entries)
        except Exception:
            _write(entries,rollback=True)
            raise
    return dict(applied=apply,vertices=n,eligible=int(eligible.sum()),fixed=int((~eligible).sum()),
                projected_per_slot=coverage,alignment_scale=scale,z_offset=offset,
                max_shift_m=float(_norm(delta).max()),changed_over_0_1mm=int((_norm(delta)>.0001).sum()),
                existing_contact_pairs=len(before_hits),added_contact_pairs=len(added),
                backed_off_vertices=len(backoff),peak_rounding_m=max(t[4] for t in entries),
                followers=[o.name for o in follow],seconds=round(perf_counter()-start,3))
