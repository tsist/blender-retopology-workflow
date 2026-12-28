"""Local, edge-connected quad patch over the unchanged original triangle mesh.
Blender offline worker only. Use numeric buffers for the whole mesh, Python
objects for the local graph only. Each quad's 0--2 diagonal is a source edge.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import heappop, heappush
from math import acos, degrees, isfinite
import bpy
import numpy as np
from mathutils import Vector


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(seq, attr, width=1, dtype=np.int32):
    data = np.empty(len(seq) * width, dtype)
    seq.foreach_get(attr, data)
    return data if width == 1 else data.reshape(-1, width)


def edges(row):
    return tuple(zip(row, row[1:] + row[:1]))


def key(a, b):
    return (a, b) if a < b else (b, a)


def cycle(t):
    i = t.index(min(t))
    return t[i:] + t[:i]


def quality(q, pos):
    a, b, c, d = (pos[i] for i in q)
    n1 = (b-a).cross(c-a).normalized()
    n2 = (c-a).cross(d-a).normalized()
    dot = n1.dot(n2)
    if dot < .97815:  # twelve degrees
        return None
    normal = (n1+n2).normalized()
    sides = [b-a, c-b, d-c, a-d]
    lengths = [v.length for v in sides]
    if min(lengths) <= 1e-12:
        return None
    aspect = max(lengths) / min(lengths)
    u = [v.normalized() for v in sides]
    if aspect > 3.5 or min(u[i-1].cross(u[i]).dot(normal) for i in range(4)) < .55:
        return None
    skew = max(abs(u[i-1].dot(u[i])) for i in range(4))
    return skew + 4*(1-dot) + .08*aspect, normal, degrees(acos(min(1., dot))), aspect


def nearby(obj, xyz, tri, seed, budget):
    # Exact nearest vertices in world units. A vertex halo provides all
    # triangles incident on candidate edges, including non-manifold uses.
    matrix = np.array(obj.matrix_world.to_3x3(), np.float64)
    x = xyz[tri[seed]].mean(axis=0, dtype=np.float64)
    d2 = np.empty(len(xyz), np.float64)
    for start in range(0, len(xyz), 65536):
        block = (xyz[start:start+65536] - x) @ matrix.T
        d2[start:start+len(block)] = np.einsum('ij,ij->i', block, block)
    k = min(len(xyz), max(512, budget*6))
    limit = np.partition(d2, k-1)[k-1]
    local = d2 <= limit
    require(np.count_nonzero(local) <= 2*k, '重合点过多，请选择其他起点')
    del d2
    halo = np.flatnonzero(local[tri[:, 0]] | local[tri[:, 1]] | local[tri[:, 2]])
    require(len(halo) <= 32*k, '异常密集的顶点扇区')
    pos = {int(i):Vector(matrix @ (xyz[i]-x)) for i in np.flatnonzero(local)}
    return halo, pos


def plan(obj, xyz, tri, seed, budget, protected, locks, exact):
    m = obj.data
    halo, pos = nearby(obj, xyz, tri, seed, budget)
    incidence, candidates = defaultdict(list), []
    face_lock = m.attributes.get('rt_protected')
    if face_lock is not None:
        require(face_lock.domain == 'FACE' and face_lock.data_type == 'BOOLEAN', '无效的保护面属性')
    crease = m.attributes.get('crease_edge')
    for idx in halo:
        i = int(idx)
        a,b,c = map(int, tri[i])
        for u,v,w in ((a,b,c),(b,c,a),(c,a,b)):
            incidence[key(u,v)].append((i,u,v,w))
    for rows in incidence.values():
        if len(rows) != 2:
            continue
        (i,a,b,c),(j,u,v,d) = rows
        q = a,d,b,c
        if (u,v) != (b,a) or len(set(q)) != 4 or any(t not in pos for t in q):
            continue
        if i in protected or j in protected or (face_lock is not None and
                (face_lock.data[i].value or face_lock.data[j].value)):
            continue
        eid = m.loops[3*i+tuple(tri[i]).index(a)].edge_index
        e = m.edges[eid]
        if eid in locks or e.use_edge_sharp or e.use_seam or (crease is not None and crease.data[eid].value):
            continue
        if m.polygons[i].use_smooth != m.polygons[j].use_smooth:
            continue
        info = quality(q, pos)
        if info is None:
            continue
        rank, n, bend, aspect = info
        center = sum((pos[x] for x in q), Vector()) * .25
        candidates.append((center.length_squared, rank, i, j, q, n, bend, aspect))
    if not candidates:
        return []
    first = next((k for k, c in enumerate(candidates) if seed in c[2:4]), None)
    if exact and first is None:
        return []
    pool = [k for k,c in enumerate(candidates) if seed in c[2:4]]
    if not pool:
        pool = sorted(range(len(candidates)), key=lambda k:candidates[k][0])[:12]
    first = min(pool, key=lambda k: candidates[k][1])
    base = candidates[first][5]
    rims = [tuple(key(a,b) for a,b in edges(c[4])) for c in candidates]
    neighbor = defaultdict(list)
    for k,rim in enumerate(rims):
        for edge in rim:
            neighbor[edge].append(k)
    reached, used, verts, boundary, frontier, chosen = {first}, set(), set(), set(), [(0, first)], []
    scale = max(max(c[0] for c in candidates), 1e-24)
    while frontier and len(chosen) < budget:
        _, k = heappop(frontier)
        _, _, i,j,q,n,bend,aspect = candidates[k]
        if i in used or j in used or n.dot(base) < .82:
            continue
        rim = rims[k]
        shared = boundary.intersection(rim)
        # Each new four-sided face must attach by one contiguous arc only.
        if chosen and (not 1 <= len(shared) <= 3 or len(verts.intersection(q)) != len(shared)+1
                       or len({v for e in shared for v in e}) != len(shared)+1):
            continue
        used.update((i,j))
        verts.update(q)
        boundary.symmetric_difference_update(rim)
        chosen.append((q,i,j,bend,aspect))
        for edge in rim:
            for t in neighbor[edge]:
                if t not in reached:
                    reached.add(t)
                    distance, rank = candidates[t][:2]
                    heappush(frontier,(distance/scale + rank*.1,t))
    return chosen


def patch_data(m, rows):
    """Trace every new loop to an existing oriented source loop."""
    removed, diagonals, retained, flat = [], [], [], []
    original = Counter()
    for q,i,j,_,_ in rows:
        removed.extend((i,j))
        flat.append(m.polygons[i].use_smooth)
        lookup = {}
        for fid in (i,j):
            t = tuple(m.polygons[fid].vertices)
            for k, link in enumerate(edges(t)):
                lookup[link] = m.loops[3*fid+k].edge_index
                original[link] += 1
        require(lookup[q[0],q[2]] == lookup[q[2],q[0]], '对角线索引不一致')
        diagonals.append(lookup[q[0],q[2]])
        retained.extend(lookup[link] for link in edges(q))
    require(len(set(removed)) == len(removed) and len(set(diagonals)) == len(rows), '重复使用面或边')
    boundary = Counter(link for row in rows for link in edges(row[0]))
    def rim(items):
        require(all(v == 1 for v in items.values()), '面片绕向冲突')
        return {e for e in items if e[::-1] not in items}
    require(rim(original) == rim(boundary), '面片边界不一致')
    border = rim(boundary)
    require(len(border) == len({a for a,b in border}) == len({b for a,b in border}), '面片边界分叉')
    walk = dict(border)
    start = next(iter(walk))
    at = start
    while at in walk:
        at = walk.pop(at)
    require(at == start and not walk, '补片边界未形成单环')
    return dict(removed=np.array(sorted(removed),np.int32),
                diagonals=np.array(sorted(diagonals),np.int32),
                retained=np.array(retained,np.int32),
                smooth=np.array(flat,bool), boundary=len(border),
                quads=np.array([r[0] for r in rows],np.int32))


def compact(a, remove, tail=None):
    """Compact rows in order without allocating an int64 index for every loop."""
    result = np.empty(a.size-remove.size*(a.size//len(a))+(tail.size if tail is not None else 0), a.dtype)
    old, new = 0, 0
    for end in remove:
        block = a[old:end].reshape(-1)
        result[new:new+block.size] = block
        old, new = end+1, new+block.size
    block = a[old:].reshape(-1)
    result[new:new+block.size] = block
    if tail is not None:
        result[new+block.size:] = tail.reshape(-1)
    return result


def buffers(m, patch):
    """Stream linear-size numeric arrays one channel at a time, preserving edge order."""
    ids, diag, q = patch['removed'], patch['diagonals'], patch['quads']
    nt = len(m.polygons)-len(ids)
    starts = np.arange(nt+len(q),dtype=np.int32)*3
    starts[nt:] += np.arange(len(q),dtype=np.int32)
    yield 'polygons','loop_start',starts
    del starts
    yield 'edges','vertices',compact(read(m.edges,'vertices',2),diag)
    yield 'loops','vertex_index',compact(read(m.loops,'vertex_index').reshape(-1,3),ids,q)
    old = compact(read(m.loops,'edge_index').reshape(-1,3), ids, patch['retained'])
    shift = np.ones(len(m.edges),np.int32)
    shift[diag] = 0
    np.cumsum(shift, out=shift)
    shift -= 1
    shift[diag] = -1
    for i in range(0,len(old),262144):
        part = old[i:i+262144]
        part[:] = shift[part]
        require(part.min() >= 0, '删除边仍被外部面引用')
    yield 'loops','edge_index',old
    del old, shift
    yield 'polygons','use_smooth',compact(read(m.polygons,'use_smooth',dtype=bool),ids,patch['smooth'])
    for attr in ('use_edge_sharp','use_seam'):
        yield 'edges',attr,compact(read(m.edges,attr,dtype=bool),diag)


def build(obj, options, progress):
    require(isinstance(options,dict) and not set(options)-{'seed','max_quads','protect','lock_edges'}, '未知局部选项')
    require(obj.type == 'MESH' and obj.mode == 'OBJECT' and not obj.modifiers and not obj.data.shape_keys,
            '局部路径要求静态原始网格')
    require(obj.matrix_world.to_3x3().determinant() > 0, '不支持翻转或奇异变换')
    m = obj.data
    total = len(m.polygons)
    require(total >= 2 and len(m.loops) == total*3, '原密度局部铺面要求三角网格')
    require(not m.uv_layers and not m.materials, '有外观数据的模型需另走外观交接')
    seed = options.get('seed')
    count = options.get('max_quads',128)
    require(type(count) is int and 2 <= count <= 512, '局部四边面上限应在 2 至 512')
    require(seed is None or (type(seed) is int and 0 <= seed < total), '种子面越界')
    keep = options.get('protect',[])
    lock = options.get('lock_edges',[])
    for seq, n in ((keep,total),(lock,len(m.edges))):
        require(type(seq) is list and all(type(i) is int and 0<=i<n for i in seq), '保护编号越界')
    progress('patch_source',6)
    xyz = read(m.vertices,'co',3,np.float32)
    require(np.isfinite(xyz).all(), '存在无效坐标')
    tri = read(m.loops,'vertex_index').reshape(-1,3)
    progress('patch_frontier',15)
    seeds = [seed] if seed is not None else list(dict.fromkeys(total*k//11 for k in (5,2,8,4,9,1)))
    best = []
    for index,s in enumerate(seeds):
        rows = plan(obj,xyz,tri,s,count,set(keep),set(lock),seed is not None)
        if len(rows) > len(best):
            best, chosen = rows, s
        if len(best) == count:
            break
        progress('patch_expand',16+index*4)
    del tri
    require(len(best) >= min(8,count), '没有足够连续、安全的相邻三角面，请调整起点')
    patch = patch_data(m,best)
    progress('patch_boundary',42)
    n = len(best)
    report = dict(scope='geometry only', seed=chosen, first_pair=list(best[0][1:3]), quads=n,
                  source_triangles=total, source_vertices=len(xyz), output_faces=total-n,
                  unchanged_faces=total-2*n, boundary_edges=patch['boundary'],
                  source_face_sha256=sha256(patch['removed']).hexdigest(),
                  max_bend_deg=max(t[3] for t in best), max_aspect=max(t[4] for t in best))
    out = bpy.data.meshes.new('Local patch')
    result = None
    try:
        out.vertices.add(len(xyz))
        out.vertices.foreach_set('co',xyz.reshape(-1))
        del xyz
        out.edges.add(len(m.edges)-n)
        out.loops.add(len(m.loops)-2*n)
        out.polygons.add(total-n)
        for k,(field,attr,a) in enumerate(buffers(m,patch)):
            getattr(out,field).foreach_set(attr,a)
            del a
            progress('patch_'+attr,46+k*5)
        out.update()
        result = bpy.data.objects.new('RT Local patch',out)
        bpy.context.scene.collection.objects.link(result)
        result.matrix_world = obj.matrix_world.copy()
        bpy.context.view_layer.update()
        progress('patch_full_check',81)
        report['checked'] = verify(obj,result,report)
        progress('patch_ready',94)
        return result,report
    except Exception:
        if result is not None:
            bpy.data.objects.remove(result,do_unlink=True)
        if out.users == 0:
            bpy.data.meshes.remove(out)
        raise


def verify(source, output, report):
    """Reconstruct each source triangle from the real output, then compare all channels."""
    m,o = source.data,output.data
    n = report['quads']
    nt = len(m.polygons)-2*n
    require(2<=n<=512 and nt>=0 and len(m.loops)==len(m.polygons)*3 and len(o.polygons)==nt+n
            and len(o.edges)+n==len(m.edges) and len(o.loops)==3*nt+4*n and len(m.vertices)==len(o.vertices),
            '原密度计数不一致')
    require(np.allclose(np.array(source.matrix_world),np.array(output.matrix_world),rtol=1e-6,atol=1e-7), '位置变换不一致')
    require(np.array_equal(read(m.vertices,'co',3,np.float32), read(o.vertices,'co',3,np.float32)), '顶点移动或点序改变')
    quads = [tuple(o.polygons[t].vertices) for t in range(nt,nt+n)]
    require(all(len(set(q))==4 and len(q)==4 for q in quads),'补片含无效四边面')
    # Limit comparisons to source faces whose first vertex belongs to the patch.
    local = np.zeros(len(m.vertices),bool)
    local[np.asarray(quads,dtype=np.int32).reshape(-1)] = True
    tri = read(m.loops,'vertex_index').reshape(-1,3)
    index = {}
    for fid in np.flatnonzero(local[tri[:,0]]):
        t = cycle(tuple(map(int,tri[fid])))
        require(t not in index,'补片区域存在重复面')
        index[t] = int(fid)
    del tri,local
    rows = []
    o.calc_loop_triangles()
    for k,q in enumerate(quads):
        a,b,c,d = q
        t,u = cycle((a,c,d)),cycle((a,b,c))
        require(t in index and u in index, '补片与原始三角不吻合')
        pair = {cycle(tuple(o.loop_triangles[nt+2*k+j].vertices)) for j in (0,1)}
        require(pair == {t,u}, '重铺后实际三角化偏离原始曲面')
        rows.append((q,index[t],index[u],0,0))
    data = patch_data(m,rows)
    require(sha256(data['removed']).hexdigest()==report['source_face_sha256'] and
            report['boundary_edges']==data['boundary'], '重开后的范围与预期不符')
    for field,attr,expected in buffers(m,data):
        arr = np.empty_like(expected)
        getattr(o,field).foreach_get(attr,arr)
        require(np.array_equal(arr,expected),'原密度校验失败 '+attr)
        del arr,expected
    return dict(vertices_checked=len(m.vertices), original_triangles_checked=len(m.polygons),
                unchanged_faces=nt, unchanged_boundary_edges=data['boundary'], merged_pairs=n,
                same_tessellation=True, max_displacement=0.0)
