# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded patch search on disposable BMeshes. The UI and file worker share this path."""
from collections import Counter, defaultdict
from math import cos, radians, dist, isfinite, floor
from statistics import median
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from .contract import check
from .geometry import raw, Request, _merge, clone, dispose, signature, sha
from . import transitions, fidelity

MAX_PATCH = 50000
MAX_NEW = 100000


def sides(q):
    return zip(q, q[1:] + q[:1])


def edge(a, b):
    return (a, b) if a < b else (b, a)


def cycle(q):
    i = q.index(min(q))
    return tuple(q[i:] + q[:i])


def choose_region(m, req, marks, coords, faces, edges, incident, blocked):
    """Grow through the actual world-space surface, stopping at authored barriers."""
    protected = set(marks['protect'])
    if 'seed_face' not in req:
        region = set(req.get('faces', marks['bad']))
        check(region and max(region) < len(faces), '指定 faces、seed_face 或已标记的坏区')
    else:
        seed = req['seed_face']
        check(seed < len(faces), '起始面越界')
        cutoff = cos(radians(req.get('angle_deg', 20)))
        normals = {}
        def normal(i):
            if i not in normals:
                from mathutils.geometry import normal as polygon_normal
                normals[i] = polygon_normal([coords[k] for k in faces[i]])
            return normals[i]
        region, todo = {seed}, [seed]
        while todo:
            a = todo.pop()
            for x, y in sides(faces[a]):
                k = edges[edge(x,y)]
                if len(incident[k]) != 2 or k in blocked:
                    continue
                b = next(i for i in incident[k] if i != a)
                if b in region or b in protected or m.polygons[a].material_index != m.polygons[b].material_index:
                    continue
                if normal(a).dot(normal(b)) >= cutoff:
                    region.add(b)
                    todo.append(b)
                    check(len(region) <= MAX_PATCH, '扩选超过局部预算，请指定 faces 或减小分区角度')
    check(len(region) <= MAX_PATCH and region.isdisjoint(protected), '选区超限或触及保护面')
    return region


def borders(faces, region, edges, incident, allow_odd=False):
    local = defaultdict(list)
    adj = defaultdict(set)
    boundary = {}
    for i in sorted(region):
        for a,b in sides(faces[i]):
            k = edges[edge(a,b)]
            local[k].append((i,a,b))
    for k,owners in local.items():
        check(len(incident[k]) <= 2, '选区含非流形边')
        i,a,b = owners[0]
        if len(owners) == 2:
            j,x,y = owners[1]
            check((x,y) == (b,a), '选区绕向冲突')
            adj[i].add(j)
            adj[j].add(i)
        else:
            check(a not in boundary, '边界有分叉，请拆成独立面片')
            boundary[a] = b
    done = set()
    todo = [min(region)]
    while todo:
        k = todo.pop()
        if k not in done:
            done.add(k)
            todo.extend(adj[k] - done)
    check(done == region, '选区应是单个连通面带或补片')
    check(boundary and set(boundary) == set(boundary.values()), '请选择有完整边界的局部，不能重铺整根封闭壳')
    check(allow_odd or len(boundary)%2 == 0, f'固定边界共 {len(boundary)} 段，为奇数。需另选过渡区或调整允许修改的分段')
    rings = []
    while boundary:
        start = min(boundary)
        ring = [start]
        while (nxt := boundary.pop(ring[-1])) != start:
            ring.append(nxt)
        rings.append(ring)
        check(len(rings) <= 2, '多孔区域请先拆成若干补片')
    return rings, set(local), {k for k,v in local.items() if len(v)==2}


def edge_protection(m, marks):
    keep = set(marks['locked'] + marks['guide'] + marks['dense'])
    for e in m.edges:
        if e.use_seam or e.use_edge_sharp:
            keep.add(e.index)
    for name in ('crease_edge','bevel_weight_edge'):
        attr = m.attributes.get(name)
        if attr and attr.domain == 'EDGE':
            keep.update(i for i,v in enumerate(attr.data) if v.value)
    return keep


def ensure_joinable(mesh, pair):
    a,b = (mesh.polygons[i] for i in pair)
    check(a.use_smooth==b.use_smooth,'合面会跨平滑边界')
    for uv in mesh.uv_layers:
        values = {mesh.loops[i].vertex_index:tuple(uv.uv[i].vector) for i in a.loop_indices}
        for i in b.loop_indices:
            j = mesh.loops[i].vertex_index
            check(j not in values or tuple(uv.uv[i].vector)==values[j], '对角线两侧存在 UV 断点，不能合并')
    check(not mesh.has_custom_normals and not mesh.color_attributes,
          '含定制法线或颜色的三角面请先检查角数据，不能直接合并')


def strip(ctx, obj, marks, coords, faces, region, inner, edges, rings, req):
    """Find a single band of quads, allowing legacy guarded triangle pairing first."""
    m = obj.data
    if any(len(faces[i]) != 4 for i in region):
        check(all(len(faces[i]) in (3,4) for i in region), '多边面请指定两条 sides 走过渡铺面')
        with raw(ctx,obj) as (src,p):
            r = Request(p.version,p.config,'guided',guides=tuple(marks['guide']+marks['dense']),
                        lock_edges=tuple(marks['locked']),preserve=tuple(set(range(len(faces)))-region))
            cells,_,_ = _merge(src.data,p,r,coords,lambda:None)
        cells = [(q,ids) for q,ids in cells if ids[0] in region]
    else:
        cells = [(faces[i],(i,)) for i in sorted(region)]
    diagonals = set()
    rails = set()
    across = set()
    rims = {edge(a,b) for ring in rings for a,b in sides(ring)}
    axis = Vector(req['axis']).normalized() if 'axis' in req else None
    for q, ids in cells:
        check(len(q) == 4, '无法安全配成单排四边面，检查锐边、对角和主线，或指定平面补片 sides')
        if len(ids) == 2:
            ensure_joinable(m,ids)
            a,b = sorted(set(faces[ids[0]]) & set(faces[ids[1]]))
            diagonals.add(edges[a,b])
            # Dissolving a diagonal on a bent surface can change the shaded shape.
            x,y,z,t = [coords[v] for v in q]
            n = (y-x).cross(z-x).normalized()
            check(abs((t-x).dot(n)) <= max(dist(x,z),dist(y,t))*2e-4, '待合并三角不共面，保留折线')
        border = [edge(a,b) for a,b in sides(q)]
        cross = [i for i,k in enumerate(border) if k not in rims]
        check(len(cross)==2 and cross[1]-cross[0]==2, '只支持一排环带，不能切开固定端点，请缩小选区或指定 sides')
        for i,(a,b) in enumerate(border):
            if i in cross:
                across.add(edges[a,b])
                if axis:
                    check(abs((coords[b]-coords[a]).normalized().dot(axis)) > 0.5, '轴向与面带横边不符')
            else:
                rails.add(edges[a,b])
    check(len(rings)==2 and len(rings[0])==len(rings[1])==len(cells) and
          across | diagonals == inner and len(across)==len(cells), '面带两端须等段，无内部支路')
    return sorted(diagonals), sorted(across), sorted(rails)


def align_loops(rings, coords):
    a,b = rings
    b = b[::-1]
    j = min(range(len(b)),key=lambda i:dist(coords[a[0]],coords[b[i]]))
    return [a+[a[0]], b[j:]+b[:j]+[b[j]]]


def open_chains(ring,coords):
    """Infer a rectangular patch only when there are four unambiguous straight sides."""
    corners = []
    n = len(ring)
    for i,v in enumerate(ring):
        a = (coords[v]-coords[ring[i-1]]).normalized()
        b = (coords[ring[(i+1)%n]]-coords[v]).normalized()
        if a.dot(b)<0.99995:
            corners.append(i)
    check(len(corners)==4, '不能唯一识别四条直边，请在 sides 指出两条同向点链')
    corners.append(corners[0]+n)
    lines = [(ring+ring)[i:j+1] for i,j in zip(corners,corners[1:])]
    choices = [i for i in (0,1) if len(lines[(i+1)%4])==len(lines[(i+3)%4])]
    check(choices,'两侧段数不相等，需重选边界')
    i = max(choices,key=lambda i:len(lines[i])+len(lines[i+2]))
    return [lines[i],lines[i+2][::-1]]


def region_recipe(ctx, obj, marks, req):
    mesh = obj.data
    check(len(mesh.polygons)<=250000 and len(mesh.vertices)<=500000, '请先截取工作件或使用高密度队列')
    check(not obj.modifiers, '请在无修改器静态控制笼副本预览，重新接回细分后验收')
    unit = ctx.scene.unit_settings.scale_length
    mat = obj.matrix_world.copy()
    coords = [(mat @ v.co) * unit for v in mesh.vertices]
    faces = [tuple(f.vertices) for f in mesh.polygons]
    edges = {edge(*e.vertices):e.index for e in mesh.edges}
    incident = defaultdict(list)
    for i,q in enumerate(faces):
        for a,b in sides(q):
            incident[edges[edge(a,b)]].append(i)
    blocked = edge_protection(mesh,marks)
    region = choose_region(mesh,req,marks,coords,faces,edges,incident,blocked)
    if req.get('mode')=='rim' and 'seed_face' in req:
        flat=borders(faces,region,edges,incident,allow_odd=True)[0]
        region=fidelity.grow_rim(region,flat,coords,faces,marks)
        check(len(region)<=MAX_PATCH,'扩选超过局部预算')
    rings,local,inner = borders(faces,region,edges,incident)
    authored = set(marks['locked']+marks['guide']+marks['dense'])
    check(not inner & authored, '区内有锁边、主线或加密标记，请沿其拆分选区')
    for k in inner:
        a,b = incident[k]
        check(mesh.polygons[a].material_index == mesh.polygons[b].material_index, '请沿材质边界拆分选区')
    for name,limit in [('avoid_edges',len(mesh.edges)),('avoid_faces',len(faces))]:
        check(all(i<limit for i in req.get(name,())), f'{name} 编号越界')
    mode = req.get('mode','auto')
    chains = req.get('sides')
    if mode in ('faceted','rim'):
        check(len(rings)==2,'轮廓重铺需要两个闭合端口')
        check(not mesh.color_attributes,'请保留色彩属性，改用普通面带或单独烘焙')
    if chains is None and mode!='strip' and len(rings)==1:
        chains = open_chains(rings[0],coords)
    if chains is None and (mode=='transition' or
            (mode=='auto' and len(rings)==2 and len(rings[0])!=len(rings[1]))):
        check(len(rings)==2, '开边过渡请在 sides 给出两条同向的点号链')
        chains = align_loops(rings,coords)
    if mode=='rim':
        check(not inner & blocked and len({mesh.polygons[i].use_smooth for i in region})==1,
              '请保留原有锐边、折痕、接缝或平滑分界')
        check(not mesh.uv_layers and not mesh.has_custom_normals and
              not any(mesh.vertices[v].groups for i in region for v in faces[i]),
              '倒角与顶环需要无 UV、无定制法线且区内无点组的静态控制笼')
        rim=fidelity.rim_geometry(coords,faces,region,rings,req.get('max_error_mm',.01))
        data=dict(rim=rim,crease=None)
        widths=[dist(coords[i],coords[j]) for i,j in sides(rim['base'])]
        depth=rim['rt']-rim['ri']
        count,fixed=max(map(len,rings)),None
    elif chains:
        check('axis' not in req,'过渡方向由 sides 或孔圈确定，请省略 axis')
        check(all(i<len(coords) for seq in chains for i in seq),'sides 点号越界')
        transfer_crease = None
        if req.get('carry_crease'):
            crease = mesh.attributes.get('crease_edge')
            weights = {crease.data[i].value for i in inner} if crease else set()
            check(len(weights)==1 and next(iter(weights))>0,'只能延续内部折痕完全一致的平面')
            bevel = mesh.attributes.get('bevel_weight_edge')
            check(not any(mesh.edges[i].use_seam or mesh.edges[i].use_edge_sharp or
                          (bevel and bevel.data[i].value) for i in inner),'不能移除锐边、接缝或倒角权重')
            transfer_crease = weights.pop()
        else:
            check(not inner & blocked,'请沿锐边、折痕或接缝拆分过渡区')
        check(len({mesh.polygons[i].use_smooth for i in region})==1,'选区含混合平滑设置，请拆区')
        check(not mesh.uv_layers and not mesh.has_custom_normals and not mesh.color_attributes and
              not any(mesh.vertices[v].groups for i in region for v in faces[i]),
              '过渡区须无 UV、定制法线、颜色或受影响的点组，外观另行投射')
        info = transitions.inspect_region(coords,faces,sorted(region),chains)
        count = max(info['counts'])
        fixed = info['rows']
        widths = [dist(coords[i],coords[j]) for ch in chains for i,j in zip(ch,ch[1:])]
        if fixed:
            depth = median(dist(coords[chains[0][i]],coords[chains[1][i]]) for i in (0,-1))
        else:
            tree = KDTree(len(chains[1]))
            for k,v in enumerate(chains[1]):tree.insert(coords[v],k)
            tree.balance()
            depth = median(tree.find(coords[i])[2] for i in chains[0])
        data = dict(chains=chains,crease=transfer_crease)
    else:
        check(not req.get('carry_crease'),'carry_crease 仅用于平面过渡区')
        diagonals,across,rails = strip(ctx,obj,marks,coords,faces,region,inner,edges,rings,req)
        check(not set(diagonals) & blocked,'不能移除锐边、折痕或接缝')
        lens = lambda ids: [dist(*(coords[i] for i in mesh.edges[k].vertices)) for k in ids]
        widths,depth = lens(rails),median(lens(across))
        count,fixed = len(across),None
        data = dict(cuts=across,diagonals=diagonals)
    reference = median(widths)
    size = req.get('size_mm', reference*1000)/1000
    check(reference>0 and size>0 and depth>0 and isfinite(depth/size), '目标尺寸或实际宽度无效')
    target = req.get('rows', fixed or max(1,floor(depth/size+0.5)))
    if mode=='faceted':
        target=3
        if 'rows' not in req:size=depth/3
    if mode=='rim' and 'rows' not in req:
        target=max(5,target)
    if fixed:
        check(target==fixed,f'固定侧边已有 {fixed} 段，请使用相同排数')
    check(target<=512 and count*target<=MAX_NEW, '预计排数或面数过大，请增大目标边长')
    if chains and info['counts'][0]!=info['counts'][1] and 'rows' not in req and not fixed:
        target = max(target,3)
    data.update(region=region,inside=inner,coords=coords,faces=faces,unit=unit,rings=rings,
                count=count,fixed=fixed,reference=reference,depth=depth,target=target,size=size,
                tolerance=req.get('max_error_mm',.01))
    data['triangles']=fidelity.true_triangles(mesh,region)
    if mode=='faceted':
        data['facets']=fidelity.faceted_plan(mesh,data)
    return data

def variants(obj, req, plan):
    target = plan['target']
    if 'rim' in plan:
        yield from fidelity.rim_variants(plan)
        return
    if 'facets' in plan:
        yield dict(rows=3,profile='faceted')
        return
    if 'chains' in plan:
        coords = [tuple(p) for p in plan['coords']]
        options = transitions.generate(coords,plan['faces'],sorted(plan['region']),
                                       plan['chains'],target,max_options=12)
        for option in options:
            yield dict(rows=target, profile='transition', **option)
        return
    candidates = [target]
    if 'rows' not in req:
        candidates.extend([target-1,target+1])
    for n in candidates:
        if 1 <= n <= 512 and n*plan['count'] <= MAX_NEW and (n>1 or plan['diagonals']):
            yield dict(rows=n,profile='uniform')
    # A support-loop alternative has a deliberately different spacing law.
    # Do not slide vertices away from UV coordinates/paint/weights on attributed meshes.
    if target>=3 and not (obj.data.uv_layers or obj.data.color_attributes or obj.vertex_groups or obj.data.has_custom_normals):
        yield dict(rows=target,profile='support')


def build_bmesh(bm, obj, plan, variant):
    bm.from_mesh(obj.data)
    original = list(bm.verts)
    ed = list(bm.edges)
    fs = list(bm.faces)
    outside = {f:i for i,f in enumerate(fs) if i not in plan['region']}
    old_incidence = {i:len(original[i].link_edges) for ring in plan['rings'] for i in ring}
    if 'facets' in plan:
        fidelity.build_facets(bm,obj.data,plan,variant,original,ed,fs)
    elif 'chains' in plan or 'rim' in plan:
        ref = fs[min(plan['region'])]
        props = ref.material_index,ref.smooth
        inner = {i for j in plan['region'] for i in plan['faces'][j]} - set(old_incidence)
        for i in sorted(plan['region']):
            bm.faces.remove(fs[i])
        for i in sorted(plan['inside']):
            check(not ed[i].link_faces,'局部边仍被外侧引用')
            bm.edges.remove(ed[i])
        for i in sorted(inner):
            check(not original[i].link_edges,'局部点与区外相连')
            bm.verts.remove(original[i])
        inv = obj.matrix_world.inverted()
        verts = original + [bm.verts.new(inv @ (Vector(p)/plan['unit'])) for p in variant['new_points']]
        new_faces = set()
        for q in variant['quads']:
            f = bm.faces.new([verts[i] for i in q])
            f.material_index,f.smooth = props
            new_faces.add(f)
        if plan['crease'] is not None:
            layer = bm.edges.layers.float['crease_edge']
            for e in {e for f in new_faces for e in f.edges}:
                if len(e.link_faces)==2 and all(f in new_faces for f in e.link_faces):
                    e[layer] = plan['crease']
    else:
        if plan['diagonals']:
            bmesh.ops.dissolve_edges(bm,edges=[ed[i] for i in plan['diagonals']],use_verts=False,use_face_split=False)
        cuts = [ed[i] for i in plan['cuts']]
        check(all(e.is_valid and len(e.link_faces)==2 and all(len(f.verts)==4 and f not in outside
              for f in e.link_faces) for e in cuts),'面带不完整或切分越界')
        rows = variant['rows']
        if rows>1:
            if variant['profile']=='support':
                pairs = [(e.verts[0].co.copy(),e.verts[1].co.copy()) for e in cuts]
            bmesh.ops.subdivide_edges(bm,edges=cuts,cuts=rows-1,smooth=0.0,use_grid_fill=True)
            if variant['profile']=='support':
                new = list(bm.verts)[len(original):]
                check(len(new)==len(pairs)*(rows-1),'新生成支撑点数量有误')
                kd = KDTree(len(new))
                for i,v in enumerate(new):kd.insert(v.co,i)
                kd.balance()
                used = set()
                for a,b in pairs:
                    for k in range(1,rows):
                        _,i,d = kd.find(a.lerp(b,k/rows))
                        check(i not in used and d < (a-b).length/(rows*4),'支撑线对应不明确')
                        used.add(i)
                        new[i].co = a.lerp(b,(k-.5)/(rows-1))
    bm.normal_update()
    bm.verts.index_update()
    bm.faces.index_update()
    if 'rim' in plan:
        n=len(plan['rim']['base'])
        variant['loops']=[]
        for j in range(variant['bevel_rows']):
            start=len(original)+j*n
            row=verts[start:start+n]
            check(len(row)==n and all(len(v.link_edges)==4 for v in row)
                  and all(bm.edges.get((a,b)) is not None for a,b in sides(row)),
                  '倒角环不完整或含极点')
            variant['loops'].append([v.index for v in row])
    if 'cuts' in plan:
        # Subdivision may rebuild Blender's element pools. Rebind by point
        # order and oriented face loops, then verify every retained element.
        original = list(bm.verts)[:len(original)]
        old_faces = {cycle(q):i for i,q in enumerate(plan['faces']) if i not in plan['region']}
        outside = {}
        for f in bm.faces:
            key = cycle(tuple(v.index for v in f.verts))
            if key in old_faces:
                outside[f] = old_faces[key]
        check(len(outside)==len(plan['faces'])-len(plan['region']),'无法重定位区外面')
    f_map = {i:f.index for f,i in outside.items() if f.is_valid}
    v_map = {i:v.index for i,v in enumerate(original) if v.is_valid}
    patch = [f for f in bm.faces if f not in outside]
    check(len(f_map)==len(outside) and patch and all(len(f.verts)==4 for f in patch),'区外面丢失或新片存在非四边面')
    check(len(v_map)==len(original) or 'chains' in plan or 'rim' in plan,'原有环线上有点丢失')
    check(all(v_map.get(i) is not None and original[i].co==obj.data.vertices[i].co for i in v_map),'原有顶点已移动')
    check(all(tuple(v_map[i] for i in plan['faces'][j])==tuple(v.index for v in f.verts)
              for f,j in outside.items()),'区外面连接或顺序变化')
    rim = set()
    for r in plan['rings']:
        for a,b in sides(r):
            e = bm.edges.get((original[a],original[b]))
            check(e is not None and sum(f not in outside for f in e.link_faces)==1,'共边缺失或接缝错位')
            rim.add(e)
    vertices = {v for f in patch for v in f.verts}
    check(all(e.is_contiguous or (e in rim and e.is_boundary) for f in patch for e in f.edges),'出现翻面或局部裂口')
    check(all(v.is_manifold for v in vertices),'局部出现非流形点')
    previous = {v_map[i]:v for i,v in old_incidence.items()}
    poles = sorted(v.index for v in vertices if not v.is_boundary and len(v.link_edges)!=4
                   and len(v.link_edges)!=previous.get(v.index))
    return [f.index for f in patch],v_map,f_map,poles


def avoid_targets(obj, marks, plan, req):
    edges = sorted(set(req.get('avoid_edges',[])+marks['guide']+marks['locked']))
    coords = plan['coords']
    lines = [tuple(coords[i] for i in obj.data.edges[k].vertices) for k in edges]
    points = [Vector(p) for p in req.get('avoid_points',[])]
    ids = req.get('avoid_faces',[])
    tree = BVHTree.FromPolygons(coords,[plan['faces'][i] for i in ids]) if ids else None
    remaining = 2000000
    def distance(p):
        nonlocal remaining
        remaining -= len(lines)+len(points)
        check(remaining>=0,'避让计算超出局部预算，请缩小选区或改用 avoid_faces')
        d = min(((p-q).length for q in points),default=float('inf'))
        if tree:
            hit = tree.find_nearest(p)[3]
            if hit is not None:d = min(d,hit)
        for a,b in lines:
            t = b-a
            d = min(d,(p-(a+t*min(1,max(0,(p-a).dot(t)/max(1.e-30,t.length_squared))))).length)
        return d*1000
    return distance if lines or points or tree else None


def surface_error(coords, faces, samples, source, dest):
    worst = 0.
    for i in samples:
        q = faces[i]
        p = [coords[k] for k in q]
        for point in p + [(a+b)*.5 for a,b in sides(p)] + [sum(p,Vector((0.,0.,0.)))/len(p)]:
            # Evaluate points on the source triangulation rather than on
            # bilinear face centres for non-planar quads.
            projected = source.find_nearest(point)[0]
            worst = max(worst,dest.find_nearest(projected)[3])
    return worst*1000


def measure(bm, obj, plan, variant, result, distance, clearance):
    selected,_,_,poles = result
    mat = obj.matrix_world
    V = [(mat @ v.co)*plan['unit'] for v in bm.verts]
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    region = set(selected)
    # FromPolygons on a non-planar quad may choose a different diagonal from
    # the Mesh tessellator. Use the Blender triangles for both directions.
    import bpy
    probe=bpy.data.meshes.new('RT surface check')
    try:
        bm.to_mesh(probe)
        probe.calc_loop_triangles()
        ids=[t.polygon_index for t in probe.loop_triangles]
        full=[tuple(t.vertices) for t in probe.loop_triangles]
    finally:
        bpy.data.meshes.remove(probe)
    new_ids=[i for i,j in enumerate(ids) if j in region]
    tri=[full[i] for i in new_ids]
    if 'facets' in plan:
        fidelity.verify_facets(variant,plan,ids,full,new_ids)
    base=[t for j in sorted(plan['region']) for t in plan['triangles'][j]]
    variant['tessellation']=sha(tri)
    a=BVHTree.FromPolygons(V,tri,all_triangles=True)
    b=BVHTree.FromPolygons(V,full,all_triangles=True)
    old=BVHTree.FromPolygons(plan['coords'],base,all_triangles=True)
    drift=max(surface_error(V,F,selected,a,old),
              surface_error(plan['coords'],plan['faces'],sorted(plan['region']),old,a),
              surface_error(V,tri,range(len(tri)),a,old),
              surface_error(plan['coords'],base,range(len(base)),old,a))
    check(drift<=plan['tolerance'], f"双向采样偏差 {drift:.6g} mm 超过 {plan['tolerance']:.6g} mm，请检查扭曲或改选局部")
    for i,j in a.overlap(b):
        if ids[new_ids[i]]!=ids[j] and not set(tri[i]).intersection(full[j]):
            raise ValueError('补片与其他面相交，禁止提交')
    ratios = []
    for i in selected:
        points = [V[j] for j in F[i]]
        d = [b-a for a,b in sides(points)]
        normals = [u.cross(v) for u,v in sides(d)]
        n = sum(normals,Vector((0.,0.,0.)))
        check(n.length_squared>0 and all(x.dot(n)>0 for x in normals),'出现反折或退化四边面')
        lens = [x.length for x in d]
        ratios.append(max(lens)/min(lens))
    samples = [distance(V[i]) for i in poles] if distance else []
    near = sum(x<clearance for x in samples)
    n = variant['rows']
    step = plan['depth']*1000/n
    closest = min(samples,default=None)
    # Once the requested setback is met, prefer low distortion and a centred transition.
    risk = sum(max(0,1-x/clearance) for x in samples)
    shape = median(ratios)
    deviation = abs(step-plan['size']*1000)/(plan['size']*1000)
    score = (near,round(risk,5),round(deviation,6),round(max(ratios),4),round(shape,4))
    if 'rim' in plan:
        score=(near,round(risk,5),round(deviation,6),abs(variant['bevel_rows']-2),*score[3:])
    method=variant['profile'] if 'rim' in plan or 'facets' in plan else ('transition' if 'chains' in plan else 'strip')
    return dict(method=method,profile=variant['profile'],bevel_rows=variant.get('bevel_rows'),
                rows=n,quads=len(region),poles=len(poles),offset=variant.get('offset'),
                pole_points_m=[list(V[k]) for k in poles[:24]],near_poles=near,
                min_clearance_mm=closest,step_mm=step,median_aspect=shape,max_aspect=max(ratios),
                max_sample_mm=drift,size_delta_mm=step-plan['size']*1000),score

def search(ctx, obj, marks, req):
    recipe = dict(req,mode='rim') if req.get('mode')=='rim_fit' else req
    plan = region_recipe(ctx,obj,marks,recipe)
    if req.get('mode')=='rim_fit':
        from .surface_fit import preflight
        preflight(ctx,obj,plan['tolerance'])
    distance = avoid_targets(obj,marks,plan,req)
    clearance = req.get('clearance_mm',plan['reference']*1000)
    ranked, errors = [], []
    for variant in variants(obj,req,plan):
        bm = bmesh.new()
        try:
            result = build_bmesh(bm,obj,plan,variant)
            stats,score = measure(bm,obj,plan,variant,result,distance,clearance)
            if 'offset' in variant:
                half = (min(len(x) for x in plan['chains'])-3)/2
                score += (abs(half-variant['offset']),)
            ranked.append((score,stats,variant))
        except ValueError as exc:
            if str(exc) not in errors:errors.append(str(exc))
        finally:
            bm.free()
    hint='。扭曲的单排四边面可显式试 mode=faceted，保留端口并增加面数' if (
        not ranked and 'cuts' in plan and 'facets' not in plan and not plan['diagonals']
        and any('双向采样偏差' in msg for msg in errors)) else ''
    check(ranked,'没有可接受的方案。'+(' / '.join(errors[:3]) or '已有一排，请指定 rows 大于 1')+hint)
    ranked.sort(key=lambda t:t[0])
    chosen = ranked[:req.get('limit',3)]
    options = [dict(id=i,**stats) for i,(_,stats,_) in enumerate(chosen)]
    params = {k:v for k,v in req.items() if k not in ('choice','action','token','expected')}
    # start creates a fresh uuid on each isolated run. Bind the actual input,
    # constraints and offers instead of the transient history and object ID.
    from .core import read
    s = read(ctx)
    bound = [s[k] for k in ('source','original','scene','layer','revision')]
    token = sha(['patch-v2',bound,signature(obj),plan['unit'],marks,params,options])
    best = options[0]
    report = dict(token=token,options=options,evaluated=len(ranked),rejected=errors[:3],
                  boundary_segments=[len(r) for r in plan['rings']],selected=len(plan['region']),
                  outside=len(plan['faces'])-len(plan['region']),target_mm=plan['size']*1000,
                  clearance_mm=clearance,selected_faces=sorted(plan['region']),
                  max_error_mm=plan['tolerance'],carried_crease=plan.get('crease'),
                  summary=f"{len(options)} 稿，首选 {best['rows']} 排 / {best['quads']} 四边面，{best['near_poles']} 个极点在避让范围内")
    if 'rim' in plan or 'facets' in plan:
        report['error_scope']='未细分控制网格，不能据此认定细分后保形'
        if 'rim' in plan:
            rim=plan['rim']
            report['rim_segments']=[len(rim['base']),rim['old_segments'],len(rim['bore'])]
            report['editable_loop_sizes']=[len(loop) for loop in chosen[0][2]['loops']]
            report['rim_reference']='可编辑二级保形请预览 mode=rim_fit'
            if req.get('mode')=='rim_fit':
                report['error_scope']='预览只测控制笼，接收时另验真实二级细分双向几何上界'
                report['rim_reference']='新四边笼二级细分驱动重铺前的细节采样网。可移环，改连接须回退重做'
                report['fit_limit_mm']=plan['tolerance']
        else:
            report['editable_loop_sizes']=[len(loop) for loop in chosen[0][2]['loops']]
    if 'chains' in plan:
        report['resolved_sides'] = plan['chains']
        if plan['fixed']:
            report['fixed_rows'] = plan['fixed']
    return report,plan,[v for _,_,v in chosen]


def preview(ctx,obj,marks,req):
    return search(ctx,obj,marks,req)[0]


def transfer(before, mesh, marks, plan, mapping, variant):
    selected,v_map,f_map,poles = mapping
    check(len(mesh.polygons)==len(f_map)+len(selected) and not mesh.validate(clean_customdata=False),
          '写回网格后面数或连接发生变化')
    check(len(mesh.uv_layers)==len(before.uv_layers),'UV 层丢失')
    check(all(mesh.vertices[j].co==before.vertices[i].co for i,j in v_map.items()),'写回后原点坐标变化')
    for i,j in f_map.items():
        a,b = before.polygons[i],mesh.polygons[j]
        check(tuple(v_map[x] for x in a.vertices)==tuple(b.vertices) and a.use_smooth==b.use_smooth and
              a.material_index==b.material_index,'区外网格、材质或平滑标志改变')
        for uv in before.uv_layers:
            old,new = uv.uv,mesh.uv_layers[uv.name].uv
            check(all(old[x].vector==new[y].vector for x,y in zip(a.loop_indices,b.loop_indices)),'区外 UV 改变')
    index = {edge(*e.vertices):e.index for e in mesh.edges}
    def remap(i):
        a,b = before.edges[i].vertices
        check(a in v_map and b in v_map and edge(v_map[a],v_map[b]) in index,'标记边无法映射')
        return index[edge(v_map[a],v_map[b])]
    for e in before.edges:
        if e.index in plan['inside']:continue
        j = remap(e.index)
        other = mesh.edges[j]
        check((other.use_edge_sharp,other.use_seam)==(e.use_edge_sharp,e.use_seam),'区外锐边或接缝变化')
        for key in ('crease_edge','bevel_weight_edge'):
            if before.attributes.get(key):
                check(mesh.attributes.get(key) and mesh.attributes[key].data[j].value==before.attributes[key].data[e.index].value,
                      '区外边属性变化')
    overrides=fidelity.interpolate(before,mesh,variant) if 'facets' in plan else {}
    if before.has_custom_normals:
        # Blender stores split normals in a local fan basis. Re-encode original
        # exterior corner directions after inserting splits into adjacent faces.
        normals = [n.vector.copy() for n in mesh.corner_normals]
        for i,j in f_map.items():
            for x,y in zip(before.polygons[i].loop_indices,mesh.polygons[j].loop_indices):
                normals[y] = before.corner_normals[x].vector.copy()
        for k,n in overrides.items(): normals[k]=n
        mesh.normals_split_custom_set(normals)
        # Encoding every loop again quantises even distant, untouched normals.
        # Restore the exact corner codes, then verify the evaluated directions.
        raw0,raw1=before.attributes.get('custom_normal'),mesh.attributes.get('custom_normal')
        check(raw0 and raw1 and raw0.data_type==raw1.data_type=='INT16_2D','定制法线存储格式变化')
        for i,j in f_map.items():
            for x,y in zip(before.polygons[i].loop_indices,mesh.polygons[j].loop_indices):
                raw1.data[y].value=raw0.data[x].value
        mesh.update()
        check(mesh.has_custom_normals and all((mesh.corner_normals[k].vector-normals[k]).length<1e-5
              for j in f_map.values() for k in mesh.polygons[j].loop_indices),'区外定制法线变化')
    result = {k:sorted(remap(i) for i in marks[k]) for k in ('locked','guide','dense')}
    for k in ('bad','protect'):
        result[k] = sorted(f_map[i] for i in marks[k] if i in f_map)
    check(len(result['protect'])==len(marks['protect']),'保护面映射不完整')
    return result


def apply(ctx,obj,marks,req):
    report,plan,variants_found = search(ctx,obj,marks,req)
    check(req['token']==report['token'],'重铺预览已过期，原件、约束、参数或结果已变化')
    choice = req['choice']
    check(choice<len(variants_found),'预览中没有这个方案')
    variant = variants_found[choice]
    output = clone(ctx,obj,'RT Patch')
    bm = bmesh.new()
    try:
        mapping = build_bmesh(bm,obj,plan,variant)
        bm.to_mesh(output.data)
        output.data.update()
        new_marks = transfer(obj.data,output.data,marks,plan,mapping,variant)
        selected,_,outside,poles = mapping
        triangles=fidelity.true_triangles(output.data,set(selected))
        check(sha([t for i in sorted(selected) for t in triangles[i]])==variant['tessellation'],
              '写回后实际三角划分改变，请重新预览')
        option = report['options'][choice]
        check(len(selected)==option['quads'],'候选与预览不一致')
        output['rt04_review']='局部重铺后请按新面号检查细分和外观'
        extra={}
        if req.get('mode')=='rim_fit':
            from .surface_fit import fit
            extra['fit']=fit(ctx,obj,output,plan,marks)
            output['rt04_review']='移环可编辑，增删点或改变连接前请退回重铺。手改后重新验收'
        return output,new_marks,dict(option=option,faces=len(output.data.polygons),patch_faces=selected,
            pole_vertices=poles,unchanged=len(outside),boundary_segments=report['boundary_segments'],
            editable_loops=variant.get('loops',[]),**extra,
            summary=f"已接收第 {choice+1} 稿，选区 {len(selected)} 张四边面，区外 {len(outside)} 面保持")
    except Exception:
        dispose(output)
        raise
    finally:
        bm.free()
