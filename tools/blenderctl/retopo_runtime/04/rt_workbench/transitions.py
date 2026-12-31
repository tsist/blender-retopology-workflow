# SPDX-License-Identifier: GPL-3.0-or-later
"""Replace a planar disk or single-hole face selection with a fixed-rim quad chart.

The two chains run in the same direction. The ends of open chains are joined by
existing side chains. Both of those must already have the requested row count.
Closed chains can repeat their first point. Their first points set the phase.
Indices in returned faces refer to the old array followed by new_points.
"""
from collections import defaultdict
from math import dist, fsum, gcd, isfinite, sqrt

from .charts import (Patch, Rejected, bridge, check_edges, cross, dot, edge,
                     mix, pairs, perforated, require, sub)


def _boundary(coords, faces, region):
    ids = tuple(region)
    require(0 < len(ids) <= 32768 and all(type(i) is int and 0 <= i < len(faces)
            for i in ids) and len(ids) == len(set(ids)), '待重铺面号为空、重复、越界或超过 32768 面')
    selected = set(ids)
    users, adj = {}, defaultdict(set)
    vertices = set()
    corners = 0
    for i in sorted(selected):
        f = tuple(faces[i])
        corners += len(f)
        require(corners <= 131072 and len(f) >= 3 and len(f) == len(set(f))
                and all(type(k) is int and 0 <= k < len(coords) for k in f), '选区含无效面或过多面角')
        vertices.update(f)
        for a, b in pairs(f):
            e = edge(a, b)
            if e in users:
                prev = users[e]
                require(prev and prev[1:] == (b, a), '选区内部有非流形边或面朝向冲突')
                adj[i].add(prev[0])
                adj[prev[0]].add(i)
                users[e] = None
            else:
                users[e] = (i, a, b)
    seen, todo = set(), [ids[0]]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(adj[i] - seen)
    require(seen == selected, '选区须沿共边连通，不允许跨层或多个独立面片')
    seam = {record[1:] for record in users.values() if record}
    rim = {a for a, b in seam}
    require(seam and len(rim) == len(seam) and rim == {b for a, b in seam},
            '边界分叉、重合或缺失')
    require(len(seam) % 2 == 0, f'锁定边界共 {len(seam)} 段，为奇数，不能只铺四边面')
    inner, attached = vertices - rim, set()
    for i, face in enumerate(faces):
        if i in selected or vertices.isdisjoint(face):
            continue
        require(inner.isdisjoint(face), '原内部点仍被区外引用，不能替换')
        for a, b in pairs(tuple(face)):
            e = edge(a, b)
            if e in users:
                require((b, a) in seam and e not in attached, '区外共边方向错误或连接不唯一')
                attached.add(e)
    return seam, vertices, users.keys(), len(vertices) - len(users) + len(selected)


def _layout(seam, sides):
    require(isinstance(sides, (tuple, list)) and len(sides) == 2 and
            all(isinstance(s, (tuple, list)) and len(s) >= 2 for s in sides),
            '请提供两条同向边界点链')
    rim = {a for a, b in seam}
    require(all(type(i) is int and i in rim for s in sides for i in s),
            '边链引用了区外点或内部点')
    a, b = map(tuple, sides)
    explicit = a[0] == a[-1], b[0] == b[-1]
    require(explicit[0] == explicit[1], '两条边链须同时闭合或同时开放')
    if explicit[0]:
        a, b = a[:-1], b[:-1]
    require(len(set(a+b)) == len(a)+len(b), '同一边链有重复点或两条边链相交')
    boundary = {edge(i, j) for i, j in seam}
    closed = explicit[0] or (min(len(a), len(b)) >= 3 and
        edge(a[0], a[-1]) in boundary and edge(b[0], b[-1]) in boundary)
    require(min(len(a), len(b)) >= (3 if closed else 2), '边链采样点不足')
    for chain in (a, b):
        edges = pairs(chain) if closed else zip(chain, chain[1:])
        for i, j in edges:
            require(edge(i, j) in boundary, '边链必须沿原始选区边界连续排列')
            boundary.remove(edge(i, j))
    if closed:
        require(not boundary, '单孔板需要恰好两条完整的闭合边界')
        return a, b, None, None
    neighbors = defaultdict(set)
    for i, j in boundary:
        neighbors[i].add(j)
        neighbors[j].add(i)

    def connector(start, end):
        path = [start]
        while path[-1] != end:
            i = path[-1]
            require(len(neighbors[i]) == 1, '边链方向或端点不匹配，请从对应端依次选取')
            j = neighbors[i].pop()
            neighbors[j].remove(i)
            boundary.remove(edge(i, j))
            path.append(j)
        return path

    left, right = connector(a[0], b[0]), connector(a[-1], b[-1])
    require(not boundary and len(left) == len(right), '两侧锁定横边段数不等，或选区另含孔洞')
    return a, b, left, right


def _prepare(coords, faces, region, sides):
    seam, vertices, edges, chi = _boundary(coords, faces, region)
    a, b, left, right = _layout(seam, sides)
    closed = left is None
    require(chi == (0 if closed else 1), '选区含多余孔、夹点或额外拓扑结构')
    counts = tuple(len(s) - int(not closed) for s in (a, b))
    require(sum(counts) % 2 == 0 and max(counts) <= 2*min(counts),
            '两边段数差须为偶数且不超过短边段数，请分成多道过渡带')
    return seam, vertices, edges, (a, b, left, right), counts


def inspect_region(coords, faces, region, sides):
    """Read the constrained counts. Geometric feasibility is checked by generate."""
    _, _, _, (_, _, left, _), counts = _prepare(coords, faces, region, sides)
    return dict(closed=left is None, counts=counts, rows=None if left is None else len(left)-1)


def _area(flat, f):
    return fsum(flat[a][0]*flat[b][1] - flat[a][1]*flat[b][0] for a, b in pairs(f))


def _plane(coords, faces, region, vertices, edges):
    # Form a stable orthonormal basis, using the longest available directions
    # from a fixed anchor instead of an arbitrary (possibly tiny) first triangle.
    require(all(len(coords[i]) == 3 and all(map(isfinite, coords[i])) for i in vertices),
            '选区含无效三维坐标')
    origin = coords[min(vertices)]
    delta = {i: sub(coords[i], origin) for i in sorted(vertices)}
    axis = max(delta.values(), key=lambda v: dot(v, v))
    span = sqrt(dot(axis, axis))
    require(0 < span < 1e30, '选区尺度无效')
    x = tuple(t/span for t in axis)
    normal = max((cross(x, d) for d in delta.values()), key=lambda v: dot(v, v))
    height = sqrt(dot(normal, normal))
    require(height > span*1e-8, '选区近乎退化为线')
    normal = tuple(t/height for t in normal)
    y = cross(normal, x)
    require(max(abs(dot(d, normal)) for d in delta.values()) <= span*1e-6,
            '过渡带仅支持共面选区，检测到跨层或非平面采样')
    flat = {i: (dot(d, x), dot(d, y), 0.0) for i, d in delta.items()}
    sign = 1 if _area(flat, tuple(faces[region[0]])) > 0 else -1
    for i in region:
        require(sign*_area(flat, tuple(faces[i])) > span**2*1e-14,
                '原选区有反折、重叠或退化面')
    for a, b in edges:
        require(dist(flat[a], flat[b]) > span*1e-10, '原选区含零长边')
    check_edges({i: p[:2] for i, p in flat.items()}, edges, span*1e-10)

    def lift(p):
        return tuple(o + p[0]*u + p[1]*v for o, u, v in zip(origin, x, y))

    return flat, lift


def _open_chart(flat, layout, rows, offset):
    a, b, left, right = layout
    if len(a) > len(b):
        a, b = b, a
        left, right = left[::-1], right[::-1]
    patch = bridge([flat[i] for i in a], [flat[i] for i in b], rows=rows, offset=offset)
    # Keep every original side sample, even for curved or non-uniform rails.
    # Spread the correction across each row and recheck the deformed chart.
    pts = list(patch.vertices)
    fixed = dict(enumerate(a))
    first = len(a)
    for r in range(1, rows):
        width = len(a) if r <= (rows-1)//2 else len(b)
        last = first + width-1
        fixed[first], fixed[last] = left[r], right[r]
        dl = sub(flat[left[r]], pts[first])
        dr = sub(flat[right[r]], pts[last])
        for k in range(first+1, last):
            shift = mix(dl, dr, (k-first)/(width-1))
            pts[k] = tuple(p+d for p, d in zip(pts[k], shift))
        pts[first], pts[last] = flat[left[r]], flat[right[r]]
        first += width
    fixed.update(enumerate(b, first))
    return Patch(pts, patch.faces), fixed


def _hole_chart(flat, layout, rows, offset):
    # Move the seam on both rims by the same fraction of a turn, within
    # half a sample. The correspondence of the fixed starting rays is kept.
    shortest = min(map(len, layout[:2]))
    def rotate(chain):
        shift = int(offset*len(chain)/shortest + .5)
        return chain[shift:] + chain[:shift]
    outer, inner = sorted(map(rotate, layout[:2]), key=lambda f: -abs(_area(flat, f)))
    patch = perforated([flat[i] for i in outer], [flat[i] for i in inner],
                       rows=rows)
    short, long = sorted((outer, inner), key=len)
    fixed = dict(enumerate(short))
    fixed.update(enumerate(long, len(patch.vertices)-len(long)))
    return patch, fixed


def _index(patch, fixed, flat, lift, base, seam, offset):
    require(set(fixed.values()) == {i for i, j in seam}
            and patch.boundary() == set(fixed) and
            all(patch.vertices[k] == flat[v] for k, v in fixed.items()),
            '过渡补片未完整保留边界采样')
    indices, new_points = dict(fixed), []
    for k, p in enumerate(patch.vertices):
        if k not in fixed:
            indices[k] = base + len(new_points)
            new_points.append(lift(p))
    quads = [tuple(indices[k] for k in q) for q in patch.faces]
    boundary = set()
    for q in quads:
        for a, b in pairs(q):
            if (b, a) in boundary:
                boundary.remove((b, a))
            else:
                boundary.add((a, b))
    if {(j, i) for i, j in boundary} == seam:
        quads = [q[::-1] for q in quads]
    else:
        require(boundary == seam, '候选与原有向边界不一致')
    return dict(new_points=new_points, quads=quads, offset=offset)


def generate(coords, faces, region, sides, rows, max_options=12):
    """Enumerate deterministic offsets. Lock the complete oriented rim or reject."""
    require(type(rows) is int and 1 <= rows <= 512, '排数须为 1 到 512 的整数')
    require(type(max_options) is int and 1 <= max_options <= 64, '候选上限须为 1 到 64')
    region = tuple(region)
    seam, vertices, edges, layout, counts = _prepare(coords, faces, region, sides)
    left = layout[2]
    require(left is None or len(left) == rows+1,
            f'横边已锁定 {len(left)-1 if left else 0} 段，排数必须匹配')
    m, n = sorted(counts)
    require(m == n or rows >= 3, '不等段边链需要至少三排过渡空间')
    budget = n*rows
    require(budget <= 4096, '单块过渡补片预计超过 4096 面，请拆分选区')
    flat, lift = _plane(coords, faces, region, vertices, edges)
    make = _hole_chart if left is None else _open_chart
    # A periodic hole layout repeats after m/gcd(m, pole_pairs) rotations.
    last = m//gcd(m, (n-m)//2)-1 if left is None else (2*m-n if n != m else 0)
    count = min(last+1, max_options, 16384//budget)
    offsets = ([0 if left is None else last//2] if count == 1
               else [round(i*last/(count-1)) for i in range(count)])
    options = []
    for offset in offsets:
        try:
            patch, fixed = make(flat, layout, rows, offset)
            options.append(_index(patch, fixed, flat, lift, len(coords), seam, offset))
        except Rejected as error:
            reason = str(error)
    if not options:
        raise Rejected('没有满足锁边和保形条件的过渡方案，请调整起点、排数或分区。' + reason)
    return options
