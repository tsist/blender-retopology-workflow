"""Two-sided triangle contacts. Coordinates and tolerances are millimetres.

The intended common simplex is legal. Touching anywhere else, even tangency
or duplicated geometry under distinct indices, is an error. This is a
floating-point check of the specified tessellation, not a continuous limit
surface test.
"""
import numpy as np


def _length(x):
    return np.sqrt(np.einsum('...i,...i->...', x, x))


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _order(points):
    # Morton key affects pruning cost only. Actual boxes always use float64.
    p = (points - points.min(0)) / np.maximum(np.ptp(points, axis=0), 1.e-15)
    x = (p * 1023).astype(np.uint32)
    x = (x | (x << 16)) & 0x030000ff
    x = (x | (x << 8)) & 0x0300f00f
    x = (x | (x << 4)) & 0x030c30c3
    x = (x | (x << 2)) & 0x09249249
    return np.argsort(x[:, 0] | (x[:, 1] << 1) | (x[:, 2] << 2), kind='stable')


def _broad(tris, eps):
    lo = tris.min(axis=1) - eps
    hi = tris.max(axis=1) + eps
    order = _order(lo + hi)
    levels = [(lo[order], hi[order])]
    while len(levels[-1][0]) > 1:
        a, b = levels[-1]
        left = np.arange(0, len(a), 2)
        right = np.minimum(left+1, len(a)-1)
        levels.append((np.minimum(a[left], a[right]), np.maximum(b[left], b[right])))

    def visit(level, i, j):
        if level == 0:
            keep = i < j
            if keep.any():
                yield order[i[keep]], order[j[keep]]
            return
        lo, hi = levels[level-1]
        for start in range(0, len(i), 32768):
            a = i[start:start+32768]*2
            b = j[start:start+32768]*2
            x = np.concatenate((a, a, a+1, a+1))
            y = np.concatenate((b, b+1, b, b+1))
            ok = (x <= y) & (y < len(lo))
            x, y = x[ok], y[ok]
            for k in range(3):
                ok = (lo[x, k] <= hi[y, k]) & (lo[y, k] <= hi[x, k])
                x, y = x[ok], y[ok]
            if len(x):
                yield from visit(level-1, x, y)

    yield from visit(len(levels)-1, np.zeros(1, int), np.zeros(1, int))


def _sat(a, b, na, nb, eps, shared):
    """Return pair-local indices with contact outside the permitted simplex.

    With a shared vertex moved to the origin, an extra intersection extends
    along a common ray until it reaches one of the two opposite edges. Thus
    test *both* opposite segments against the other full triangle. The full
    triangle/triangle axis set includes every segment/triangle axis.
    """
    ids = np.arange(len(a))
    if shared:
        # Coordinates are now the two outer vertices relative to the origin.
        ea = np.stack((a[:, 0], a[:, 1]-a[:, 0], -a[:, 1]), axis=1)
        eb = np.stack((b[:, 0], b[:, 1]-b[:, 0], -b[:, 1]), axis=1)
    else:
        ea = np.roll(a, -1, axis=1)-a
        eb = np.roll(b, -1, axis=1)-b
    alive_a = np.ones(len(a), bool)
    alive_b = np.ones(len(a), bool)
    # The face normals already reject most opposing sheets. In-plane axes
    # are essential for parallel triangles and collinear segment contacts.
    for k in range(17):
        if not len(ids):
            break
        if k == 0:
            axis = na[ids]
        elif k == 1:
            axis = nb[ids]
        elif k < 5:
            axis = np.cross(na[ids], ea[ids, k-2])
        elif k < 8:
            axis = np.cross(nb[ids], eb[ids, k-5])
        else:
            i, j = divmod(k-8, 3)
            axis = np.cross(ea[ids, i], eb[ids, j])
        pa = np.einsum('ijk,ik->ij', a[ids], axis)
        pb = np.einsum('ijk,ik->ij', b[ids], axis)
        al, ah = pa.min(1), pa.max(1)
        bl, bh = pb.min(1), pb.max(1)
        tol = eps*_length(axis)
        if shared:
            alive_a &= (ah+tol >= np.minimum(bl, 0)) & (al-tol <= np.maximum(bh, 0))
            alive_b &= (bh+tol >= np.minimum(al, 0)) & (bl-tol <= np.maximum(ah, 0))
            keep = alive_a | alive_b
            alive_a, alive_b = alive_a[keep], alive_b[keep]
        else:
            keep = (ah+tol >= bl) & (bh+tol >= al)
        ids = ids[keep]
    return ids


def audit(v, t):
    """Check indexed, oriented triangles. Raise on invalid or degenerate input."""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t)
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or
            t.ndim != 2 or t.shape[1] != 3 or not len(t) or
            t.dtype.kind not in 'iu' or t.min() < 0 or t.max() >= len(v)):
        raise ValueError('expected finite xyz and valid indexed triangles')
    tris = v[t]
    eps = max(1.e-10, np.abs(v).max()*np.finfo(float).eps*128.)
    normal = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    size = _length(normal)
    longest = _length(np.roll(tris, -1, axis=1)-tris).max(1)
    bad = np.flatnonzero((size <= eps*longest) | ~np.isfinite(size))
    if len(bad):
        raise ValueError(f'degenerate triangles: {bad[:12].tolist()}')
    normal /= size[:, None]
    counts = dict(disjoint_ids=0, one_vertex=0, folded=0, winding=0, duplicate=0)
    pairs = []
    candidates = 0

    def add(a, b, kind):
        counts[kind] += len(a)
        for i, j in zip(a[:12-len(pairs)], b[:12-len(pairs)]):
            pairs.append(sorted((int(i), int(j))))

    for a, b in _broad(tris, eps):
        candidates += len(a)
        common = t[a, :, None] == t[b, None, :]
        ca, cb = common.any(axis=2), common.any(axis=1)
        number = ca.sum(axis=1)
        d = number == 3
        add(a[d], b[d], 'duplicate')

        # Two distinct non-collinear triangles with a common edge can
        # overlap elsewhere only when coplanar and on the same side.
        d = number == 2
        if d.any():
            i, j = a[d], b[d]
            ia, ib = ca[d].argmin(1), cb[d].argmin(1)
            same = t[i, (ia+1)%3] == t[j, (ib+1)%3]
            add(i[same], j[same], 'winding')
            delta = tris[j, ib]-tris[i, (ia+1)%3]
            flat = abs(_dot(delta, normal[i])) <= eps
            folded = ~same & flat & (_dot(normal[i], normal[j]) < 0)
            add(i[folded], j[folded], 'folded')

        d = number == 1
        if d.any():
            i, j = a[d], b[d]
            ia, ib = ca[d].argmax(1), cb[d].argmax(1)
            origin = tris[i, ia, None]
            away = np.array((1, 2))
            p = tris[i[:, None], (ia[:, None]+away)%3]-origin
            q = tris[j[:, None], (ib[:, None]+away)%3]-origin
            hits = _sat(p, q, normal[i], normal[j], eps, True)
            add(i[hits], j[hits], 'one_vertex')

        d = number == 0
        if d.any():
            i, j = a[d], b[d]
            origin = tris[i, :1]
            hits = _sat(tris[i]-origin, tris[j]-origin, normal[i], normal[j], eps, False)
            add(i[hits], j[hits], 'disjoint_ids')

    return dict(hits=sum(counts.values()), pairs=pairs, counts=counts,
                triangles=len(t), candidates=candidates, tol_mm=float(eps),
                method='float64 AABB tree + 17 separating axes; common-vertex opposite segments; '
                       'edge winding and coplanar foldback. Tessellated surface only; '
                       'contacts near tolerance may be ambiguous. Not a shell or clearance test.')
