"""Bidirectional sampled surface distance in millimetres, with float64 target search.

No approximate nearest-triangle seed is trusted. For each query point a box
traversal includes every triangle that could be within the current radius.
If the best *actual* distance is larger, enlarge that radius and search again.
This certifies the point queries, not a continuous Hausdorff upper bound.
"""
import numpy as np


def _triangles(v, f):
    p = np.asarray(v, dtype=np.float64)
    ids = np.asarray(f)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or ids.ndim != 2 or ids.shape[1] != 3 or not len(ids)
            or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= len(p)):
        raise ValueError('expected finite points and indexed triangles')
    return p[ids]


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _unit(a):
    length = np.sqrt(_dot(a, a))
    if not (length > 0).all():
        raise ValueError('degenerate triangle')
    return a / length[:, None]


def _boxes(tris):
    """Median splits. Heap's leaf numbers map back to the caller's face order."""
    size = len(tris)
    power = 1 << (size - 1).bit_length()
    order = (np.arange(power) * size) // power
    centers = tris.mean(axis=1)
    width = power
    while width > 1:
        ids = order.reshape(-1, width)
        p = centers[ids]
        axis = np.ptp(p, axis=1).argmax(axis=1)
        mid = width // 2
        perm = np.argpartition(p[np.arange(len(ids)), :, axis], mid, axis=1)
        order = np.take_along_axis(ids, perm, axis=1).ravel()
        width = mid
    lo = np.empty((2 * power, 3), np.float64)
    hi = np.empty_like(lo)
    lo[power:] = tris.min(axis=1)[order]
    hi[power:] = tris.max(axis=1)[order]
    w = power
    while w > 1:
        lo[w//2:w] = np.minimum(lo[w:2*w:2], lo[w+1:2*w:2])
        hi[w//2:w] = np.maximum(hi[w:2*w:2], hi[w+1:2*w:2])
        w //= 2
    return order, lo.T.copy(), hi.T.copy()


class TriangleIndex:
    """Read-only target geometry. Distances and points are in the same units."""

    def __init__(self, v, f):
        tris = _triangles(v, f)
        self.order, self.lo, self.hi = _boxes(tris)
        self.radius = 1e-4 * np.max(self.hi[:, 1] - self.lo[:, 1])
        self.pad = np.finfo(float).eps * np.max(np.abs(tris)) * 16
        self.radius = max(self.radius, self.pad)
        self.corners = [np.ascontiguousarray(tris[:, i]) for i in range(3)]
        a, b, c = self.corners
        n = self.normal = _unit(np.cross(b-a, c-a))
        self.edges = []
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            self.edges.append((start, edge, 1 / _dot(edge, edge), _unit(np.cross(n, edge))))

    def _exact(self, p, q, t, radius):
        # Signed half-plane tests rather than subtracting nearly equal squared
        # lengths in the Gram determinant. Thin plate triangles are common.
        x = p[q]
        height = _dot(x - self.corners[0][t], self.normal[t])
        valid = np.abs(height) <= radius + self.pad
        inside = valid.copy()
        edge_d2 = np.full(len(q), np.inf)
        for a, edge, inv2, inward in self.edges:
            delta = x - a[t]
            sign = _dot(delta, inward[t])
            inside &= sign >= 0
            valid &= sign >= -radius - self.pad
            # For an exterior projection at least one violated half-plane
            # contains the closest edge or one of its endpoints.
            k = np.flatnonzero(valid & (sign < 0))
            e = edge[t[k]]
            d = delta[k]
            fac = np.clip(_dot(d, e) * inv2[t[k]], 0., 1.)
            diff = d - e * fac[:, None]
            edge_d2[k] = np.minimum(edge_d2[k], _dot(diff, diff))
        d2 = np.where(inside, height * height, edge_d2)
        take = valid & (d2 <= radius * radius)
        return q[take], t[take], d2[take]

    def _pairs(self, p, queries, radius):
        """Enumerate conservative box hits. Split dense queries to cap scratch memory."""
        q = queries
        node = np.ones(len(q), dtype=np.intp)
        leaf = len(self.order)
        lo, hi = (p - (radius + self.pad)).T, (p + (radius + self.pad)).T
        depth = leaf.bit_length()-1
        for _ in range(depth):
            if len(q) > 150000 and len(queries) > 1:
                mid = len(queries)//2
                yield from self._pairs(p, queries[:mid], radius)
                yield from self._pairs(p, queries[mid:], radius)
                return
            child = node * 2
            left = np.ones(len(q), bool)
            right = np.ones(len(q), bool)
            for k in range(3):
                a, b = lo[k, q], hi[k, q]
                bottom, top = self.lo[k], self.hi[k]
                left &= (b >= bottom[child]) & (a <= top[child])
                right &= (b >= bottom[child + 1]) & (a <= top[child + 1])
            q = np.concatenate((q[left], q[right]))
            node = np.concatenate((child[left], child[right] + 1))
            if not len(q):
                return
        yield self._exact(p, q, self.order[node-leaf], radius)

    def nearest(self, points):
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError('expected finite query points')
        distances = np.full(len(p), np.inf)
        targets = np.full(len(p), -1, dtype=np.intp)
        for off in range(0, len(p), 8192):
            x = p[off:off+8192]
            best, idx = distances[off:off+len(x)], targets[off:off+len(x)]
            unresolved = np.arange(len(x))
            radius = self.radius
            while len(unresolved):
                for q, t, d2 in self._pairs(x, unresolved, radius):
                    np.minimum.at(best, q, d2)
                    use = best[q] == d2
                    idx[q[use]] = t[use]
                unresolved = unresolved[idx[unresolved] < 0]
                radius *= 4
                if not np.isfinite(radius):
                    raise ValueError('invalid search scale')
        return np.sqrt(distances), targets


def _weights(n):
    # Even subdivisions guarantee the midpoint of every edge. Keep a centroid
    # in the stencil even at resolutions that do not include it automatically.
    if type(n) is not int or n < 1:
        raise ValueError('steps must be a positive integer')
    n += n % 2
    w = [[i/n, j/n, (n-i-j)/n] for i in range(n+1) for j in range(n+1-i)]
    if n % 3:
        w.append([1/3]*3)
    return np.array(w)


def _direction(tris, index, steps, per_face, refine):
    peak = np.zeros(len(tris))
    result = dict(count=0, max_mm=-1.)
    passes = [(np.arange(len(tris)), steps)]
    for ids, n in passes:
        stencil = _weights(n)
        width = max(1, 8192//len(stencil))
        for start in range(0, len(ids), width):
            row = ids[start:start+width]
            xyz = (stencil @ tris[row]).reshape(-1, 3)
            d, t = index.nearest(xyz)
            peak[row] = np.maximum(peak[row], d.reshape(len(row), -1).max(axis=1))
            k = int(d.argmax())
            result['count'] += len(d)
            if d[k] > result['max_mm']:
                result.update(max_mm=float(d[k]), xyz=xyz[k].tolist(),
                              face=int(row[k//len(stencil)]), target=int(t[k]))
        if refine and n == steps:
            passes.append((np.argsort(-peak, kind='stable')[:refine], 2*(steps + steps % 2)))
    if per_face:
        result['face_mm'] = peak.tolist()
    return result


def surface(v, f, w, t, steps=4, *, per_face=False, refine=0):
    """Sample both triangle meshes. Face numbers are zero-based triangle indices.

    Count includes shared-edge and shared-vertex repetitions per incident face.
    refine=N adds a double-density pass on the N largest per-face maxima in each
    direction. Arbitrary narrow extrema between finite samples can be missed.
    """
    if type(refine) is not int or refine < 0:
        raise ValueError('refine must be a nonnegative face count')
    forward = _direction(_triangles(v, f), TriangleIndex(w, t), steps, per_face, refine)
    reverse = _direction(_triangles(w, t), TriangleIndex(v, f), steps, per_face, refine)
    return dict(forward=forward, reverse=reverse, subdivisions=steps+steps%2,
                refine=refine, method='float64 triangle distances; barycentric grid + centroid; '
                'per-face samples with repetitions; not a continuous bound')
