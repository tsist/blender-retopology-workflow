"""Transfer measured master edits to an independently tessellated, bound surface.

All arrays are in the same rest space. The operation is stateless: edits are
absolute, so replaying an edit or undo cannot accumulate displacement. The
caller remains responsible for transactional publication and contact tests.
"""
import numpy as np


def _length(v):
    return np.linalg.norm(v, axis=1)


def _islands(q, active):
    """Partition the moving subgraph without joining through still vertices."""
    parent = np.arange(len(active))
    a = q.ravel()
    b = np.roll(q, -1, axis=1).ravel()
    keep = active[a] & active[b]
    a, b = a[keep], b[keep]
    while True:
        i, j = parent[a], parent[b]
        if np.array_equal(i, j):
            return parent
        np.minimum.at(parent, np.maximum(i, j), np.minimum(i, j))
        parent = parent[parent]


def _frame(x, q, active, axis):
    """Estimate perpendicular clipping directions from local planar patches."""
    f = q[active[q].any(1)]
    a, b, c = x[f[:, :3]].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal -= (normal@axis)[:, None]*axis
    norm = _length(normal)
    if not len(norm) or not np.max(norm) > 0:
        return
    order = np.argsort(-norm)
    transverse = normal[order[0]]/norm[order[0]]
    yield transverse, np.cross(axis, transverse)
    # A thin feature's largest face may be a bevel. Estimate an alternative
    # frame from the principal directions of the moving samples.
    u = x[active]-x[active].mean(0)
    u -= (u@axis)[:, None]*axis
    _, s, basis = np.linalg.svd(u, full_matrices=False)
    if s[0] > 0 and abs(basis[0]@transverse) < .99999:
        yield basis[0], np.cross(axis, basis[0])


def _interval(r, u):
    """Estimate an outward non-increasing clipped ramp.

    For a product u of ramps, r <= start + span*(1-u) on active samples.
    Pure taper samples support this upper envelope. Fit their line after
    excluding saturated samples. Fallback bounds are empirical, not claims
    that the taper is identifiable between two isolated rings.
    """
    full = u >= .995
    if not full.any():
        return None
    start = r[full].max()
    middle = (u > .06) & (u < .94)
    if middle.any():
        a = r[middle]
        b = 1-u[middle]
        # If all interior observations already lie on a single line, use
        # their fit. A saturated sample may have rounded to full amplitude.
        if np.ptp(b) > .03:
            l, h = np.linalg.lstsq(np.stack((np.ones(len(a)), b), 1), a, rcond=None)[0]
            if h > 0 and np.max(abs(a-b*h-l)) < .01*h and l >= start-.04*h:
                return float(l), float(l+h)
        # Minimize intercept+slope/2 by a convex, one-dimensional search.
        lo = 0.
        hi = max(0., ((a-start)/b).max())
        for _ in range(20):
            slope = (lo+hi)*.5
            if b[np.argmax(a-b*slope)] > .5 and (a-b*slope).max() > start:
                lo = slope
            else:
                hi = slope
        span = hi
        intercept = max(start, (a-b*span).max())
        on = abs(a-b*span-intercept) < span*.007
        if on.any() and np.ptp(b[on]) > .04:
            l, h = np.linalg.lstsq(np.stack((np.ones(on.sum()), b[on]), 1), a[on], rcond=None)[0]
            if h > 0 and l >= start-.008*h:
                return float(l), float(l+h)
        if span > 0 and np.max(a)-start > .05*span:
            return float(intercept), float(intercept+span)
    return None


def _product(cols, mag, tol):
    """Build bounded support in intrinsic coordinates, validate on all rows."""
    u = .5 - np.sin(np.arcsin(1-2*np.clip(mag, 0., 1.))/3)
    u[mag >= 1.-tol] = 1.
    strong = mag > tol
    full = u == 1.
    params = []
    for r in cols.T:
        start = r[full].max()
        par = _interval(r, u)
        if par is None:
            # Constrain otherwise unobservable cutoffs with the first static
            # sample beyond the measured moving region. Never fit a false
            # taper inside observed full support.
            edge = r[strong].max()
            stops = r[(mag == 0) & (r > edge)]
            if not len(stops):
                params.append(None)
                continue
            par = float(max(start, edge)), float(stops.min())
        params.append(par)
    if not any(params):
        return None

    def evaluate(z):
        w = np.ones(len(z))
        for r, mask in zip(z.T, params):
            if mask is not None:
                a, b = mask
                w *= np.clip((b-r)/(b-a), 0., 1.)
        h = w*w*(3-2*w)
        h[h < tol] = 0.
        h[h > 1.-tol] = 1.
        return h

    return evaluate, params


def _infer(x, d, q, samples):
    """Fit signed parallel or coaxial motion without any feature labels."""
    mag = _length(d)
    peak = mag.max()
    strong = mag > .22*peak
    if strong.sum() < 6:
        return None
    _, s, basis = np.linalg.svd(d[strong], full_matrices=False)
    moving = mag > 0
    if s[1] < .005*s[0]:
        axis = basis[0]
        if np.median(d[strong]@axis) < 0:
            axis = -axis
        def direction(p):
            return np.broadcast_to(axis, p.shape)
        def candidates():
            for sign in (1, -1):
                yield 'parallel', lambda p, t=sign: (t*(p@axis))[:, None]
            for a, b in _frame(x, q, moving, axis):
                planes = np.stack((axis, -axis, a, -a, b, -b))
                yield 'slabs', lambda p, n=planes: p@n.T
    elif s[2] < .01*s[1]:
        plane = basis[:2]
        axis = basis[-1]
        pencil = (d[strong]@plane.T)[:, ::-1]*[1., -1.]
        origin = x[strong].mean(0)
        rhs = (pencil*((x[strong]-origin)@plane.T)).sum(1)
        offset = np.linalg.lstsq(pencil, rhs, rcond=None)[0]
        center = origin+offset@plane
        sign = np.sign(((x[strong]-center)*d[strong]).sum())
        def transverse(p):
            return ((p-center)@plane.T)@plane
        def direction(p):
            v = transverse(p)
            return v*(sign/np.maximum(1.e-14, _length(v)))[:, None]
        def candidates():
            yield 'radial', lambda p: _length(transverse(p))[:, None]
            for sense in (1, -1):
                yield 'clipped', lambda p, s=sense: np.stack((_length(transverse(p)), s*(p@axis)), 1)
            yield 'band', lambda p: np.stack((_length(transverse(p)), p@axis, -p@axis), 1)
    else:
        return None
    tangent = direction(x)
    proj = (tangent*d).sum(1)
    if _length(d-proj[:, None]*tangent).max() > .005*peak or proj.min() < -.005*peak:
        return None
    # A sharp single plateau without a taper cannot identify falloff.
    if not ((proj > .01*peak) & (proj < .99*peak)).any():
        return None
    plateau = proj[proj > .999*peak]
    if not len(plateau):
        return None
    strength = np.median(plateau)
    if not strength > 0:
        return None
    tol = max(.0005, min(.002, np.spacing(np.float32(np.abs(x[strong]).max()))/strength))
    for kind, coordinates in candidates():
        cols = coordinates(x)
        gates = _product(cols, proj/strength, tol)
        if gates is None:
            continue
        weight, params = gates
        h = weight(cols)
        residual = _length(strength*h[:, None]*tangent-d).max()
        if residual > .025*strength or h[~moving].any():
            continue
        w = weight(coordinates(samples))
        return strength*w[:, None]*direction(samples), dict(
            kind=kind, amplitude=float(strength), peak_residual=float(residual),
            supports=params)
    return None


def _local(x, d, rest, ids, weights, active):
    """Treat dominant plateau stencils separately from true mixtures."""
    raw = np.einsum('ijk,ij->ik', d[ids], weights)
    mass = (weights*active[ids]).sum(1)
    raw[mass <= .01] = 0.
    # Near a moved edge, a closest-triangle foot can lie just outside
    # that edge. Fit the 1D strain through its two moved endpoints.
    rows = np.flatnonzero((mass >= .97) & (mass < 1.))
    if len(rows):
        raw[rows] /= mass[rows,None]
        e = np.argsort(-(weights[rows]*active[ids[rows]]), axis=1)[:,:2]
        ia, ib = np.take_along_axis(ids[rows],e,1).T
        a, b = d[ia], d[ib]
        length = _length(a)
        axis = a/np.maximum(length,1.e-18)[:,None]
        coord = lambda u: (axis*u).sum(1)
        s = coord(x[ib]-x[ia])
        linear = (_length(b-coord(b)[:,None]*axis)<length*.0001) & (abs(s)>1.e-6) & active[ib]
        t = coord(rest[rows]-x[ia])/np.where(linear,s,1.)
        accept = linear & (t>=0.) & (t<=1.)
        raw[rows[accept]] = (a+(b-a)*t[:,None])[accept]
    # Constant-length rotations of direction on a rim produce chord
    # shortening. Recover the length only at uniform, coherent supports.
    rows = np.flatnonzero(mass>=.97)
    if len(rows):
        u = _length(d[ids[rows]].reshape(-1,3)).reshape(-1,3)
        avail = weights[rows]*active[ids[rows]]
        target = (u*avail).sum(1)/mass[rows]
        err = (abs(u-target[:,None])*avail).sum(1)
        n = _length(raw[rows])
        take = (err<target*.0005) & (n>target*.95)
        raw[rows[take]] *= (target[take]/n[take])[:,None]
    return raw, mass<=.01


def _round(rest, delta):
    """Minimax axial step error across the host and GLB binary32 lattices.

    Search adjacent representations along changed components only. Neither
    the global coordinate system nor the reference positions can be shifted.
    """
    result = rest.copy()
    changed = np.any(delta != 0, axis=1)
    r, d = rest[changed], delta[changed]
    if not len(r):
        return result
    axis = d/_length(d)[:, None]
    host = (r+d).astype('f')
    g = lambda u: (u*.001).astype('f').astype(float)*1000.
    reference = g(r)
    def cost(p):
        host_error = (p-r)-d
        export_error = (g(p)-reference)-d
        parallel = lambda e: abs((e*axis).sum(1))
        return (np.maximum(parallel(host_error), parallel(export_error)) +
                .05*np.maximum(_length(host_error), _length(export_error)))
    incumbent = host.astype(float)
    best = cost(incumbent)
    # Keep alternatives within a host rounding-cell error budget
    # along the requested motion. This preserves host precision even
    # when world-space GLB coordinates have a much coarser lattice.
    ulp = np.abs(np.spacing(host).astype(float))
    limit = np.maximum(.5*(ulp*abs(axis)).sum(1), .625*(ulp*(d!=0)).max(1)) + np.finfo(float).eps
    def offer(p):
        error = abs(((p-r-d)*axis).sum(1))
        score = cost(p)
        take = (error <= limit) & (score < best)
        incumbent[take] = p[take]
        best[take] = score[take]
    for dim in range(3):
        if not (d[:,dim] != 0).any():
            continue
        for sense in (-np.inf, np.inf):
            p = incumbent.copy()
            p[:,dim] = np.nextafter(host[:,dim], np.float32(sense))
            p[d[:,dim] == 0,dim] = r[d[:,dim] == 0,dim]
            offer(p)
    # In a plane, quantization along its coarse axis can shorten a radial
    # stroke. Compensate along a finer axis within one coarse-cell radius.
    for dim in range(3):
        if not (d[:,dim] != 0).any():
            continue
        p = incumbent.copy()
        mid = .5*((p-r)+(g(p)-reference))-d
        e = (mid*axis).sum(1)
        n = axis[:,dim]
        radius = (ulp*(d!=0)).max(1)
        shift = np.divide(-e,n,out=np.zeros_like(e),where=abs(n)>1.e-8)
        p[:,dim] = (p[:,dim]+np.clip(shift,-radius,radius)).astype('f')
        offer(p)
    # Even +0 can change the sign bit of a stationary -0.
    result[changed] = np.where(d != 0, incumbent, r)
    return result


def _orient(rest, result, tri):
    def normal(p):
        a, b, c = p[tri].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    return bool(((normal(rest)*normal(result)).sum(1) > 0).all())


def deform(x, y, q, rest, tri, ids, weights):
    """Return independent absolute positions and JSON-safe diagnostics."""
    x, y, rest, weights = [np.asarray(a, dtype=float) for a in (x, y, rest, weights)]
    q, tri, ids = [np.asarray(a) for a in (q, tri, ids)]
    if (x.ndim != 2 or x.shape[1] != 3 or x.shape != y.shape or
            rest.ndim != 2 or rest.shape[1] != 3 or
            any(not np.isfinite(a).all() for a in (x, y, rest, weights)) or
            ids.shape != (len(rest), 3) or ids.shape != weights.shape or
            weights.min() < 0 or not np.allclose(weights.sum(1), 1., rtol=0., atol=1.e-6)):
        raise ValueError('invalid deformation data')
    for a, n, k in ((q, len(x), 4), (tri, len(rest), 3), (ids, len(x), 3)):
        if (a.dtype.kind not in 'iu' or a.ndim != 2 or not len(a) or
                a.shape[1] != k or a.min() < 0 or a.max() >= n):
            raise ValueError('invalid deformation index')
    d = y-x
    active = np.any(d != 0, axis=1)
    if not active.any():
        return rest.copy(), dict(kind='rest')
    bound, still = _local(x, d, rest, ids, weights, active)
    field = _infer(x, d, q, rest)
    if field is not None:
        displacement, log = field
    else:
        displacement = bound.copy()
        log = dict(kind='support', anchored=int(still.sum()))
        labels = _islands(q, active)
        roots, count = np.unique(labels[active], return_counts=True)
        if 1 < len(roots) <= 12:
            fits = []
            for root in roots[count >= 6]:
                mask = (labels == root) & active
                choose = (mask[ids]*weights).sum(1) > .01
                if not choose.any():
                    continue
                fit = _infer(x, d*mask[:, None], q, rest[choose])
                if fit is not None:
                    displacement[choose] = fit[0]
                    fits.append(fit[1])
            if fits:
                log.update(kind='islands', fits=fits)
    result = _round(rest, displacement)
    if not np.isfinite(result).all() or not _orient(rest, result, tri):
        # Never damp a requested motion just to make a broken face pass.
        result = _round(rest, bound)
        if not np.isfinite(result).all() or not _orient(rest, result, tri):
            raise ValueError('motion inverts runtime faces')
        log = dict(kind='support', anchored=int(still.sum()), fallback='orientation')
    return result, log
