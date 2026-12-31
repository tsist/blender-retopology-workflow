"""V5-only fit reserve. All lengths in millimetres.

Rebind a small call graph in private function namespaces to keep the
historically locked algorithms unchanged. No module globals are patched.
"""
import numpy as np
from types import FunctionType, SimpleNamespace
from ..v4 import radial, rad_fit, design
from ..regrid import ruled
from ..regrid.regions import dist
from ..regrid.source import need

def _bind(fn, **links):
    private = dict(fn.__globals__, **links)
    return FunctionType(fn.__code__, private, fn.__name__, fn.__defaults__, fn.__closure__)

def _view(module, **links):
    return SimpleNamespace(**{**vars(module), **links})

def _matrix(X, runs, ctr, rows, grid):
    # Use the original active set. Give the bore a smaller feasible residual
    # by scaling BOTH the Jacobian rows and residuals. Scale wall rows consistently. The external
    # profile check is still in physical millimetres.
    counts = []
    def constraints(*args):
        M, z = rad_fit.b.constraints(*args)
        counts.append(int(np.count_nonzero(np.abs(z) > .0054)))
        return M, z
    matrix = _bind(rad_fit._matrix, b=_view(rad_fit.b, constraints=constraints))
    M, z, wall = matrix(X, runs, ctr, rows, grid)
    need(len(counts) == len(runs), 'unknown fit constraint order')
    first = sum(counts[:-1])
    interior = slice(first, first + counts[-1])
    M[interior] *= 1.23
    z[interior] *= 1.23
    M[interior.stop:] *= 1.11
    z[interior.stop:] *= 1.11
    return M, z, wall * 1.11

_fit_core = _bind(rad_fit.fit, _matrix=_matrix)

def _fit(g, parts, ctr, counts, pins, probes, cache):
    # Keep odd parity and the enclosing rail limit. This modifies counts
    # before any cost is recorded, so the annulus, pins and adjacent planes
    # are costed together.
    radius = max(row['radius'] for row in parts[-1])
    k = int(np.ceil(np.pi / np.arccos(1 - min(.0085/radius, .3))))
    if len(counts) >= 2:
        counts[-1] = min(counts[-2], max(counts[-1], k+1-k%2))
    return _fit_core(g, parts, ctr, counts, pins, probes, cache)

def _slot(g, i, n=None):
    # Proportion the normal displacement on the narrower ruled profile to
    # the estimated stretch of a symmetric 0.20 mm opening. A square root
    # splits the margin between inner chord sag and outer control overshoot.
    arcs = sorted(g.edges[i], key=lambda u: len(g.raw(u)), reverse=True)[:2]
    widest = max(dist(g.raw(u)[0], g.raw(u)[-1]) for u in arcs)
    def sample(p, n, offset, ts=None):
        width = dist(p[0], p[-1])
        if width < widest - .0001:
            need(width > 0, 'closed slot')
            offset /= np.sqrt(1 + .20/width)
        return ruled.sample(p, n, offset, ts=ts)
    return _bind(ruled.slot, sample=sample)(g, i, n)

_column = _bind(radial._column, fit=_view(rad_fit, fit=_fit))
_curves = _bind(radial.s._curves, ruled=_view(ruled, slot=_slot))
plan = _bind(radial.plan, _column=_column, s=_view(radial.s, _curves=_curves))
emit = radial.emit

def _options(v,t):
    yield 'columns with edit reserve', SimpleNamespace(plan=plan, emit=emit), {}
    yield from design._options(v,t)

control = _bind(design.control, _options=_options)
