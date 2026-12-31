# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure both walls and highlight ripple at specified depths on a pure CC2 candidate.
Offline background only. The saved file needs a static, unmarked original mesh
and a separate active candidate. Positive depths are mm below the old top ring.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


def unit(a):
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    require(np.all(length > 1e-18), "Degenerate direction")
    return a / length


def cross2(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def sample_plane(vertices, tri, z, rays, radius):
    """Intersect each triangle with z and rasterize its exact segment in polar space."""
    n = len(rays)
    above = vertices[tri, 2] > z
    odd = np.where((above[:, 0] == above[:, 1]), 2,
                   np.where(above[:, 0] == above[:, 2], 1, 0))
    base = vertices[tri[np.arange(len(tri)), odd]]
    def cut(k):
        other = vertices[tri[np.arange(len(tri)), (odd + k) % 3]]
        frac = (z - base[:, 2]) / (other[:, 2] - base[:, 2])
        return base + frac[:, None] * (other - base)
    a, b = cut(1), cut(2)
    s = n / math.tau
    angle = np.arctan2(a[:, 1], a[:, 0]) * s
    span = np.arctan2(cross2(a, b), np.sum(a[:, :2] * b[:, :2], axis=1)) * s
    start = np.ceil(np.minimum(angle, angle + span) - 1e-8).astype(np.int64)
    stop = np.floor(np.maximum(angle, angle + span) + 1e-8).astype(np.int64) + 1
    length = stop - start
    seg = np.repeat(np.arange(len(tri)), length)
    require(len(seg) > 0, f"No wall intersections at {z}")
    ray = (np.arange(len(seg)) + (start + length - length.cumsum())[seg]) % n
    p = a[seg]
    d = b[seg] - p
    den = cross2(d, rays[ray])
    frac = np.divide(-cross2(p, rays[ray]), den, out=np.full_like(den, np.nan), where=np.abs(den) > 1e-16)
    valid = (frac >= -1e-6) & (frac <= 1 + 1e-6)
    hit = p[valid] + np.clip(frac[valid, None], 0., 1.) * d[valid]
    ray = ray[valid]
    radii = (hit[:, :2] * rays[ray]).sum(1)
    order = np.lexsort((radii, ray))
    row = ray[order]
    first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    last = np.r_[first[1:], len(row)] - 1
    require(len(first) == n, f"Missing directions at z={z}, found {len(first)} of {n}")
    inner, outer = radii[order[first]], radii[order[last]]
    require(np.all((inner > 0) & (outer < radius) & (outer - inner > 1e-6)),
            f"Sample is not a complete annulus at z={z}")
    extras = (radii > inner[ray] + 1e-7) & (radii < outer[ray] - 1e-7)
    require(not extras.any(), f"Multiple intersections at z={z}, check occlusions and folds")
    result = {}
    for side, ids in (("bore", order[first]), ("outer", order[last])):
        normals = unit(hit[ids, 3:])
        cyl = np.column_stack(((normals[:, :2] * rays).sum(1),
                               cross2(rays, normals), normals[:, 2]))
        angle = np.rad2deg(np.arccos(np.clip(cyl @ unit(cyl.mean(0)), -1., 1.)))
        # Angular variation over one fixed 1/4096 turn chord, for local ripple diagnostics.
        step = n // 4096
        diff = np.roll(cyl, -step, axis=0) - cyl
        jump = np.rad2deg(2 * np.arcsin(np.clip(.5 * np.linalg.norm(diff, axis=1), 0., 1.)))
        result[side] = dict(r=radii[ids], rms=float(np.sqrt(np.mean(angle**2))),
                            jump=float(np.sqrt(np.mean(jump**2))), peak=float(angle.max()))
    return result


def segment_ranges(a, b, dz):
    """Supplementary bound for one complete slice with nearly radial segments.

    Keep *all* projected segments in every angular bin they touch. Include the
    perpendicular foot as well as endpoints. Do not discard local reversals.
    This does not certify absence of folds or substitute for --corners.
    """
    n = 131072
    radii = np.sort(np.linalg.norm(np.concatenate((a, b)), axis=1))
    i = np.diff(radii).argmax()
    middle = (radii[i] + radii[i+1]) * .5
    d = b - a
    d2 = (d*d).sum(1)
    t = np.divide(-(a*d).sum(1), d2, out=np.zeros_like(d2), where=d2 > 0)
    low = np.linalg.norm(a + d*np.clip(t, 0, 1)[:, None], axis=1)
    high = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    require(np.all((low > middle) | (high < middle)), "Walls cannot be separated by radius")
    alpha = np.arctan2(a[:, 1], a[:, 0])
    turn = np.arctan2(cross2(a, b), (a*b).sum(1))
    require(np.max(abs(turn)) < math.pi/2, "Unexpected segment across axis")
    result = {}
    for key, mask in (("outer", low > middle), ("bore", high < middle)):
        ids = np.flatnonzero(mask)
        require(len(ids) >= 3, "Missing wall")
        angle = np.minimum(alpha, alpha + turn)[mask] % math.tau
        length = abs(turn[mask])
        order = np.argsort(angle)
        start = angle[order]
        stop = np.maximum.accumulate(start + length[order])
        require(np.max(np.r_[start[1:], start[0]+math.tau] - stop) < 1e-10,
                "Incomplete angular coverage")
        first = np.floor(angle * n/math.tau - 1e-8).astype(np.int64)
        last = np.floor((angle + length) * n/math.tau + 1e-8).astype(np.int64)
        count = last - first + 1
        require(count.sum() < 16*n, "Excessive overlaps or too many segments")
        pos = np.repeat(np.arange(len(ids)), count)
        bins = (np.arange(len(pos)) + (first + count - count.cumsum())[pos]) % n
        mn, mx = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(mn, bins, low[ids[pos]])
        np.maximum.at(mx, bins, high[ids[pos]])
        require(np.all(mn <= mx), "Missing angular sector")
        reversed_arc = turn[mask] * dz[mask] * (1 if key == 'outer' else -1) < 0
        result[key] = (mn, mx, int(reversed_arc.sum()), float(length[reversed_arc].max(initial=0.)))
    return result


def interval_bound(old, new):
    n = len(old[0])
    dr = np.maximum(abs(new[0] - old[1]), abs(new[1] - old[0]))
    return dict(angular_bins=n, max_radius_bound_mm=float(dr.max()),
                diameter_bound_mm=float(np.max(dr + np.roll(dr, n//2))),
                negative_sectors=[old[2], new[2]], max_backstep_rad=new[3])


def breakpoints(v, faces, z, intervals=False):
    """Partition a star-shaped inner/outer slice into its actual straight segments."""
    above = v[faces, 2] > z
    odd = np.where(above[:, 0] == above[:, 1], 2, np.where(above[:, 0] == above[:, 2], 1, 0))
    rows = np.arange(len(faces))
    base = v[faces[rows, odd], :3]
    def endpoint(j):
        p = v[faces[rows, (odd + j) % 3], :3]
        u = ((z - base[:, 2]) / (p[:, 2] - base[:, 2]))[:, None]
        return base[:, :2] + (p[:, :2] - base[:, :2]) * u
    a, b = endpoint(1), endpoint(2)
    if intervals:
        return segment_ranges(a, b, base[:, 2] - z)
    sign = cross2(a, b)
    t0 = np.arctan2(a[:, 1], a[:, 0])
    length = np.arctan2(sign, (a*b).sum(1))
    angle = (t0 + np.minimum(0., length)) % math.tau
    result = {}
    for key, direction in (("outer", 1), ("bore", -1)):
        take = (direction * sign * (base[:, 2] - z) > 0) & (abs(length) > 1e-12)
        seq = np.flatnonzero(take)
        ids = seq[np.argsort(angle[take])]
        start = angle[ids]
        gaps = (np.roll(start, -1) - start) % math.tau
        require(len(ids) >= 3 and np.max(abs(gaps - abs(length[ids]))) < 1e-8,
                "Expected non-overlapping, complete inner and outer sections")
        p = a[ids]
        d = b[ids] - p
        numer = cross2(p, d)
        slope = np.maximum(abs((p*d).sum(1)), abs((b[ids]*d).sum(1))) / abs(numer)
        # A straight segment has polar radius c / cos(theta - theta0).
        # The curvature bounds linear interpolation error on each angular interval.
        bound = float(np.max(np.maximum(np.linalg.norm(p, axis=1), np.linalg.norm(b[ids], axis=1)) *
                             (1 + 2*slope*slope)))
        result[key] = (start, d, numer, bound)
    return result


def envelope(a, b):
    def radius(data, theta):
        start, d, numer, _ = data
        idx = np.searchsorted(start, theta, side="right") - 1
        e = d[idx]
        return numer[idx] / (np.cos(theta) * e[:, 1] - np.sin(theta) * e[:, 0])
    # Both endpoints of every segment and their antipodes, plus a uniform grid.
    u = np.unique(np.concatenate((a[0] % math.pi, b[0] % math.pi, np.arange(4096)*math.pi/4096)))
    angles = np.r_[u, u + math.pi]
    delta = radius(b, angles) - radius(a, angles)
    diameter = delta[:len(u)] + delta[len(u):]
    idx = np.argmax(abs(diameter))
    gap = float(np.diff(np.r_[u, math.pi]).max())
    return dict(radius_mm=float(abs(delta).max()), diameter_mm=float(abs(diameter[idx])),
                angle_deg=float(np.rad2deg(u[idx])), samples=len(u),
                interpolation_margin_mm=float((a[3]+b[3])*gap*gap/4))


def measure(ctx, obj, plan, depths, corners=False, intervals=False):
    from check_rim_symmetry import array
    rim = plan["rim"]
    axis = unit(np.array(rim["axis"], float))
    x = np.eye(3)[np.argmin(abs(axis))]
    u = unit(x - axis * (x @ axis))
    frame = np.stack((u, np.cross(axis, u), axis))
    ctx.view_layer.update()
    ev = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    m = ev.data
    require(len(m.polygons) == 4 * len(obj.data.loops) and not m.has_custom_normals,
            "Unexpected evaluated mesh or normals")
    m.calc_loop_triangles()
    transform = np.array(ev.matrix_world)
    coord = array(m.vertices, "co", np.float32)
    world = (coord @ transform[:3, :3].T + transform[:3, 3]) * plan["unit"]
    v = ((world - np.array(rim["center"])) * 1000) @ frame.T
    del world, coord
    triangles = array(m.loop_triangles, "vertices", np.int32)
    radius = rim["rb"] * 1100
    near = (v[:, 2] >= -max(depths)) & (np.linalg.norm(v[:, :2], axis=1) < radius)
    blocks = []
    for offset in range(0, len(triangles), 300000):
        part = triangles[offset:offset+300000]
        part = part[near[part].any(1)]
        if len(part):
            heights = v[part, 2]
            blocks.append(part[(heights.min(1) <= -min(depths)) & (heights.max(1) > -max(depths))])
    require(blocks, "No triangles in the requested depth range")
    t = np.concatenate(blocks)
    del blocks
    del triangles
    require(len(t), "No triangles in the requested depth range")
    ids, local = np.unique(t.ravel(), return_inverse=True)
    t = local.reshape(-1, 3)
    v = v[ids]
    # Correct for object rotation and nonuniform scale before comparing directions.
    normal = array(m.vertices, "normal", np.float32)[ids] @ np.linalg.inv(transform[:3, :3]) @ frame.T
    normal = unit(normal)
    xyz = np.column_stack((v, normal))
    angles = np.arange(8192) * (2 * np.pi / 8192)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    lo, hi = v[t, 2].min(1), v[t, 2].max(1)
    rows = []
    for depth in depths:
        faces = t[(lo <= -depth) & (hi > -depth)]
        require(len(faces), f"No section at depth {depth}")
        section = sample_plane(xyz, faces, -depth, rays, radius)
        sectors = breakpoints(xyz, faces, -depth, intervals) if (corners or intervals) else {}
        rows.append([(section[k]["r"], section[k]["rms"], section[k]["jump"], sectors.get(k))
                     for k in ("outer", "bore")])
    return rows


def main():
    require(bpy.app.background and not bpy.app.online_access and "--disable-autoexec" in sys.argv,
            "Use offline background Blender with autoexec disabled")
    kit, source_name, seed, *args = sys.argv[sys.argv.index("--") + 1:]
    corners = "--corners" in args
    intervals = "--intervals" in args
    depths = [float(a) for a in args if a not in ("--corners", "--intervals")]
    require(not intervals or (not corners and len(depths) == 1),
            "Use --intervals separately at a single depth")
    require(depths and np.isfinite(depths).all() and min(depths) > 0, "Specify positive depths in mm")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(Path(__file__).parent), str(Path(kit).resolve(strict=True) / "04")]
    from rt_workbench import repatch
    ctx = bpy.context
    candidate = ctx.active_object
    source = ctx.scene.objects[source_name]
    require(candidate and candidate != source and source.type == candidate.type == "MESH"
            and not source.modifiers and not ctx.scene.render.use_simplify, "Need independent original controls")
    for ob in (source, candidate):
        require(not (ob.animation_data or ob.data.animation_data or ob.data.shape_keys or
                     ob.data.has_custom_normals or ob.constraints), "Static geometry only")
    require(len(candidate.modifiers) == 1, "Need one modifier only")
    m = candidate.modifiers[0]
    require(m.type == "SUBSURF" and m.subdivision_type == "CATMULL_CLARK" and m.show_render
            and m.show_viewport and m.levels == m.render_levels == 2, "Need Catmull-Clark 2/2")
    sizes = np.empty(len(candidate.data.polygons), np.int32)
    candidate.data.polygons.foreach_get("loop_total", sizes)
    require(len(sizes) and (sizes == 4).all(), "Non-quad control mesh")
    marks = {key: [] for key in ("bad", "dense", "guide", "locked", "protect")}
    plan = repatch.region_recipe(ctx, source, marks, dict(mode="rim", seed_face=int(seed), rows=5))
    probe = bpy.data.objects.new("Reference CC2", source.data.copy())
    data = probe.data
    try:
        ctx.scene.collection.objects.link(probe)
        probe.matrix_world = source.matrix_world.copy()
        sub = probe.modifiers.new("Level 2", "SUBSURF")
        sub.levels = sub.render_levels = 2
        old = measure(ctx, probe, plan, depths, corners, intervals)
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)
        bpy.data.meshes.remove(data)
    new = measure(ctx, candidate, plan, depths, corners, intervals)
    for depth, a, b in zip(depths, old, new):
        result = dict(depth_mm=depth)
        for key, (r0, n0, j0, s0), (r1, n1, j1, s1) in zip(("outer", "bore"), a, b):
            dr = r1 - r0
            result[key] = dict(radius_mm=float(np.max(abs(dr))),
                               diameter_mm=float(np.max(abs(dr + np.roll(dr, len(dr) // 2)))),
                               normal_rms_deg=[n0, n1], ripple_step_rms_deg=[j0, j1])
            if corners:
                result[key]["corners"] = envelope(s0, s1)
            if intervals:
                result[key]["intervals"] = interval_bound(s0, s1)
        print("PURE_SECTION", json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
