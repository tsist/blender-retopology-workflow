# SPDX-License-Identifier: GPL-3.0-or-later
"""Test whether an exactly axisymmetric replacement can match an existing L2 rim.
Run in a fresh offline background process on the pre-apply workbench. No save.
This is a rejection test only. A small sample cannot establish feasibility.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def array(items, field, dtype):
    out = np.empty((len(items), 3), dtype)
    items.foreach_get(field, out.ravel())
    return out


def surface(ctx, obj, plan):
    rim = plan["rim"]
    axis = np.array(rim["axis"], dtype=float)
    axis /= np.linalg.norm(axis)
    u = np.eye(3)[np.argmin(abs(axis))]
    u -= (u @ axis) * axis
    u /= np.linalg.norm(u)
    frame = np.stack((u, np.cross(axis, u), axis))
    probe = bpy.data.objects.new("Temporary L2 measurement", obj.data.copy())
    data = probe.data
    try:
        ctx.scene.collection.objects.link(probe)
        modifier = probe.modifiers.new("Level 2", "SUBSURF")
        modifier.subdivision_type = "CATMULL_CLARK"
        modifier.levels = modifier.render_levels = 2
        ctx.view_layer.update()
        mesh = probe.evaluated_get(ctx.evaluated_depsgraph_get()).data
        if len(mesh.polygons) != 4 * len(data.loops):
            raise ValueError("Unexpected subdivision level")
        mesh.calc_loop_triangles()
        xyz = array(mesh.vertices, "co", np.float32)
        triangles = array(mesh.loop_triangles, "vertices", np.int32)
        matrix = np.array(obj.matrix_world)
        world = (xyz @ matrix[:3, :3].T + matrix[:3, 3]) * plan["unit"]
        return ((world - np.array(rim["center"])) * 1000) @ frame.T, triangles
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)
        bpy.data.meshes.remove(data)


def nearest_distance(point, vertices, faces):
    """Double precision check of the strongest BVH witness against all triangles."""
    best = np.inf
    for start in range(0, len(faces), 65536):
        a, b, c = vertices[faces[start:start + 65536]].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(norm[:, None], 1e-30)
        inside = norm > 1e-30
        for x, y in ((a, b), (b, c), (c, a)):
            e = y - x
            inside &= (np.cross(e, point - x) * normal).sum(1) >= 0
            t = ((point - x) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30)
            delta = point - x - np.clip(t, 0, 1)[:, None] * e
            best = min(best, np.linalg.norm(delta, axis=1).min())
        if inside.any():
            best = min(best, np.abs(((point - a) * normal).sum(1)[inside]).min())
    return float(best)


def diagnose(vertices, triangles, plan):
    rim = plan["rim"]
    height = abs((plan["coords"][rim["base"][0]] - rim["center"]).dot(rim["axis"])) * 1000
    radius = np.linalg.norm(vertices[:, :2], axis=1)
    ids = np.flatnonzero((radius >= 500 * (rim["rt"] + rim["ri"])) &
                         (radius <= 1000 * rim["rb"]) &
                         (vertices[:, 2] >= -1.5 * height) & (vertices[:, 2] <= 0))
    if len(ids) < 8:
        raise ValueError("Insufficient samples on shoulder")
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), 1536), dtype=int)]
    points = vertices[ids]
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    best = -1
    # Prime spacing avoids repeating the same phases on common 32/64-sided parts.
    for deg in np.arange(1, 97) * (360 / 97):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        moved = points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        d = np.array([tree.find_nearest(x)[3] for x in moved.tolist()])
        i = d.argmax()
        if d[i] > best:
            best, angle, point, rotated = d[i], deg, points[i], moved[i]
    distance = nearest_distance(rotated, vertices, triangles)
    # p is an evaluated vertex of S. If A is invariant under rotation R and
    # dH(S,A) <= e, then d(Rp,S) <= d(p,A) + dH(A,S) <= 2e.
    return dict(samples=len(ids), rotations=96, radius_mm=float(np.linalg.norm(point[:2])),
                z_relative_to_top_mm=float(point[2]), angle_deg=float(angle),
                rotated_distance_mm=distance, symmetry_lower_bound_mm=distance / 2,
                scope="fixed-axis rotational symmetry only, not an acceptance test")


def main():
    if not (bpy.app.background and not bpy.app.online_access and "--disable-autoexec" in sys.argv):
        raise RuntimeError("Use offline background Blender with autoexec disabled")
    kit, seed = sys.argv[sys.argv.index("--") + 1:]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(kit).resolve(strict=True) / "04"))
    from rt_workbench import core, repatch

    ctx = bpy.context
    state = core.inspect(ctx)
    obj = ctx.scene.objects[state["candidate"]]
    if state["stale"] or obj.modifiers or obj.data.shape_keys or ctx.scene.render.use_simplify:
        raise ValueError("Need current unmodified controls with scene simplification off")
    plan = repatch.region_recipe(ctx, obj, state["marks"], dict(mode="rim", seed_face=int(seed), rows=5))
    print("RIM_SYMMETRY", json.dumps(diagnose(*surface(ctx, obj, plan), plan), allow_nan=False))


if __name__ == "__main__":
    main()
