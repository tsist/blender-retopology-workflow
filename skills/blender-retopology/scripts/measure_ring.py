"""Read-only metrology for one closed regular sleeve. Run from offline Blender."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retopo_paths import KIT
sys.path.insert(0, str(KIT / "03"))
import lathe


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def measure(mesh, origin, frame, mm):
    """Project every tessellated triangle onto a plane normal to the fixed axis."""
    check(0 < len(mesh.vertices) <= 2_000_000, 'mesh outside measurement budget')
    xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', xyz.ravel())
    pos = (xyz-origin) @ frame * mm
    check(np.isfinite(pos).all(), 'invalid coordinates')
    radii = np.linalg.norm(pos[:, :2], axis=1)
    mesh.calc_loop_triangles()
    tris = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', tris.ravel())
    closest = radii.min()
    for offset in range(0, len(tris), 32768):
        p = pos[tris[offset:offset+32768], :2]
        q = np.roll(p, -1, axis=1)
        # If the projection contains the axis in its interior the bore is blocked.
        signs = cross(p, q)
        check(not ((signs.min(axis=1) > 0) | (signs.max(axis=1) < 0)).any(),
              'axis intersects surface')
        edge = q-p
        mag = np.sum(edge*edge, axis=2)
        t = np.divide(-np.sum(edge*p, axis=2), mag, out=np.zeros_like(mag), where=mag>0)
        nearest = p + np.clip(t, 0, 1)[..., None]*edge
        closest = min(closest, np.linalg.norm(nearest, axis=2).min())
    check(closest > 0, 'no open bore')
    return dict(vertices=len(pos), faces=len(mesh.polygons),
                outer_mm=round(float(2*radii.max()), 6),
                bore_vertices_mm=round(float(2*radii.min()), 6),
                axial_passage_mm=round(float(2*closest), 6),
                height_mm=round(float(np.ptp(pos[:, 2])), 6))


def inspect(obj):
    check(obj and obj.type == 'MESH' and obj.visible_get() and obj.mode == 'OBJECT',
          'expected one visible mesh in object mode')
    mesh = obj.data
    check(not mesh.shape_keys and not obj.parent and not obj.constraints and
          not obj.animation_data and not mesh.animation_data, 'static mesh required')
    check(len(obj.modifiers) <= 1 and all(m.type == 'SUBSURF' for m in obj.modifiers),
          'only optional subdivision supported')
    check(0 < len(mesh.vertices) <= 250000 and len(mesh.polygons) <= 500000,
          'control mesh exceeds measurement budget')
    matrix = np.array(obj.matrix_world.to_3x3(), dtype=float)
    scale = np.linalg.norm(matrix[:, 0])
    check(np.linalg.det(matrix) > 0 and np.allclose(matrix.T @ matrix / scale**2,
          np.eye(3), rtol=1.e-5, atol=1.e-6), 'positive uniform scale required')
    mm = 1000 * bpy.context.scene.unit_settings.scale_length * scale
    points = np.array([tuple(v.co) for v in mesh.vertices], dtype=float)
    origin = points.mean(axis=0)
    relative = points-origin
    eps = np.linalg.norm(relative, axis=1).max()*1.e-5
    faces = [tuple(f.vertices) for f in mesh.polygons]
    neighbors, directed, lookup = lathe.topology(points, faces)
    check(len(mesh.edges)*2 == len(directed), 'expected a closed shell, no loose edges')
    axis = lathe.estimate_axis(relative, directed, eps)
    rings, section, closed, u, v, _ = lathe.recover(relative, axis, 0, neighbors, eps)
    check(closed and len(rings) <= 2048, 'requires a closed sleeve with <=2048 rings')
    pairs = [(i, (i+1) % len(rings)) for i in range(len(rings))]
    lathe.validate_bands(rings, pairs, directed, faces, lookup)
    lathe.validate_section(section, pairs, eps)
    frame = np.array((u, v, axis)).T
    configured = next((m.levels for m in obj.modifiers), 0)
    levels = configured if obj.modifiers and obj.modifiers[0].show_viewport else 0
    settings = bpy.context.scene.render
    if settings.use_simplify:
        levels = min(levels, settings.simplify_subdivision)
    face_count = len(mesh.loops)*4**(levels-1) if levels else len(mesh.polygons)
    check(face_count <= 1_800_000, 'reduce measurement workload')
    control = measure(mesh, origin, frame, mm)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    check(len(evaluated.data.polygons) == face_count, 'unexpected evaluated subdivision count')
    viewport = measure(evaluated.data, origin, frame, mm)
    return dict(object=obj.name, rings=len(rings), segments=len(rings[0]),
                configured_levels=configured, viewport_levels=levels,
                control=control, viewport=viewport,
                hidden_in_render=obj.hide_render)


if __name__ == '__main__':
    check(bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv,
          'offline background only, autoexec disabled')
    name, = sys.argv[sys.argv.index('--')+1:]
    print('RING08 ' + json.dumps(inspect(bpy.context.scene.objects.get(name)),
                                  ensure_ascii=True, allow_nan=False))
