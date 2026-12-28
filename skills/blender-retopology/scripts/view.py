"""Blender 5.3 background: INPUT.blend -P view.py -- OBJECT FRESH.png [angle|front|top].

Orthographic, single-object control cage, opaque faces; no scene or image edits.
Run retopo inspect first: a matching index map does not certify hand edits.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path
import zlib

import bpy
import numpy as np

EYE = {'angle': (.5, -1., .52), 'front': (0., -1., 0.), 'top': (0., 0., 1.)}
PALETTE = np.array([(244, 247, 249), (204, 219, 230), (24, 50, 68),
                    (255, 124, 80), (83, 203, 156), (55, 65, 221)], dtype=np.uint8)
W, H, S = 960, 768, 2


def need(test, reason):
    if not test:
        raise ValueError(reason)


def marks_for(scene, obj):
    marks = {k: set() for k in ('bad', 'protect', 'locked')}
    if not scene.get('rt04_workbench'):
        return marks, 'none'
    state = json.loads(scene['rt04_workbench'])
    cur = state['current']
    if cur['name'] != obj.name:
        return marks, 'not current'
    mesh = obj.data
    h = hashlib.sha256(str(len(mesh.vertices)).encode())
    for items in (mesh.edges, mesh.polygons):
        for item in items:
            h.update(str(tuple(item.vertices)).encode())
    if (state['version'] != '0.4.0-dev' or state['scene'] != scene.name
            or state['layer'] != bpy.context.view_layer.name
            or obj.get('rt04_id') != cur['id'] or mesh.users != 1
            or cur['topology'] != h.hexdigest()):
        return marks, 'suppressed: verify workbench and topology'
    for k in marks:
        pool = mesh.edges if k == 'locked' else mesh.polygons
        ids = cur['marks'][k]
        need(all(type(i) is int and 0 <= i < len(pool) for i in ids), 'invalid workbench index')
        marks[k].update(ids)
    return marks, 'indices only: require retopo inspect to rule out stale edits'


def preview(mesh, points, eye, marks):
    """Paint the closest triangle per subpixel, drawing only original polygon edges."""
    up = [0, 1, 0] if eye[2] == 1 else [0, 0, 1]
    right = np.cross(up, eye)
    right /= np.linalg.norm(right)
    p = points @ np.column_stack((right, np.cross(right, eye), eye))
    extent = np.ptp(p[:, :2], axis=0)
    need(min(extent) > 0, 'edge-on projection: change camera')
    scale = .9 * S * min(np.array([W, H]) / extent)
    p -= (p.max(0) + p.min(0)) * .5
    p *= scale
    p[:, :2] += [(W*S-1)/2, (H*S-1)/2]
    depth = np.full((H*S, W*S), -np.inf)
    pixels = np.full((H*S, W*S, 3), PALETTE[0], dtype=np.uint8)
    light = np.array([-.36, -.47, .805])
    samples = 0
    for tri in mesh.loop_triangles:
        parent = tri.polygon_index
        v = p[list(tri.vertices)]
        normal = np.cross(v[1]-v[0], v[2]-v[0])
        area = normal[2]
        if abs(area) < 1e-8:
            continue
        x0, y0 = np.ceil(v[:, :2].min(0)).astype(int)
        x1, y1 = np.floor(v[:, :2].max(0)).astype(int) + 1
        if x1 <= x0 or y1 <= y0:
            continue
        samples += (y1-y0) * (x1-x0)
        need(samples < 240_000_000, 'too much projected overlap: isolate a smaller part')
        normal /= np.linalg.norm(normal)
        shade = .70 + .30 * abs(normal @ light)
        material = 3 if parent in marks['bad'] else 4 if parent in marks['protect'] else 1
        color = (PALETTE[material] * shade).astype(np.uint8)
        edges = []
        poly = mesh.polygons[parent]
        for i, j in ((1, 2), (2, 0), (0, 1)):
            a, b = tri.loops[i], tri.loops[j]
            if (b-a) % poly.loop_total == 1:
                locked = mesh.loops[a].edge_index in marks['locked']
                radius = S*(1.95 if locked else .72)
                edges.append((radius * np.linalg.norm(v[j,:2]-v[i,:2]) / abs(area), locked))
            else:
                edges.append((-1., False))
        dx = np.arange(x0, x1)[None, :] - v[0,0]
        for start in range(y0, y1, 128):
            stop = min(start+128, y1)
            dy = np.arange(start, stop)[:, None] - v[0,1]
            u = (dx*(v[2,1]-v[0,1]) - dy*(v[2,0]-v[0,0])) / area
            t = (dy*(v[1,0]-v[0,0]) - dx*(v[1,1]-v[0,1])) / area
            q = 1-u-t
            z = q*v[0,2]+u*v[1,2]+t*v[2,2]
            tile = depth[start:stop, x0:x1]
            hit = (u >= -1.e-9) & (t >= -1.e-9) & (q >= -1.e-9) & (z > tile)
            if not hit.any():
                continue
            tile[hit] = z[hit]
            rgb = pixels[start:stop, x0:x1]
            rgb[hit] = color
            strokes = list(zip(edges, (q, u, t)))
            for (width, locked), d in sorted(strokes, key=lambda row: row[0][1]):
                if width > 0:
                    rgb[hit & (d <= width)] = PALETTE[5 if locked else 2]
    need(np.isfinite(depth).any(), 'no visible faces: change camera')
    return pixels.reshape(H,S,W,S,3).mean((1,3)).astype(np.uint8)


def encode(rgb):
    def chunk(name, body):
        return struct.pack('>I', len(body)) + name + body + struct.pack('>I', zlib.crc32(name+body))
    raw = b''.join(b'\0'+row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', W, H, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def main(name, target, view='angle'):
    need(bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv,
         'run Blender in background offline with --disable-autoexec')
    dest = Path(target)
    need(dest.suffix.lower() == '.png' and dest.parent.is_dir() and not dest.exists()
         and ':' not in str(dest)[2:], 'choose an unused .png in an existing directory')
    scene = bpy.context.scene
    obj = scene.objects.get(name)
    need(obj and obj.type == 'MESH' and obj.mode == 'OBJECT', 'choose an object-mode mesh by name')
    mesh = obj.data
    need(0 < len(mesh.loops) <= 400000 and len(mesh.vertices) <= 250000
         and len(mesh.edges) <= 500000, 'single part only, up to 400k corners, 250k points, 500k edges')
    need(view in EYE, 'view must be front, top, or angle')
    eye = np.array(EYE[view])
    eye /= np.linalg.norm(eye)
    matrix = np.array(obj.matrix_world)
    points = np.array([v.co[:] for v in mesh.vertices]) @ matrix[:3,:3].T + matrix[:3,3]
    need(np.isfinite(points).all(), 'non-finite geometry')
    marks, status = marks_for(scene, obj)
    png = encode(preview(mesh, points, eye, marks))
    quad = sum(f.loop_total == 4 for f in mesh.polygons)
    tris = sum(f.loop_total == 3 for f in mesh.polygons)
    result = dict(object=name, vertices=len(mesh.vertices), edges=len(mesh.edges),
                  faces=len(mesh.polygons), quads=quad, triangles=tris, ngons=len(mesh.polygons)-quad-tris,
                  units=scene.unit_settings.system, scale_length=scene.unit_settings.scale_length,
                  dimensions_world_BU=np.ptp(points, axis=0).round(8).tolist(),
                  modifiers_excluded=[m.type for m in obj.modifiers], eye_from_target=eye.round(6).tolist(),
                  view=view, marks={k:len(v) for k,v in marks.items()}, marks_status=status,
                  legend={'bad':'orange','protect':'green','locked':'indigo'}, image=str(dest))
    with dest.open('xb') as f:
        f.write(png)
    print('RTVIEW '+json.dumps(result, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[sys.argv.index('--')+1:])
