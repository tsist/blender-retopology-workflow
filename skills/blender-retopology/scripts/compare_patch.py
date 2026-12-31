"""Local A/B control cages and Catmull-Clark stripe-light inspection in Blender 5.3.
    blender -b --factory-startup --offline-mode --disable-autoexec INPUT.blend \
      --python-exit-code 1 -P compare.py -- JOB.json
JOB: source, candidate (object names), before, after (face ID lists),
     view (target to camera, world space), out (new absolute .png).
Only selected polygons and one adjacent vertex ring are shown. Subdivision
evaluates the complete raw mesh first. Scene modifiers and materials excluded.
Based on blender-retopology/scripts/view.py and retopology/09/proof.py.
"""
from pathlib import Path
import json
import struct
import sys
import zlib

import bpy
import blf
import imbuf
import numpy as np


W, H, AA = 704, 384, 2
LABEL, GAP = 48, 12
BG = (233, 240, 244)


def need(test, msg):
    if not test:
        raise ValueError(msg)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-15)


def values(items, key, arity=1, dtype=np.int32):
    data = np.empty(len(items)*arity, dtype=dtype)
    items.foreach_get(key, data)
    return data.reshape(-1, arity) if arity > 1 else data


def coords(obj):
    m = np.asarray(obj.matrix_world)
    return values(obj.data.vertices, 'co', 3, np.float32) @ m[:3, :3].T + m[:3, 3]


def layers(obj, indices):
    m = obj.data
    need(type(indices) is list and len(indices) > 0
         and all(type(i) is int and 0 <= i < len(m.polygons) for i in indices)
         and len(set(indices)) == len(indices), 'invalid face indices on ' + obj.name)
    need(0 < len(m.loops) <= 400000, 'isolate a smaller object (up to 400k corners)')
    sel = np.zeros(len(m.polygons), np.int32)
    sel[indices] = 2
    face = np.repeat(np.arange(len(m.polygons)), values(m.polygons, 'loop_total'))
    vert = values(m.loops, 'vertex_index')
    ring = np.zeros(len(m.vertices), bool)
    ring[vert[sel[face] == 2]] = True
    sel[face[ring[vert]]] = 1
    sel[indices] = 2
    return sel, coords(obj)[ring]


def camera(eye, points):
    eye = np.asarray(eye, dtype=float)
    need(eye.shape == (3,) and np.isfinite(eye).all() and np.linalg.norm(eye) > 1.e-9, 'invalid view')
    eye = unit(eye)
    up = (0, 1, 0) if abs(eye[2]) > .999 else (0, 0, 1)
    right = unit(np.cross(up, eye))
    basis = np.column_stack((right, np.cross(eye, right), eye))
    p = points @ basis
    extent = np.ptp(p, axis=0)
    need(np.isfinite(p).all() and min(extent[:2]) > 1.e-10, 'edge-on or invalid view')
    scale = .89 * AA * min(np.array([W, H]) / extent[:2])
    return basis, (p.min(0)+p.max(0))*.5, scale


def surface(obj, marks, cam, wire):
    basis, mid, scale = cam
    m = obj.data
    m.calc_loop_triangles()
    points = (coords(obj) @ basis-mid) * scale
    points[:, 1] *= -1
    points[:, :2] += ((W*AA-1)*.5, (H*AA-1)*.5)
    src = values(m.loop_triangles, 'polygon_index')
    active = marks[src] > 0
    indices = values(m.loop_triangles, 'vertices', 3)[active]
    corners = values(m.loop_triangles, 'loops', 3)[active]
    faces = src[active]
    if wire:
        totals = values(m.polygons, 'loop_total')[faces]
        edges = ((np.roll(corners, -2, axis=1)-np.roll(corners, -1, axis=1)) % totals[:, None]) == 1
    else:
        cn = values(m.corner_normals, 'vector', 3, np.float32)
        normals = unit(cn @ np.linalg.inv(np.asarray(obj.matrix_world)[:3, :3])) @ basis
    light = unit(np.array([-.43, .51, .79]))
    stripe = unit(np.array([.80, .52, -.30]))
    depth = np.full((H*AA, W*AA), -np.inf)
    pic = np.full((H*AA, W*AA, 3), BG, np.uint8)
    owners = np.zeros((H*AA, W*AA), np.uint8)
    v = points[indices]
    low = np.maximum(np.ceil(v[:, :, :2].min(1)), 0).astype(np.int64)
    high = np.minimum(np.floor(v[:, :, :2].max(1))+1, (W*AA, H*AA)).astype(np.int64)
    budget = 0
    for k in np.flatnonzero((high > low).all(1)):
        x0, y0 = low[k]
        x1, y1 = high[k]
        a, b, c = v[k]
        d, e = b-a, c-a
        nz = d[0]*e[1]-d[1]*e[0]
        if abs(nz) < 1.e-9:
            continue
        budget += (y1-y0)*(x1-x0)
        need(budget < 280_000_000, 'too much overlap, try a different view')
        tag = marks[faces[k]]
        if wire:
            n = unit(np.cross(d, e))*[1., -1., 1.]
            base = np.array([89, 206, 190] if tag == 2 else [198, 213, 224])
            fill = base*(.73+.27*abs(n@light))
            lengths = np.linalg.norm(np.roll(v[k], 1, axis=0)[:, :2]-np.roll(v[k], -1, axis=0)[:, :2], axis=1)
            limits = np.where(edges[k], lengths*(.77 if tag == 2 else .46)*AA/abs(nz), -1.)
        dx = np.arange(x0, x1)[None, :]-a[0]
        for y in range(y0, y1, 96):
            yy = min(y+96, y1)
            dy = np.arange(y, yy)[:, None]-a[1]
            u = (dx*e[1]-dy*e[0])/nz
            t = (dy*d[0]-dx*d[1])/nz
            q = 1.-u-t
            z = a[2]+u*d[2]+t*e[2]
            tile = depth[y:yy, x0:x1]
            hit = (u >= -1.e-8) & (t >= -1.e-8) & (q >= -1.e-8) & (z > tile)
            if not hit.any():
                continue
            tile[hit] = z[hit]
            owners[y:yy, x0:x1][hit] = tag
            rgb = pic[y:yy, x0:x1]
            if wire:
                rgb[hit] = fill
                rgb[hit & ((q < limits[0]) | (u < limits[1]) | (t < limits[2]))] = (
                    [10, 46, 59] if tag == 2 else [102, 127, 145])
            else:
                weights = np.column_stack((q[hit], u[hit], t[hit]))
                n = unit(weights @ normals[corners[k]])
                reflected = 2*n[:, 2:3]*n-[0., 0., 1.]
                beam = (.5+.5*np.cos(15*(reflected@stripe)+.7))**11
                shade = .34+.66*np.abs(n@light)
                colors = shade[:, None]*[97., 134., 155.] + beam[:, None]*[168., 156., 132.]
                rgb[hit] = np.clip(colors, 0, 255).astype(np.uint8)
    visible = int(np.sum(owners == 2)/(AA*AA))
    need(visible > 32, 'selection occluded: choose another view')
    return pic.reshape(H, AA, W, AA, 3).mean(axis=(1, 3)).astype(np.uint8), visible


def subdivided(obj, marks, cam):
    # Use an independent evaluated mesh; no modifier or attribute is added to the source.
    m = obj.data.copy()
    copy = bpy.data.objects.new('Local stripe diagnostic', m)
    try:
        copy.matrix_world = obj.matrix_world.copy()
        ctx = bpy.context
        ctx.scene.collection.objects.link(copy)
        attr = m.attributes.new('rt_compare_region', 'INT', 'FACE')
        field = attr.name
        attr.data.foreach_set('value', marks)
        m.polygons.foreach_set('use_smooth', np.ones(len(m.polygons), bool))
        mod = copy.modifiers.new('Inspection L2', 'SUBSURF')
        mod.subdivision_type = 'CATMULL_CLARK'
        mod.levels = mod.render_levels = 2
        ctx.view_layer.update()
        evaluated = copy.evaluated_get(ctx.evaluated_depsgraph_get())
        em = evaluated.data
        need(len(em.polygons) == 4*len(m.loops), 'level 2 was not evaluated; check scene simplification')
        tags = values(em.attributes[field].data, 'value')
        return surface(evaluated, tags, cam, False)
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        if m.users == 0:
            bpy.data.meshes.remove(m)


def caption(font, title, subtitle):
    buf = imbuf.new((W, LABEL))
    try:
        with buf.with_buffer(write=True) as pixels:
            np.asarray(pixels)[:] = (21, 46, 60, 255)
        with blf.bind_imbuf(font, buf):
            blf.size(font, 21)
            blf.color(font, .93, .97, 1., 1.)
            blf.position(font, 20., 16., 0.)
            blf.draw_buffer(font, title)
            blf.size(font, 18)
            blf.color(font, .45, .89, .81, 1.)
            blf.position(font, W-20.-blf.dimensions(font, subtitle)[0], 17., 0.)
            blf.draw_buffer(font, subtitle)
        with buf.with_buffer() as pixels:
            return np.asarray(pixels)[::-1, :, :3].copy()
    finally:
        buf.free()


def png(pic):
    def chunk(name, data):
        return struct.pack('>I', len(data))+name+data+struct.pack('>I', zlib.crc32(name+data))
    h, w, _ = pic.shape
    header = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    body = b''.join(b'\0'+row.tobytes() for row in pic)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', header)+chunk(b'IDAT', zlib.compress(body, 6))+chunk(b'IEND', b'')


def main(job):
    need(bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv,
         'requires Blender background, --offline-mode and --disable-autoexec')
    data = json.loads(Path(job).read_text('utf-8-sig'))
    dest = Path(data['out'])
    need(dest.is_absolute() and dest.parent.is_dir() and not dest.exists()
         and dest.suffix.lower() == '.png' and ':' not in str(dest)[2:], 'choose a new absolute PNG path')
    objects = [bpy.context.scene.objects[k] for k in (data['source'], data['candidate'])]
    need(all(obj.type == 'MESH' and obj.mode == 'OBJECT' for obj in objects), 'object-mode meshes only')
    selected = [layers(obj, data[k]) for obj, k in zip(objects, ('before', 'after'))]
    cam = camera(data['view'], np.vstack([x[1] for x in selected]))
    font = blf.load('C:/Windows/Fonts/msyh.ttc')
    need(font >= 0, 'requires Microsoft YaHei on Windows')
    stats = []
    columns = []
    for obj, (marks, _), label in zip(objects, selected, ('改前', '改后')):
        count = int(np.sum(marks == 2))
        cage, cpx = surface(obj, marks, cam, True)
        stripes, spx = subdivided(obj, marks, cam)
        stats.append(dict(object=obj.name, faces=count, cage_pixels=cpx, stripe_pixels=spx))
        columns.append(np.vstack([caption(font, label + '   /   控制网格', f'选区  {count} 面'),
                                  cage, np.full((GAP, W, 3), 255, np.uint8),
                                  caption(font, label + '   /   二级细分', '统一平滑着色  ·  条光'),
                                  stripes]))
    pic = np.hstack([columns[0], np.full((len(columns[0]), GAP, 3), 255, np.uint8), columns[1]])
    with dest.open('xb') as f:
        f.write(png(pic))
    print('RT_COMPARE ' + json.dumps(dict(out=str(dest), view=data['view'], coverage=stats),
                                     ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--')+1])
