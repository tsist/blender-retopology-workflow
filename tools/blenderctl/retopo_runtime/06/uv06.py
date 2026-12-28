# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-object, evaluated UV inventory with exclusive single-tile checks."""
import math
import operator

import numpy as np

import uv_metrics as metrics


def coordinates(mesh, layer):
    a = np.empty(len(mesh.loops)*2, dtype=np.float32)
    mesh.uv_layers[layer].uv.foreach_get('vector', a)
    return a.reshape(-1,2)


def islands(o, layer):
    m=o.data;uv=coordinates(m,layer);parent=list(range(len(m.polygons)));edges={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for f in m.polygons:
        ls=list(f.loop_indices)
        for a,b in zip(ls,ls[1:]+ls[:1]):
            va,vb=m.loops[a].vertex_index,m.loops[b].vertex_index
            pair=(tuple(uv[a]),tuple(uv[b]))
            if va>vb:va,vb=vb,va;pair=pair[::-1]
            edges.setdefault((va,vb),[]).append((f.index,pair))
    cuts=set()
    for key,rows in edges.items():
        if len(rows)==2 and rows[0][1]==rows[1][1]:parent[find(rows[0][0])]=find(rows[1][0])
        elif len(rows)==2:cuts.add(key)
    return [find(f.index) for f in m.polygons],cuts

def world_positions(o,unit):
    """Transform stored mesh coordinates in float64 before world translation.

    mathutils performs the transform in float32 and can collapse real narrow
    bevel triangles far from the origin before NumPy ever receives them.
    """
    local=np.empty(len(o.data.vertices)*3,dtype=np.float32)
    o.data.vertices.foreach_get('co',local)
    matrix=np.asarray(o.matrix_world,dtype=np.float64)
    return (local.reshape(-1,3).astype(np.float64)@matrix[:3,:3].T+matrix[:3,3])*unit


def measurement_input(objects,layer,unit):
    rows=[]
    for o in objects:
        m=o.data;m.calc_loop_triangles();uv=coordinates(m,layer);ids,_=islands(o,layer)
        rows.append({'name':o.name,'positions':world_positions(o,unit),
                     'triangles':np.array([list(t.vertices) for t in m.loop_triangles],dtype=int),
                     'uv':np.array([uv[list(t.loops)] for t in m.loop_triangles]),
                     'islands':np.array([ids[t.polygon_index] for t in m.loop_triangles])})
    return rows


def check(obj, layer_name, resolution):
    """Measure the given mesh (supply an evaluated copy if baking modifiers).

    The report counts triangle pairs, invalid UV triangles and out-of-bounds
    triangle corners. No automatic weld, winding repair, island reuse, or
    padding threshold. Check gap_px and border_px against the bake policy.
    """
    if isinstance(resolution, (int, np.integer)):
        resolution = (resolution, resolution)
    w, h = map(operator.index, resolution)
    if w <= 0 or h <= 0:
        raise ValueError("Expected positive image dimensions")
    result = dict(ok=False, layer=layer_name, resolution=[w, h], overlaps=0,
                  degenerate=0, outside=0, examples=[], complete=False)
    if obj.type != 'MESH' or obj.mode != 'OBJECT':
        return dict(result, reason='object_mode_mesh_required')
    mesh = obj.data
    if not mesh.polygons or layer_name not in mesh.uv_layers:
        return dict(result, reason='empty_mesh_or_missing_layer')

    rows = measurement_input([obj], layer_name, 1.0)
    row = rows[0]
    report = metrics.measure(rows, width=w, height=h)
    overlap = report['overlap']
    uv = row['uv'].astype(np.float64)

    def locate(i):
        i = int(i)
        tri = mesh.loop_triangles[i]
        return dict(triangle=i, face=int(tri.polygon_index), loops=list(tri.loops),
                    uv=[[float(x) if math.isfinite(x) else None for x in corner]
                        for corner in uv[i]])

    examples = result['examples']
    for pair in overlap['examples']:
        examples.append(dict(kind='overlap', area_px2=pair['area_px2'],
                             first=locate(pair['first']['triangle']),
                             second=locate(pair['second']['triangle'])))
    if report['out_of_bounds_corners']:
        outside = ((uv < 0) | (uv > 1)).any(axis=(1, 2))
        examples.extend(dict(kind='outside', **locate(i)) for i in np.flatnonzero(outside)[:8])
    if not report['coverage']['numeric_complete']:
        # Repeat only on bad input to associate the tool's numeric tests with
        # actual Blender faces. Never infer validity from the example sample.
        _, _, g, u, _, j, _ = metrics._measure_chunk(
            row['positions'][row['triangles']], uv * [w, h])
        for kind, mask in [('degenerate', ~u), ('geometry', ~g), ('jacobian', g & u & ~j)]:
            examples.extend(dict(kind=kind, **locate(i)) for i in np.flatnonzero(mask)[:8])
    result.update(
        ok=report['status'] == 'pass', reason=overlap['reason'] or report['gap']['reason'],
        complete=bool(overlap['complete'] and report['gap']['complete']
                      and report['coverage']['numeric_complete']),
        overlaps=overlap['positive_pairs'], overlap_sum_px2=overlap['pairwise_area_px2'],
        degenerate=report['invalid_uv_triangles'], outside=report['out_of_bounds_corners'],
        invalid_geometry=report['invalid_geometry_triangles'],
        nonfinite=report['nonfinite_uv_corners'], negative=report['negative_uv_triangles'],
        triangles=report['total_triangles'], faces=len(mesh.polygons), corners=len(mesh.loops),
        islands=len(report['density']['islands']), gap_px=report['gap']['min_px'],
        border_px=report['boundary_margin_px'], anisotropy_p95=report['anisotropy']['area_p95'])
    return result
