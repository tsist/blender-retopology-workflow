# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent, in-memory L2 geometry and loop check immediately after a rim_fit apply.
Run from an isolated, offline Blender process on the saved file. Never saves the blend.
"""
from pathlib import Path
import json
import sys

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def require(value, message):
    if not value:
        raise ValueError(message)


def read(obj, plain=False):
    work=obj
    if plain:
        # Build the same reference used before applying the operation.
        work=bpy.data.objects.new('Independent plain L2',obj.data.copy())
        ctx.scene.collection.objects.link(work)
        work.matrix_world=obj.matrix_world
        m=work.modifiers.new('Level two','SUBSURF')
        m.levels=m.render_levels=2
    ctx.view_layer.update()
    ev=work.evaluated_get(ctx.evaluated_depsgraph_get())
    mesh=ev.data
    # Only point coordinates and actual triangulation enter the distance test.
    mesh.calc_loop_triangles()
    require(all(f.loop_total==4 for f in mesh.polygons),'Non-quad evaluated surface')
    points=np.empty(len(mesh.vertices)*3,np.float32)
    mesh.vertices.foreach_get('co',points)
    idx=np.empty(len(mesh.loop_triangles)*3,np.int32)
    mesh.loop_triangles.foreach_get('vertices',idx)
    m=np.array(ev.matrix_world)
    xyz=(points.reshape(-1,3)@m[:3,:3].T+m[:3,3])*scale
    if plain:
        data=work.data
        bpy.data.objects.remove(work,do_unlink=True)
        bpy.data.meshes.remove(data)
    return xyz,idx.reshape(-1,3)


def tree(v,t):
    return BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)


def crossings(v,t):
    b=tree(v-v.mean(0),t)
    return sum(1 for i,j in b.overlap(b) if i<j and set(t[i]).isdisjoint(t[j]))


def sampled(a,b):
    v,t=a
    w,g=b
    center=v.mean(0)
    target=tree(w-center,g)
    points=np.concatenate([v,v[t].mean(1)])-center
    return max(target.find_nearest(q)[3] for q in points.tolist())


def displace(ids, delta):
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bm=bmesh.from_edit_mesh(candidate.data)
    bm.verts.ensure_lookup_table()
    offsets=np.linalg.inv(np.array(candidate.matrix_world)[:3,:3])@delta/scale
    for k,i in enumerate(ids):
        v=bm.verts[i]
        u=bm.verts[ids[k-1]]
        require(len(v.link_edges)==4 and bm.edges.get((u,v)) is not None,'Broken or irregular loop')
        v.select_set(True)
        v.co=initial[i]+offsets
    bmesh.update_edit_mesh(candidate.data,loop_triangles=False,destructive=False)
    bpy.ops.object.mode_set(mode='OBJECT')


require(bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv,
        'Use offline background Blender with disabled auto-execution')
ctx=bpy.context
scale=1000*ctx.scene.unit_settings.scale_length
state=json.loads(ctx.scene['rt04_workbench'])
last=state['last']
require(last.get('fit') and last['action']=='patch_apply','Use the freshly applied fitted workbench')
reference=ctx.scene.objects[state['history'][-1]['name']]
candidate=ctx.scene.objects[state['current']['name']]
require(candidate==ctx.active_object and candidate.visible_get() and candidate.data.users==1,
        'Requires the active single-user fitted cage')
require([m.type for m in candidate.modifiers]==['SUBSURF','NODES']
        and all(m.show_render and m.show_viewport for m in candidate.modifiers)
        and candidate.modifiers[0].levels==candidate.modifiers[0].render_levels==2
        and not ctx.scene.render.use_simplify,'The complete L2 stack is required')
require(all(len(candidate.data.polygons[i].vertices)==4 for i in last['patch_faces']),'Control patch not quad')
old,plain,current=read(reference,True),read(candidate,True),read(candidate)
v,t=current
w,g=old
require(v.shape==w.shape and np.array_equal(t,g),'Evaluated connectivity changed')
limit=last['fit']['limit_mm']
bound=float(np.linalg.norm(v-w,axis=1).max())
require(bound<=limit<=.01 and last['option']['max_sample_mm']<=limit,'Outside the original tolerance')
require(not crossings(v,t),'Initial self-intersection')
initial=np.array([v.co[:] for v in candidate.data.vertices])
trials=[]
for ids in last['editable_loops']:
    require(len(set(ids))==len(ids)>=8,'Need a simple ring')
    normal=np.linalg.svd(initial[ids]-initial[ids].mean(0),full_matrices=False)[2][-1]
    direction=np.array(candidate.matrix_world.to_3x3().inverted().transposed())@normal
    direction/=np.linalg.norm(direction)
    direction*=np.sign(direction[np.argmax(abs(direction))])
    displace(ids,direction*.05)
    moved,faces=read(candidate)
    require(moved.shape==v.shape and not crossings(moved,faces),'Edited mesh crossed itself or lost binding')
    lengths=np.linalg.norm(moved-v,axis=1)
    peak=float(lengths.max())
    require(peak>.001,'No real edit response')
    actual=np.array([x.co[:] for x in candidate.data.vertices])
    require(set(np.flatnonzero(np.any(initial!=actual,axis=1)))==set(ids),'Cage edit escaped the selected ring')
    displace(ids,np.zeros(3))
    recovered=read(candidate)
    require(np.array_equal(recovered[0],v) and np.array_equal(recovered[1],t),'Restoration was not exact')
    trials.append(dict(loop=len(ids),step_mm=.05,moved=int(sum(lengths>.001)),peak_mm=peak,
                       restored=True,non_adjacent_crossings=0))
require(trials,'No editable loop')
# Change the hidden reference in this unsaved process to catch any live dependency.
require(reference.data.users==1,'Shared reference data')
reference.data.vertices[0].co.z+=1/scale
reference.data.update()
require(np.array_equal(read(candidate)[0],v),'Live output depends on the old workbench')
print('FIT_CHECK '+json.dumps(dict(file=Path(bpy.data.filepath).name,quads=len(last['patch_faces']),
    outside=last['unchanged'],points=len(v),triangles=len(t),exact_points=int(np.all(w==v,axis=1).sum()),
    raw_sample_mm=last['option']['max_sample_mm'],plain_sample_mm=max(sampled(old,plain),sampled(plain,old)),
    upper_bound_mm=bound,edit_checks=trials,reference_independent=True),allow_nan=False))
