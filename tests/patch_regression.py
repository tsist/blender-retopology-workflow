# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender background regression, independent of private models and saved files."""
import math
from pathlib import Path
import sys
import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/blenderctl/retopo_runtime/04'))
from rt_workbench import core

ctx = bpy.context
assert __debug__ and bpy.app.background and not bpy.app.online_access
assert '--disable-autoexec' in sys.argv and '--factory-startup' in sys.argv and not bpy.data.filepath


def run(action, **params):
    return core.execute(ctx, dict(action=action, **params))


def start(name, coords, faces, islands=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], faces)
    if islands:
        layer = mesh.uv_layers.new(name='Split')
        for face in mesh.polygons:
            for k, li in enumerate(face.loop_indices):
                layer.uv[li].vector = (face.index*2 + int(k == 1), int(k == 2))
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    ctx.scene.collection.objects.link(obj)
    ctx.view_layer.update()
    run('start',object=obj.name)


def reject(message, action='patch_preview', **params):
    state = core.inspect(ctx)
    total = len(bpy.data.objects), len(bpy.data.meshes)
    try:
        run(action, **params)
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(message)
    assert core.inspect(ctx) == state and total == (len(bpy.data.objects), len(bpy.data.meshes))


def fan(name):
    corners = [(0,0),(36,0),(36,24),(0,24)]
    outline = []
    for a,b,n in zip(corners,corners[1:]+corners[:1],(6,6,8,6)):
        for i in range(n):
            outline.append(tuple((x+(y-x)*i/n)/1000 for x,y in zip(a,b)) + (0.,))
    start(name, outline+[(.018,.012,0)], [(i,(i+1)%26,26) for i in range(26)])


def transitions():
    fan('Fan')
    params = dict(faces=list(range(26)), rows=6, limit=5)
    before = core.inspect(ctx)
    plain = run('patch_preview',**params)['result']
    assert len(plain['options']) == 5 and plain['options'][0]['offset'] == 2
    assert len(plain['options'][0]['pole_points_m']) == 2
    params.update(avoid_points=plain['options'][0]['pole_points_m'], clearance_mm=3.)
    p = run('patch_preview',**params)['result']
    assert core.inspect(ctx) == before and p == run('patch_preview',**params)['result']
    assert [o['near_poles'] for o in p['options']] == [0,0,0,0,2]
    assert all(o['quads'] == 43 for o in p['options'])
    assert p['options'][0]['min_clearance_mm'] > 4.49
    reject('固定侧边',**dict(params,rows=5))
    reject('奇数',faces=list(range(25)))
    reject('预览已过期','patch_apply',token=plain['token'],choice=0,**params)
    result = run('patch_apply',token=p['token'],choice=2,**params)['result']
    assert result['option'] == p['options'][2] and len(result['pole_vertices']) == 2
    assert all(f.loop_total==4 for f in ctx.active_object.data.polygons)
    run('back')
    assert core.inspect(ctx)['geometry'] == before['geometry']
    fan('Other')
    reject('预览已过期','patch_apply',token=p['token'],choice=2,**params)


def barriers():
    for twist in (0.,.28):
        verts = [(.03*math.cos(i*math.tau/16+z*twist),.03*math.sin(i*math.tau/16+z*twist),.02*z)
                 for z in (0,1) for i in range(16)]
        faces = [(i,(i+1)%16,(i+1)%16+16,i+16) for i in range(16)]
        if not twist:
            faces = [tri for a,b,c,d in faces for tri in ((a,b,c),(a,c,d))]
        start('Band', verts, faces, islands=not twist)
        reject('双向采样偏差' if twist else 'UV 断点',faces=list(range(len(faces))),rows=4)


def contour_tests():
    # An oblique circular shoulder with different segment counts. No model names
    # or world-axis assumptions should enter the reconstruction.
    n, m = 28, 20
    def loop(n,r,h):
        return [(r*math.cos(a),r*math.sin(a),h) for a in (math.tau*k/n for k in range(n))]
    verts = loop(n,.020,0.) + loop(n,.018,.003) + loop(m,.009,.003)
    fs = [(i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n)]
    i=j=0
    while i<n or j<m:
        if (i+1)*m <= (j+1)*n:
            fs.append((n+i%n,n+(i+1)%n,2*n+j%m))
            i+=1
        else:
            fs.append((n+i%n,2*n+(j+1)%m,2*n+j%m))
            j+=1
    from mathutils import Euler
    rot=Euler((.42,.61,-.17)).to_matrix()
    from mathutils import Vector
    start('Test shoulder',[tuple(rot@Vector(v)) for v in verts],fs)
    args=dict(mode='rim',seed_face=n,rows=5)
    p=run('patch_preview',**args)['result']
    assert p['rim_segments']==[n,n,m] and p['selected']==len(fs)
    assert {o['bevel_rows'] for o in p['options']}=={1,2,3}
    assert max(o['max_sample_mm'] for o in p['options']) < .01
    reject('0.01',**args,max_error_mm=.02)
    reject('5 至 64',**dict(args,rows=4))
    before=core.inspect(ctx)
    run('patch_apply',**args,token=p['token'],choice=0)
    assert all(f.loop_total==4 for f in ctx.active_object.data.polygons)
    run('back')
    assert before['geometry']==core.inspect(ctx)['geometry']
    # Preview is cage-only. The fitted operation must check the actual live
    # result, reject stale inputs and keep the old cage available for undo.
    fitted=dict(args,mode='rim_fit')
    reject('0.01',**fitted,max_error_mm=.011)
    reject('过期','patch_apply',**fitted,token=p['token'],choice=0)
    preview=run('patch_preview',**fitted)['result']
    assert preview['editable_loop_sizes']==[n,n] and preview['fit_limit_mm']==.01
    out=run('patch_apply',**fitted,token=preview['token'],choice=0)['result']
    obj=ctx.active_object
    assert out['fit']['bound_mm']<=.01 and len(out['editable_loops'])==2
    from rt_workbench.surface_fit import evaluated, positions
    import numpy as np
    original=positions(evaluated(ctx,obj))
    cage=positions(obj.data)
    ctx.scene.render.use_simplify=True
    assert core.inspect(ctx)['stale']
    ctx.scene.render.use_simplify=False
    assert not core.inspect(ctx)['stale']
    obj.modifiers[0].levels=1
    assert core.inspect(ctx)['stale']
    reject('移点','adopt')
    obj.modifiers[0].levels=2
    obj.data.materials.append(bpy.data.materials.new('User material'))
    reject('移点','adopt')
    obj.data.materials.clear()
    assert not core.inspect(ctx)['stale']
    ring=out['editable_loops'][0]
    for i in ring:obj.data.vertices[i].co.z+=.00005
    obj.data.update()
    moved=positions(evaluated(ctx,obj))
    assert core.inspect(ctx)['stale'] and np.max(np.abs(original-moved))>.00001
    for i in ring:obj.data.vertices[i].co.z-=.00005
    obj.data.update()
    assert np.max(np.abs(original-positions(evaluated(ctx,obj))))<.000001
    # Start the second edit from the exact base, including float bit pattern.
    for i,x in enumerate(cage):obj.data.vertices[i].co=x
    obj.data.update()
    assert not core.inspect(ctx)['stale']
    run('back')
    assert core.inspect(ctx)['geometry']==before['geometry']
    print('PASS: live L2 fit, undo, edit response and stale stack / material / simplify checks')
    run('mark',kind='protect',ids=[0])
    reject('保护面',**args)

    # Rotate the first corner of alternate quads. Their implicit triangulations
    # now alternate even though the rim order and the two main loops do not.
    n=17
    coords=[(.011*math.cos(k*math.tau/n+z*.09),.011*math.sin(k*math.tau/n+z*.09),.004*z)
            for z in (0,1) for k in range(n)]
    faces=[(k,(k+1)%n,n+(k+1)%n,n+k) for k in range(n)]
    start('Twisted',coords,[q[1:]+q[:1] if k%2 else q for k,q in enumerate(faces)],islands=True)
    case=dict(mode='faceted',faces=list(range(n)))
    reject('三排',**case,rows=2)
    reject('0.01',**case,max_error_mm=.05)
    pre=run('patch_preview',**case)['result']
    assert pre['editable_loop_sizes']==[3*n,3*n]
    result=run('patch_apply',**case,token=pre['token'],choice=0)['result']
    assert len(result['patch_faces'])==11*n
    assert len(set().union(*result['editable_loops']))==6*n
    assert result['option']['max_sample_mm']<.01
    assert len(ctx.active_object.data.uv_layers)==1
    run('back')
    print('PASS: oblique shoulder, hard budget, protected faces, alternating diagonals and complete loops')


transitions()
barriers()
contour_tests()
print('PASS: layout, clearance, replay, undo, fixed rims, isolated UVs and drift')
