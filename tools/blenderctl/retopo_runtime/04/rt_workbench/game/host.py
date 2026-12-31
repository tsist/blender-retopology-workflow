"""Create isolated editable level scenes. The default display is always control resolution."""
from pathlib import Path
import hashlib,json,sys
import bpy
import numpy as np
from ..regrid import native,session,evidence
from ..regrid.source import need
from . import intake,design,glb


def plain(data):
    return json.loads(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()))


def code():
    root=Path(__file__).resolve().parents[1]
    paths=[root/'panel.py',root/'__init__.py',root/'contract.py']
    for family in ('game','regrid'):
        paths+=list((root/family).glob('*.py'))
    paths.extend([root.parents[2]/'retopo_cli.py',root.parents[2]/'registry.json'])
    return {p.relative_to(root.parents[2]).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def create(ctx,label,p,faces,rings,source):
    scene=bpy.data.scenes.new(label)
    ctx.window.scene=scene
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=.001
    scene.unit_settings.length_unit='MILLIMETERS'
    scene.render.use_simplify=False
    if rings:
        ob=native.spawn(ctx,p,faces,rings,source)
    else:
        me=bpy.data.meshes.new(label+' mesh')
        me.from_pydata(p.tolist(),[],faces.tolist())
        me.update()
        ob=bpy.data.objects.new(label,me)
        scene.collection.objects.link(ob)
        if faces.shape[1]==4:
            # Preserve coarse tessellation; do not use custom normals or a shrinkwrap.
            for kind,name,count in [('POINT','crease_vert',len(p)),('EDGE','crease_edge',len(me.edges))]:
                attr=me.attributes.new(name,'FLOAT',kind)
                attr.data.foreach_set('value',np.ones(count,'f'))
            sub=ob.modifiers.new('Catmull-Clark','SUBSURF')
            sub.subdivision_type='CATMULL_CLARK'
            sub.use_creases=True
            sub.show_only_control_edges=True
        ob['rg_source']=source['sha256']
    for mod in ob.modifiers:mod.levels=mod.render_levels=0
    ob.name='RT '+label
    ob.data.name=ob.name+' mesh'
    ob['rg_level']=label
    ob['rg_unit']=source['unit']
    ob.select_set(True)
    ctx.view_layer.objects.active=ob
    ctx.view_layer.update()
    return scene,ob


def frame(ctx):
    from mathutils import Vector
    ob=ctx.active_object
    pts=np.asarray(ob.bound_box)
    if ctx.screen:
        for a in ctx.screen.areas:
            if a.type!='VIEW_3D':continue
            s=a.spaces.active
            s.clip_start=.005
            s.clip_end=max(1000.,float(np.linalg.norm(ob.dimensions))*100)
            s.overlay.show_floor=False
            s.overlay.show_axis_x=s.overlay.show_axis_y=False
            s.region_3d.view_location=pts.mean(0)
            s.region_3d.view_distance=max(.1,float(np.linalg.norm(ob.dimensions))*1.45)
            s.region_3d.view_rotation=Vector((-.22,1.,-.9)).to_track_quat('-Z','Y')


def select(ctx,row):
    scene=bpy.data.scenes.get(row['scene'])
    need(scene is not None,'missing level scene')
    ctx.window.scene=scene
    ctx.view_layer.update()
    ob=ctx.active_object
    session.active(ctx,ob)
    need(not scene.collection.children and not getattr(scene,'compositing_node_group',None),
         'unexpected scene composition')
    need(not scene.sequence_editor and not scene.animation_data,'unexpected scene data')
    return ob


def geometry(ob):
    me=ob.data
    me.calc_loop_triangles()
    p=np.empty(3*len(me.vertices),'f')
    t=np.empty(3*len(me.loop_triangles),'i')
    me.vertices.foreach_get('co',p)
    me.loop_triangles.foreach_get('vertices',t)
    return p.astype(float).reshape(-1,3),t.reshape(-1,3)


def check(ctx,row):
    ob=select(ctx,row)
    ref=row['identity']
    need(ob['rg_level']==row['label'] and ob['rg_source']==ref['facts']['recipe']['input'],'mismatched level')
    evidence.check(ctx,ob,ref['facts']['recipe'],ref)
    return ob


def build(ctx,path,options):
    path=Path(path)
    need(ctx.window is not None and ctx.mode=='OBJECT','object mode required')
    v,f,source=intake.read(path,options['unit'],expected=options['sha256'],stitch=options['stitch'])
    current=ctx.window.scene
    before={sc.session_uid for sc in bpy.data.scenes}
    report=dict(source=source,options=options,code=code(),parameters=design.PARAMETERS,
                build=bpy.app.build_hash.decode(),numpy=np.__version__,levels=[])
    try:
        for label,p,faces,rings,plan in design.generate(v,f,options['study']):
            scene,ob=create(ctx,label,p,faces,rings,source)
            recipe=dict(input=source['sha256'],control=native.geometry(p,faces),
                        rings=evidence.key(rings),options=options,method='lod',level=label,code=evidence.key(report['code']))
            session.active(ctx,ob)
            identity=evidence.capture(ctx,ob,recipe)
            need(identity['stats']['chi']==source['clean']['chi'],'topology changed')
            row=dict(label=label,scene=scene.name,identity=identity,plan=plain(plan))
            if faces.shape[1]==4:
                session.remember(ctx,ob,row,evidence.key(report['code']))
            report['levels'].append(row)
        need(code()==report['code'] and hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256'],'source or code changed')
        check(ctx,report['levels'][0])
        frame(ctx)
        return plain(report)
    except Exception:
        ctx.window.scene=current
        for sc in list(bpy.data.scenes):
            if sc.session_uid not in before:
                for ob in list(sc.objects):
                    if ob.type=='MESH' and len(ob.users_scene)==1:native.dispose(ob)
                bpy.data.scenes.remove(sc)
        raise


def metadata(row):
    rec=row['identity']['facts']['recipe']
    return dict(source=rec['input'],options=rec['options'],level=row['label'],identity=row['identity']['id'],
                code=rec['code'],candidate=True,experimental=row['label'].startswith('Study'))


def export(ctx,report,dest):
    for row in report['levels']:
        p,t=geometry(check(ctx,row))
        data=glb.encode(p,t,metadata(row))
        row['export']=glb.inspect(data,p,t,metadata(row))
        with (dest/(row['label']+'.glb')).open('xb') as out:out.write(data)
    check(ctx,report['levels'][0])
