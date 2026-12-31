"""Offline Blender worker. All file promotion belongs to cli.py."""
from pathlib import Path
import sys,json,traceback
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import bpy
from rt_workbench.core import execute,inspect,read
from rt_workbench.geometry import signature
from rt_workbench.contract import check
args=sys.argv[sys.argv.index('--')+1:]
request,destination=map(Path,args)

def inventory(ctx):
    """Give the file agent a bounded list before a workbench exists."""
    meshes = [o for o in ctx.view_layer.objects if o.type == 'MESH']
    meshes.sort(key=lambda o:(o != ctx.active_object, o.name))
    return dict(mesh_count=len(meshes),metres_per_unit=ctx.scene.unit_settings.scale_length,
                meshes=[dict(name=o.name,faces=len(o.data.polygons),vertices=len(o.data.vertices),
                             users=o.data.users,visible=o.visible_get(),modifiers=[m.type for m in o.modifiers][:12],
                             shape_keys=bool(o.data.shape_keys),uv_layers=len(o.data.uv_layers))
                        for o in meshes[:64]])

def suggest_view(obj, indices):
    """An outward view of the patch in world space. Closed bands cancel out."""
    from mathutils import Vector
    matrix = obj.matrix_world.to_3x3()
    normal_matrix = matrix.inverted_safe().transposed()
    faces = obj.data.polygons
    vec = Vector((0., 0., 0.))
    total = 0.
    for i in indices:
        direction = normal_matrix @ faces[i].normal * faces[i].area
        vec += direction
        total += direction.length
    if vec.length <= total * .1:
        vec = normal_matrix @ faces[indices[0]].normal
    if matrix.determinant() < 0:
        vec.negate()
    return list(vec.normalized()) if vec.length > 0 else [0., -1., .2]

def main():
    check(bpy.app.background and not bpy.app.online_access and bpy.app.version==(5,3,0),'需要离线 Blender 5.3.0')
    ctx=bpy.context
    ctx.preferences.filepaths.save_version=0
    ctx.preferences.filepaths.use_auto_save_temporary_files=False
    doc=json.loads(request.read_text(encoding='utf-8'))
    events=[]
    for i,op in enumerate(doc['actions']):
        try:events.append(execute(ctx,op))
        except Exception as e:raise ValueError(f"操作 {i+1} / {op.get('action')}，{e}") from e
    report=inspect(ctx)
    if report['revision'] == 0:
        report.update(inventory(ctx))
    if events and doc['actions'][-1]['action']=='patch_preview':
        result=events[-1]['result']
        result['suggested_view']=suggest_view(ctx.view_layer.objects[report['candidate']],result['selected_faces'])
    if 'stage' in doc:
        check(not report.get('stale'),'请接收手改后另存')
        if 'view' in report:
            v=report['view']
            check(v['source']!=v['candidate'] and v[report['visible']] and
                  v['display']==report['display'],'工作台记录与实际视图不符，请先切回当前版本')
        stage=Path(doc['stage'])
        check(not stage.exists(),'候选文件已存在')
        result=bpy.ops.wm.save_as_mainfile(filepath=str(stage),copy=True,relative_remap=True,compress=True)
        check(result=={'FINISHED'},'无法保存候选副本')
    if 'verify' in doc:check(report==doc['verify'],'重开后的工作状态或网格不一致')
    return dict(ok=True,build=bpy.app.build_hash.decode(),state=report,events=events)
try:payload=main()
except Exception as err:
    traceback.print_exc()
    payload=dict(ok=False,error=str(err))
with destination.open('x',encoding='utf-8') as out:json.dump(payload,out,ensure_ascii=False,allow_nan=False)
