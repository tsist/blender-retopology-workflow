"""One file/part per process. The parent owns naming, cancellation and promotion."""
import bpy,sys,json,os,traceback
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
job,phase=sys.argv[sys.argv.index('--')+1:]
job=Path(job)
request=json.loads((job/'request.json').read_text('utf8'))
ctx=bpy.context

def require(test,msg):
    if not test: raise ValueError(msg)

def progress(name,n):
    tmp=job/'phase.tmp'
    tmp.write_text(json.dumps(dict(phase=phase,stage=name,percent=int(n))),'utf8')
    try:os.replace(tmp,job/'phase.json')
    except PermissionError:pass # Optional UI pulse may be briefly open in another process.

def stamp(ob):
    h=sha256()
    for a,key,width,dt in [(ob.data.vertices,'co',3,'f'),(ob.data.loops,'vertex_index',1,'i'),
                           (ob.data.polygons,'loop_start',1,'i')]:
        arr=np.empty(len(a)*width,dtype=dt)
        a.foreach_get(key,arr)
        h.update(arr)
        del arr
    return h.hexdigest()

def run():
    require(bpy.app.background and bpy.app.version==(5,3,0) and bpy.app.build_hash==b'02f0899d78e3'
        and not bpy.app.online_access and '--disable-autoexec' in sys.argv,'宿主或离线模式不符')
    original=Path(request['source'])
    stage=Path(request['stage'])
    require(Path(bpy.data.filepath).resolve()==(original if phase=='build' else stage),'打开工程与作业不符')
    ctx.preferences.filepaths.save_version=0
    ctx.preferences.filepaths.use_auto_save_temporary_files=False
    spec=request['spec']
    name=spec['object']
    route=spec['route']
    opt=spec.get('options',{})
    dense=route in ('auto','patch')
    ctx.view_layer.update()
    progress('loaded',1)
    if phase=='build':
        obj=ctx.scene.objects.get(name)
        require(obj and obj.type=='MESH','没有找到指定网格 '+name)
        require(not obj.library and not obj.data.library and ctx.mode=='OBJECT','需要本地静态物体')
        if dense:
            require(len(bpy.data.scenes)==1 and len(obj.users_scene)==1 and
                len(ctx.scene.objects)==1 and obj.data.users==1 and not obj.modifiers and
                not obj.data.shape_keys and not obj.animation_data and not obj.constraints and
                not obj.parent and not obj.data.animation_data and not obj.data.materials and
                not obj.data.uv_layers and not ctx.scene.get('rt04_workbench'),'高模路线限独立无外观静态单件')
            require(max(obj.scale)-min(obj.scale)<1e-6 and min(obj.scale)>0,'请先核对正向均匀缩放')
            before=stamp(obj)
            if route=='auto':
                import automatic
                out,data=automatic.build(obj,opt,progress)
            else:
                import dense_patch
                out,data=dense_patch.build(obj,opt,progress)
            require(before==stamp(obj) and out.data!=obj.data,'高模数据发生变化')
            ref=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if not ref.users:bpy.data.meshes.remove(ref)
            out.select_set(True)
            out.hide_render=True
            ctx.view_layer.objects.active=out
            out['rt05_source']=request['hash']
            out['rt05_geometry_only']=True
            record=dict(route=route,source=name,output=out.name,source_stamp=before,
                        output_stamp=stamp(out),faces=len(out.data.polygons),result=data)
        else:
            import parts
            out,record=parts.build(obj,dict(opt,route=route),progress)
        progress('save_candidate',96)
        require(not stage.exists(),'暂存路径已存在')
        require(bpy.ops.wm.save_as_mainfile(filepath=str(stage),copy=True,compress=True,relative_remap=True)=={'FINISHED'},'保存失败')
        return record
    require(phase=='verify','未知阶段')
    r=json.loads((job/'build.json').read_text('utf8'))['result']
    out=ctx.scene.objects.get(r['output'])
    require(out and out.visible_get() and out.select_get() and out==ctx.active_object and out.hide_render,'重开候选显示不符')
    if not dense:
        import parts
        return parts.verify(ctx.scene.objects.get(name),out,r)
    require(out.get('rt05_source')==request['hash'] and stamp(out)==r['output_stamp'],'候选来源或连接不符')
    with bpy.data.libraries.load(str(original),link=False) as (a,b):
        require(name in a.objects,'原密度物体缺失')
        b.objects=[name]
    src=b.objects[0]
    ctx.scene.collection.objects.link(src)
    ctx.view_layer.update()
    require(stamp(src)==r['source_stamp'] and np.allclose(np.array(src.matrix_world),np.array(out.matrix_world),atol=1.e-7,rtol=1.e-6),'原密度或变换不符')
    progress('original_reloaded',5)
    if route=='auto':
        import automatic
        return automatic.verify(src,out,r['result'],progress)
    import dense_patch
    return dense_patch.verify(src,out,r['result'])

try:
    result=run()
    payload=dict(ok=True,result=result,build=bpy.app.build_hash.decode())
    progress('checked',100)
except Exception as exc:
    traceback.print_exc()
    payload=dict(ok=False,error=str(exc)[:800])
with (job/(phase+'.json')).open('x',encoding='utf8') as f:json.dump(payload,f,ensure_ascii=False,allow_nan=False)
