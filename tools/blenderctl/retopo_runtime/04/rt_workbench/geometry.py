"""Adapters to 01, 02, 03. Rebuild on isolated meshes only."""
import sys, json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from contextlib import contextmanager
import bpy,bmesh
from .contract import KINDS,check
root=Path(__file__).resolve().parents[2]
dirs=[str(root/k) for k in ('01','02','03')]
for keyname,d in zip(('retopology','candidates','lathe'),dirs):
    if keyname in sys.modules:
        check(Path(sys.modules[keyname].__file__).resolve().is_relative_to(d),'已加载同名模块，请在独立工作台启动')
sys.path[:0]=[d for d in dirs if d not in sys.path]
from retopology import plan,mesh_digest
from retopology.regions import DERIVED
from candidates import Request,build,key,_merge
from lathe import rebuild

def blank():
    return {k:[] for k in KINDS}

def packed(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)

def sha(value):
    return sha256(packed(value).encode()).hexdigest()

def topology(mesh):
    h=sha256()
    h.update(str(len(mesh.vertices)).encode())
    for items in (mesh.edges,mesh.polygons):
        for q in items:h.update(str(tuple(q.vertices)).encode())
    return h.hexdigest()

def fitted(obj):
    return (len(obj.modifiers)==2 and obj.modifiers[0].type=='SUBSURF'
            and obj.modifiers[1].type=='NODES' and obj.modifiers[1].node_group is not None
            and 'rt04_l2_fit' in obj.modifiers[1].node_group)

def ensure_static(ctx,obj):
    check(obj is not None and obj.type=='MESH' and len(obj.data.polygons)>0,'请指定有面的网格')
    check(ctx.view_layer.objects.get(obj.name)==obj and len(obj.users_scene)==1 and
          not obj.library and not obj.data.library and not obj.override_library,'请使用本场景且当前图层可用的本地网格')
    check(not (obj.parent or obj.constraints or obj.animation_data or obj.data.animation_data or obj.data.shape_keys),
          '请先准备不带动画、父级、约束和形态键的静态网格')
    check(not obj.modifiers or (len(obj.modifiers)==1 and obj.modifiers[0].type=='SUBSURF') or fitted(obj),
          '请使用静态网格或仅有表面细分的控制笼')
    check(obj.matrix_world.to_3x3().determinant()>1e-12,'请先核对正向变换')
    check(not obj.hide_viewport,'请先解除物体视口禁用')

def signature(obj):
    class Snapshot:
        mode='OBJECT'
        def __getattr__(self,name):return getattr(obj,name)
    if obj.mode=='EDIT':obj.update_from_editmode()
    params=[(m.levels,m.render_levels,m.subdivision_type,m.show_viewport,m.show_render,m.use_creases,
             m.boundary_smooth,m.uv_smooth,m.quality) for m in obj.modifiers if m.type=='SUBSURF']
    if fitted(obj):
        from .surface_fit import fingerprint
        params.append(fingerprint(Snapshot() if obj.mode=='EDIT' else obj))
    return sha([mesh_digest(Snapshot() if obj.mode=='EDIT' else obj),params])

def dispose(obj):
    mesh=obj.data
    group=obj.modifiers[1].node_group if fitted(obj) else None
    bpy.data.objects.remove(obj,do_unlink=True)
    if group and not group.users:
        tables=[n.inputs['Object'].default_value for n in group.nodes if n.type=='OBJECT_INFO']
        bpy.data.node_groups.remove(group)
        for table in tables:
            if table and not table.users and table.get('rt04_l2_data'):dispose(table)
    if not mesh.users:bpy.data.meshes.remove(mesh)

def clone(ctx,src,label):
    obj=src.copy()
    obj.data=src.data.copy()
    obj.name=label
    obj.data.name=obj.name+' Mesh'
    for tag in ('rt_candidate','rt_request','rt_at_build','rt_status','rt04_id'):
        if tag in obj:del obj[tag]
    obj.hide_render=True
    ctx.scene.collection.objects.link(obj)
    ctx.view_layer.update()
    obj.hide_set(True)
    return obj

@contextmanager
def raw(ctx,src):
    check(not src.modifiers,'仅有表面细分的控制笼请用环件改型，普通生成和返修需要静态网格')
    raw_obj=src
    if any(src.data.attributes.get(k) for k in DERIVED):
        raw_obj=clone(ctx,src,'RT inspection')
    try:
        if raw_obj!=src:
            for k in DERIVED:
                a=raw_obj.data.attributes.get(k)
                if a:raw_obj.data.attributes.remove(a)
        p=plan(raw_obj)
        p.executable(raw_obj)
        yield raw_obj,p
    finally:
        if raw_obj!=src:dispose(raw_obj)

def edge_map(src,out,marks,allow_split=False):
    result=blank()
    edges={key(*e.vertices):e.index for e in out.edges}
    links=defaultdict(set)
    if allow_split:
        for a,b in edges:
            links[a].add(b);links[b].add(a)
    for kind in ('guide','locked','dense'):
        for i in marks[kind]:
            a,b=key(*src.edges[i].vertices)
            if (a,b) in edges:result[kind].append(edges[a,b]);continue
            candidates=[j for j in links[a]&links[b] if j>=len(src.vertices) and
                        (out.vertices[j].co-(src.vertices[a].co+src.vertices[b].co)*.5).length<1.e-8]
            check(allow_split and kind!='locked' and len(candidates)==1,f'不能映射约束边 {i}')
            j,=candidates
            result[kind].extend([edges[key(a,j)],edges[key(j,b)]])
    for kind in result:result[kind]=sorted(set(result[kind]))
    return result

def generate(ctx,item,marks,req):
    check(not marks['bad'],'有待返修的标记，请先局部返修或清除坏区')
    policy=req.get('policy','guided')
    check(policy=='guided' or not (marks['guide'] or marks['dense']),'主线和加密需要引导模式')
    with raw(ctx,item) as (src,p):
        r=Request(p.version,p.config,policy,guides=tuple(marks['guide']),dense=tuple(marks['dense']),
            lock_edges=tuple(marks['locked']),preserve=tuple(marks['protect']),
            mm_per_unit=1000.*ctx.scene.unit_settings.scale_length)
        obj,report=build(src,p,r,name='RT Draft')
    try:
        result=edge_map(item.data,obj.data,marks,True)
        result['dense']=[]
        result['protect']=[i for i,e in enumerate(obj.data.attributes['rt_protected'].data) if e.value]
        check(len(result['protect'])==len(marks['protect']),'保护面映射不完整')
        return obj,result,dict(faces=report['faces'],quads=report['quads'],lost=len(report['lost_edges']),
             alerts=report['quality']['alerts'],split=report['split_edges'],issues=report['issues'],
             data_scope='geometry only',summary='已建几何草稿，原外观数据留在上版')
    except Exception:
        dispose(obj);raise

def cycle(face):
    q=tuple(face.vertices);i=q.index(min(q))
    return q[i:]+q[:i]

def repair(ctx,item,marks,req):
    bad=set(marks['bad'])
    check(bad and not bad.intersection(marks['protect']),'请标记可修改的坏区，避开保护面')
    m=item.data
    check(len(m.polygons)<=250000,'超出单件规划规模')
    with raw(ctx,item) as (src,p):
        recipe=Request(p.version,p.config,'guided',guides=tuple(marks['guide']+marks['dense']),
                       lock_edges=tuple(marks['locked']),preserve=tuple(set(range(len(p.zones)))-bad))
        cells,_,_=_merge(src.data,p,recipe,[src.matrix_world@v.co for v in src.data.vertices],lambda:None)
    pairs=[ids for q,ids in cells if len(ids)==2]
    check(pairs,'标记区没有可安全配对的相邻三角面，请检查锐边、主线与范围')
    used={i for pair in pairs for i in pair}
    check(used<=bad,'返修越界')
    obj=clone(ctx,item,'RT Repair')
    bm=bmesh.new()
    try:
        target=obj.data
        bm.from_mesh(target);bm.faces.ensure_lookup_table()
        cuts=[]
        for a,b in pairs:
            common=set(bm.faces[a].edges)&set(bm.faces[b].edges)
            check(len(common)==1,'无法唯一确定接缝')
            cuts.extend(common)
        bmesh.ops.dissolve_edges(bm,edges=cuts,use_verts=False,use_face_split=False)
        bm.to_mesh(target);target.update()
        check(not target.validate() and len(target.polygons)==len(cells),'局部面数或连接异常')
        check(len(target.vertices)==len(m.vertices) and all(a.co==b.co for a,b in zip(target.vertices,m.vertices)),
              '返修改变原顶点')
        lookup={cycle(f):f for f in target.polygons}
        check(len(lookup)==len(cells),'输出含重复面')
        for q,ids in cells:
            k=q.index(min(q))
            check(q[k:]+q[:k] in lookup,'接缝绕向或连接变化')
        result=edge_map(m,target,marks)
        for k in ('bad','protect'):
            result[k]=sorted(lookup[cycle(m.polygons[i])].index for i in marks[k] if i not in used)
        for f in m.polygons:
            if f.index in used:continue
            other=lookup[cycle(f)]
            check(other.use_smooth==f.use_smooth and other.material_index==f.material_index,'非返修区材质或平滑变化')
            for layer in m.uv_layers:
                a={m.loops[j].vertex_index:tuple(layer.uv[j].vector) for j in f.loop_indices}
                b={target.loops[j].vertex_index:tuple(target.uv_layers[layer.name].uv[j].vector) for j in other.loop_indices}
                check(a==b,'非返修区 UV 变化')
        # Old review labels refer to the previous face indices, never assert they still describe the new mesh.
        obj['rt04_review']='重算前请重新评估。旧面属性只可作来源参考。'
        return obj,result,dict(pairs=len(pairs),unchanged=len(m.polygons)-len(used),remaining=len(result['bad']),
             summary=f"已合并 {len(pairs)} 对三角面，剩余 {len(result['bad'])} 张待修")
    except Exception:
        dispose(obj);raise
    finally:bm.free()

def ring(ctx,item,marks,req):
    check(not fitted(item),'二级保形需要原连接，请先退回未绑定的控制笼')
    check(not any(marks.values()),'整环换段涉及全部面带，不能跳过局部约束。请将约束移至独立区域或清除后再试')
    m=item.data
    scale=item.matrix_world.to_scale()
    check(max(scale)-min(scale)<1e-6*max(scale) and min(scale)>0,'外径换算需要均匀正缩放')
    n=req['segments']
    delta=req.get('diameter_mm',0.)/(2000*ctx.scene.unit_settings.scale_length*scale.x)
    data=rebuild([tuple(v.co) for v in m.vertices],[tuple(f.vertices) for f in m.polygons],{0:n},delta)
    mesh=bpy.data.meshes.new('RT Ring Mesh')
    obj=bpy.data.objects.new('RT Ring '+str(n),mesh)
    try:
        mesh.from_pydata(data['vertices'],[],data['faces']);mesh.update()
        check(not mesh.validate(),'环线几何无效')
        obj.matrix_world=item.matrix_world.copy()
        ctx.scene.collection.objects.link(obj);ctx.view_layer.update()
        obj.hide_set(True);obj.hide_render=True
        for j,ids in enumerate(data['rings']):
            group=obj.vertex_groups.new(name='Ring %02d'%j+(' · 外径' if j in data['preview']['outer_rings'] else ''))
            group.add(ids,1,'REPLACE')
        crease=mesh.attributes.new('crease_edge','FLOAT','EDGE')
        for e in mesh.edges:
            if e.vertices[0]//n==e.vertices[1]//n:crease.data[e.index].value=1.
        for e in mesh.edges:
            if e.vertices[0]//n==e.vertices[1]//n:e.use_edge_sharp=True
        for f in mesh.polygons:f.use_smooth=True
        mod=obj.modifiers.new('二级细分','SUBSURF')
        mod.levels=mod.render_levels=2
        mod.show_only_control_edges=True
        obj['rt04_segments']=n
        return obj,blank(),dict(segments=n,bands=data['preview']['affected_bands'],faces=len(mesh.polygons),
            diameter_mm=req.get('diameter_mm',0.),summary=f'已建 {n} 段前环，需复查配合净空')
    except Exception:
        dispose(obj);raise
