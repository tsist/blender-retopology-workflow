"""Only loaded by a disposable Blender process. Never save to the source path."""
import sys,json,hashlib,math,struct
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.dont_write_bytecode=True
from appearance_guard import appearance,render_path,expression
def need(check,reason):
    if not check:raise ValueError(reason)
def get(name):
    need(type(name)==str and name,'Missing mesh name')
    o=bpy.context.scene.objects.get(name)
    need(o is not None and o.type=='MESH' and o.mode=='OBJECT' and len(o.data.polygons)>0,'Expected named nonempty mesh in object mode')
    need(not o.library and not o.data.library and not o.override_library and o.matrix_world.to_3x3().determinant()>1e-12,'Use local meshes with nonsingular positive transforms')
    return o
def signature(o):
    m=o.data
    def digest(pieces):
        h=hashlib.sha256()
        for part in pieces:h.update(part)
        return h.hexdigest()
    def items(collection,attr,n=1,dtype='<i4'):
        a=np.empty(n*len(collection),dtype=dtype)
        collection.foreach_get(attr,a)
        if a.dtype.kind=='f':need(np.isfinite(a).all(),'Non-finite mesh data')
        return a.tobytes()
    key=m.shape_keys
    keys=key.key_blocks if key else []
    return dict(name=o.name,visible=o.visible_get(),renders=render_path(o),appearance=appearance(o),verts=len(m.vertices),faces=len(m.polygons),
        quadrangles=sum(p.loop_total==4 for p in m.polygons),uvs=[l.name for l in m.uv_layers],keys=len(keys),
        topo=digest([items(m.edges,'vertices',2),items(m.polygons,'loop_total'),items(m.loops,'vertex_index')]),
        assignments=digest([items(m.polygons,'material_index')]+[items(l.uv,'vector',2,'<f4') for l in m.uv_layers]),
        weights=digest([json.dumps([g.name for g in o.vertex_groups]).encode()]+[b''.join(struct.pack('<IIf',v.index,w.group,w.weight) for w in v.groups) for v in m.vertices]),
        masks=digest(json.dumps([(k.name,k.relative_key.name if k.relative_key else '',k.vertex_group) for k in keys]).encode() for _ in [0]),
        expression=digest([json.dumps(expression(o),allow_nan=False).encode()]),
        coords=digest([items(m.vertices,'co',3,'<f4')]),key_coords=digest(items(k.data,'co',3,'<f4') for k in keys))
def check_form(obj):
    m=obj.data;m.calc_loop_triangles()
    tri=[tuple(t.vertices) for t in m.loop_triangles]
    tree=BVHTree.FromPolygons([obj.matrix_world@v.co for v in m.vertices],tri,all_triangles=True)
    return {(a,b) for a,b in tree.overlap(tree) if a<b and set(tri[a]).isdisjoint(tri[b])}
def indices(ids,o):
    if type(ids)==str:
        group=o.vertex_groups.get(ids)
        need(group is not None,'Missing vertex group')
        ids=[v.index for v in o.data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)]
    need(type(ids)==list and ids and all(type(i)==int and 0<=i<len(o.data.vertices) for i in ids) and len(set(ids))==len(ids),'Empty, duplicate or invalid point indices')
    return ids
def point(x):
    need(type(x)==list and len(x)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in x),'Expected finite 3-vector')
    return x
def apply(request):
    action=request['action']
    if action=='inspect':
        if request.get('object'):return dict(mesh=signature(get(request['object'])))
        return dict(meshes=[dict(name=o.name,verts=len(o.data.vertices),visible=o.visible_get(),
            renders=render_path(o),repair_marks=[k for k in ('repair_region','pins') if k in o or o.vertex_groups.get(k)],
            modifiers=[m.type for m in o.modifiers]) for o in bpy.context.scene.objects if o.type=='MESH'])
    import wrap_surface as wrap
    import reflow
    sc=bpy.context.scene
    need(sc.unit_settings.scale_length==1,'Expected one Blender unit per metre')
    allowed={'fit':{'object','material_map','fixed','editable','follow','iterations','smooth','symmetry','align_height','landmarks','normal_cos'},
             'refit':{'object','editable','fixed','iterations'},
             'loft':{'centers','axis','spokes'}}
    need(action in allowed and set(request)<=allowed[action]|{'action','target','max_distance'},'Unknown operation or parameter')
    high=get(request['target'])
    need(not high.modifiers and high.data.shape_keys is None and not high.animation_data and not high.constraints and not high.parent,'Use a static baked target')
    distance=request['max_distance']
    need(type(distance) in (int,float) and math.isfinite(distance) and 0<distance,'Use a positive search radius in metres')
    if action=='loft':
        cs=[point(x) for x in request['centers']]
        n=request['spokes']
        axis=Vector(point(request['axis'])).normalized()
        need(type(n)==int and 2<=len(cs)<=2048 and n*len(cs)<=250000 and all((Vector(b)-Vector(a)).dot(axis)>0 for a,b in zip(cs,cs[1:])),'Sections must advance along the axis')
        loops=reflow.section_loops(high,cs,axis,n,max_distance=distance)
        vs=[p for ring in loops for p in ring]
        fs=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(len(cs)-1) for i in range(n)]
        mesh=bpy.data.meshes.new('Section cage')
        mesh.from_pydata(vs,[],fs);mesh.update()
        need(not mesh.validate() and all(p.area>1e-13 for p in mesh.polygons),'Degenerate loft')
        out=bpy.data.objects.new('Section cage',mesh);sc.collection.objects.link(out)
        for j in range(len(cs)):out.vertex_groups.new(name=f'Ring {j+1:03}').add(list(range(j*n,(j+1)*n)),1,'REPLACE')
        need(not check_form(out),'Section self-intersection')
        details=dict(rings=len(cs),spokes=n,open_ends=True)
    else:
        obj=get(request['object'])
        need(obj!=high and obj.data!=high.data and obj.visible_get() and not obj.hide_render and obj.data.users==1,'Expected distinct visible single-user draft')
        before=signature(obj)
        args={k:request[k] for k in ('iterations','smooth','symmetry','align_height','normal_cos') if k in request}
        for k in ('iterations','smooth'):
            if k in args:need(type(args[k])==int,'Integer iteration count required')
        locks=indices(request['fixed'],obj) if 'fixed' in request else None
        region=indices(request['editable'],obj) if 'editable' in request else None
        if action=='fit':
            table=request['material_map']
            need(isinstance(table,dict) and table and all(k.isdecimal() and str(int(k))==k and type(v)==int and v>=0 for k,v in table.items()),'Expected material slot map')
            need(set(map(int,table))<={p.material_index for p in obj.data.polygons},'Unknown source material slot')
            if 'normal_cos' in args:need(type(args['normal_cos']) in (float,int),'Numeric normal_cos required')
            targets=request.get('follow',[])
            need(type(targets)==list and len(set(targets))==len(targets) and not {obj.name,high.name}.intersection(targets),'Duplicate follower or alias')
            marks=request.get('landmarks',{})
            need(type(marks)==dict and all(k.isdecimal() and str(int(k))==k and int(k)<before['verts'] for k in marks),'Invalid landmark')
            if marks:need(not set(map(int,marks)).intersection(locks or ()) and (region is None or set(map(int,marks))<=set(region)),'Landmark in locked region')
            out=obj
            details=wrap.wrap(obj,high,material_map={int(k):v for k,v in table.items()},fixed=locks,editable=region,
                follow=[get(name) for name in targets],landmarks={int(k):point(v) for k,v in marks.items()} or None,
                apply=True,max_distance=distance,**args)
        else:
            need(region is not None and locks is not None,'List the patch and pinned vertices')
            need(not obj.animation_data and not obj.constraints and not obj.parent,'Use a static unparented patch')
            hits=check_form(obj)
            out,details=reflow.fit_patch(obj,high,region,locks,max_distance=distance,**args)
            need(not (check_form(out)-hits) and details['outside_changed']==0,'Additional contact or outside drift')
            obj.hide_set(True);obj.hide_render=True
        final=signature(out)
        for k in ('verts','faces','topo','keys','weights','masks','assignments','uvs','appearance','expression'):
            need(final[k]==before[k],f'Unexpected change to {k}')
        need(before['coords']!=final['coords'],'No displacement, inspect matching and locks')
    high.hide_set(True);high.hide_render=True
    for o in bpy.context.selected_objects:o.select_set(False)
    out.select_set(True);bpy.context.view_layer.objects.active=out
    bpy.context.view_layer.update()
    s=signature(out)
    need(s['visible'] and s['renders'],'Result not visible')
    return dict(action=action,details=details,mesh=s)
def main():
    d=Path(sys.argv[-1])
    cmd=json.loads((d/'op.json').read_text())
    need(bpy.app.version==(5,3,0) and not bpy.app.online_access,'Requires offline Blender 5.3.0')
    need(bpy.context.mode=='OBJECT','Save a copy in object mode first')
    result=apply(cmd)
    if cmd['action']!='inspect':
        bpy.context.preferences.filepaths.save_version=0
        bpy.context.preferences.filepaths.use_auto_save_temporary_files=False
        need(not any(p.startswith('//') for p in bpy.utils.blend_paths(absolute=False,packed=False)), 'Pack external relative resources in the working copy first')
        bpy.ops.wm.save_as_mainfile(filepath=str(d/'work.blend'),compress=True,relative_remap=False)
    print('RTPERS '+json.dumps(result,ensure_ascii=True,allow_nan=False))
if __name__=='__main__':main()
