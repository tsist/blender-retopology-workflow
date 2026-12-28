"""Blender 5.3 retopology research core. No automatic deployment or registration."""
import json
import bpy
from dataclasses import replace
from .regions import plan,mesh_digest,require,Conflict,ZONE,PART,LOCK,SCHEMA,read_field

META="rt_candidate"
VIEW="rt_reference_only"
def classify_input(context,ob):
    """Return a non-destructive route, including wire controls in rigged assemblies."""
    require(ob and context.scene.objects.get(ob.name)==ob,"outside scene")
    if ob.type!="MESH":return "preserve_non_mesh"
    if not ob.data.polygons:
        return "preserve_wire" if ob.data.edges else "preserve_points"
    if context.view_layer.objects.get(ob.name)!=ob:return "preserve_excluded"
    try:_static(context,ob)
    except Conflict:return "evaluated_reference"
    return "raw_mesh"

def _static(context,source):
    require(source and source.type=="MESH" and source.mode=="OBJECT","missing or non-static source")
    require(context.scene.objects.get(source.name)==source and context.view_layer.objects.get(source.name)==source,
            "source outside active context")
    require(not source.library and not source.data.library and not source.override_library,"linked mesh")
    require(VIEW not in source,"evaluated reference cannot become an edit candidate")
    require(not source.modifiers and not source.data.shape_keys and not source.animation_data and
            not source.data.animation_data and not source.constraints and not source.parent,
            "requires a static raw mesh; preserve rigged or evaluated input separately")

def reference(context,source):
    """Read the actual deformed surface as a separate fully protected reference.

    Never remove a modifier, rig or key from the original to make a raw edit possible.
    """
    require(source and source.type=="MESH" and source.mode=="OBJECT" and
            context.view_layer.objects.get(source.name)==source,"invalid reference")
    require(META not in source and VIEW not in source,"cannot nest a draft")
    context.view_layer.update()
    deps=context.evaluated_depsgraph_get()
    evaluated=source.evaluated_get(deps)
    mesh=bpy.data.meshes.new_from_object(evaluated,preserve_all_data_layers=True,depsgraph=deps)
    obj=None
    try:
        obj=bpy.data.objects.new(source.name+".Reference",mesh)
        obj.matrix_world=evaluated.matrix_world.copy()
        obj.hide_render=True
        context.scene.collection.objects.link(obj)
        context.view_layer.update()
        obj.hide_set(True)
        require(not any(mesh.attributes.get(k) for k in (PART,LOCK,ZONE)),"reserved reference attributes")
        p=plan(obj)
        lock=mesh.attributes.new(LOCK,'BOOLEAN','FACE')
        lock.data.foreach_set("value",[True]*len(mesh.polygons))
        mesh.update()
        obj[VIEW]=json.dumps(dict(schema=SCHEMA,source=source.name,frame=context.scene.frame_current,
                                  snapshot=mesh_digest(obj)),ensure_ascii=False)
        return obj,replace(p,locked=(True,)*len(p.zones),version=mesh_digest(obj),
                           warnings=p.warnings+("evaluated reference only",))
    except Exception:
        if obj is not None:bpy.data.objects.remove(obj,do_unlink=True)
        if mesh is not None and not mesh.users:bpy.data.meshes.remove(mesh)
        raise

def stage(context,source,proposal,cancel=None):
    """Create an independent hidden candidate. The source is never hidden or edited."""
    _static(context,source)
    proposal.executable(source)
    def check():
        if cancel is not None and cancel():raise InterruptedError("cancelled")
    check()
    obj=None;m=None
    try:
        m=source.data.copy()
        obj=source.copy()
        obj.data=m
        obj.name=source.name+".Retopo"
        m.name=obj.name+".Mesh"
        obj.hide_render=True
        for name,kind,items in [(ZONE,'INT',proposal.zones),(PART,'INT',proposal.components),(LOCK,'BOOLEAN',proposal.locked)]:
            check()
            attr=m.attributes.new(name,kind,"FACE")
            require(attr.name==name,"attribute name conflict")
            attr.data.foreach_set("value",items)
        m.update()
        check()
        proposal.validate(source)
        context.scene.collection.objects.link(obj)
        context.view_layer.update()
        obj.hide_set(True)
        obj[META]=json.dumps(dict(schema=SCHEMA,scene=context.scene.name,layer=context.view_layer.name,
            source=source.name,version=proposal.version,config=proposal.config,fields=proposal.fields,
            snapshot=mesh_digest(obj,proposal.fields)),ensure_ascii=False)
        check()
        return obj
    except Exception:
        if obj is not None:bpy.data.objects.remove(obj,do_unlink=True)
        if m is not None and not m.users:bpy.data.meshes.remove(m)
        raise

def resume(context,obj):
    require(META in obj and not obj.library,"not a candidate")
    state=json.loads(obj[META])
    require(state["schema"]==SCHEMA and context.scene.name==state["scene"] and context.view_layer.name==state["layer"],
            "different scene or view layer")
    require(context.view_layer.objects.get(obj.name)==obj and obj.data.users==1 and len(obj.users_scene)==1,
            "candidate has moved or is shared")
    source=context.view_layer.objects.get(state["source"])
    _static(context,source)
    _static(context,obj)
    require(source and mesh_digest(source,state["fields"])==state["version"],"source changed")
    require(mesh_digest(obj,state["fields"])==state["snapshot"],"candidate changed; keep manual edit")
    active=plan(source,*state["config"])
    for name,kind,values in ((PART,"INT",active.components),(ZONE,"INT",active.zones),(LOCK,"BOOLEAN",active.locked)):
        require(read_field(obj.data.attributes[name],"FACE",kind)==values,"partition no longer matches")
    return source,active

def withdraw(context,obj):
    """Revert this isolated draft only. Preserve all changed, shared or foreign drafts."""
    source,_=resume(context,obj)
    require(len(obj.users_collection)==1 and obj.users_collection[0]==context.scene.collection and
            obj.users==1 and not obj.children and not obj.modifiers and not obj.animation_data and
            not obj.data.shape_keys and not obj.constraints and not obj.parent,
            "candidate now has extra users or dependencies")
    # Keep any external data and user-added metadata. Revert by hiding, not deleting.
    obj.hide_set(True)
    obj.hide_render=True
    return source
