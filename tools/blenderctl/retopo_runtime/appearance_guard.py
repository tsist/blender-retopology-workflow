"""Guards for active-layer membership, bound image files and authored mesh colors."""
import hashlib,json
from pathlib import Path
import bpy,numpy as np

def expression(obj):
    """One definition for viewport previews, saved candidates and hand-off comparisons."""
    key=obj.data.shape_keys
    if not key:return None
    return (key.use_relative,key.eval_time,obj.show_only_shape_key,obj.use_shape_key_edit_mode,
            obj.active_shape_key_index if obj.show_only_shape_key else None,
            tuple((b.name,b.relative_key.name if b.relative_key else '',b.vertex_group,
                   b.mute,b.value,b.slider_min,b.slider_max,b.interpolation,b.frame)
                  for b in key.key_blocks))

def render_path(obj):
    def branch(l):
        if l.exclude or l.collection.hide_render or l.holdout or l.indirect_only:return False
        if obj.name in l.collection.objects:return True
        return any(branch(child) for child in l.children)
    view=bpy.context.view_layer
    return bool(view.use and not obj.hide_render and obj.visible_camera and not obj.is_holdout and
                not obj.is_shadow_catcher and branch(view.layer_collection))

def appearance(obj):
    m=obj.data
    h=hashlib.sha256()
    visited=set()
    def add(record):
        h.update(json.dumps(record,separators=(',',':'),allow_nan=False).encode())
    def nodes(tree):
        if not tree or tree in visited:return
        visited.add(tree)
        for n in tree.nodes:
            if n.type=='GROUP':nodes(n.node_tree)
            im=getattr(n,'image',None)
            if not im:continue
            packed=bool(im.packed_file or im.packed_files)
            if not packed and im.source in ('FILE','MOVIE','SEQUENCE','TILED'):
                if im.source in ('SEQUENCE','TILED'):
                    raise ValueError('Check and pack all frames or tiles before fitting: '+im.name)
                path=Path(bpy.path.abspath(im.filepath,library=im.library))
                if not path.is_file():raise ValueError('Missing image: '+im.name)
            add([n.name,im.name_full,im.source,im.colorspace_settings.name,packed,im.filepath])
    for s in obj.material_slots:
        mat=s.material
        add([s.link,mat.name_full if mat else None])
        if mat:nodes(mat.node_tree)
    add([m.uv_layers.active_index,m.color_attributes.active_color_name,m.color_attributes.default_color_name])
    for uv in m.uv_layers:add([uv.name,uv.active_render])
    for c in m.color_attributes:
        add([c.name,c.domain,c.data_type,len(c.data)])
        a=np.empty(len(c.data)*4,dtype=np.float32)
        c.data.foreach_get('color',a)
        if not np.isfinite(a).all():raise ValueError('Invalid color attribute')
        h.update(a.tobytes())
    return h.hexdigest()
