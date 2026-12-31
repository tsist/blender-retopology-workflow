"""Recompute object identity from live data, independent of ID properties or reported counts."""
import hashlib
import json
import bpy
from .source import need, shell, reduced


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def capture(ctx, ob, recipe):
    ctx.view_layer.update()
    need(ob is not None and ctx.view_layer.objects.get(ob.name)==ob and ob.type=='MESH' and ob.mode=='OBJECT',
         'missing or inactive object')
    need(not ctx.scene.render.use_simplify,'simplification changes evaluation')
    m = ob.data
    need(m.users==1 and not m.shape_keys and not ob.parent and not ob.constraints and
         not ob.animation_data and not m.animation_data and not m.has_custom_normals and not m.materials,
         'shared mesh, custom normals or unsupported dependencies')
    need(not ob.hide_render and ob.visible_get() and not any(any(p.hide for p in seq)
         for seq in (m.vertices,m.edges,m.polygons)), 'hidden geometry')
    unit = ctx.scene.unit_settings
    points = [tuple(v.co) for v in m.vertices]
    faces = [tuple(p.vertices) for p in m.polygons]
    stats = shell(points,faces)
    m.calc_loop_triangles()
    need(len(m.loop_triangles)==stats['T'] and len(m.edges)==stats['E'], 'loose edges or tessellation mismatch')
    groups = [[g.name,g.lock_weight] for g in ob.vertex_groups]
    weights = [[(g.group,g.weight) for g in v.groups] for v in m.vertices]
    attributes = {}
    for attr in m.attributes:
        if attr.name in ('position','.edge_verts','.corner_vert','.corner_edge') or attr.name.startswith('.select_'):
            continue
        need(attr.data_type in {'FLOAT','INT','BOOLEAN','INT8'},'unsupported attributes')
        attributes[attr.name] = [attr.domain, attr.data_type,[d.value for d in attr.data]]
    mods = []
    for mod in ob.modifiers:
        need(mod.type=='SUBSURF','unsupported modifier')
        mods.append([getattr(mod,k) for k in ('type','subdivision_type','levels','render_levels','quality',
                    'use_creases','use_limit_surface','show_viewport','show_render','show_in_editmode',
                    'show_on_cage','boundary_smooth','uv_smooth')])
    facts = dict(recipe=recipe,object=ob.name,mesh=m.name,unit=[unit.system,unit.scale_length,unit.length_unit],
                 matrix=[tuple(row) for row in ob.matrix_world],vertices=key(points),edges=key([tuple(e.vertices) for e in m.edges]),
                 polygons=key(faces),triangles=key([tuple(t.vertices) for t in m.loop_triangles]),
                 marks=key([groups,weights]),properties=key({k:ob[k] for k in ob.keys() if k.startswith('rg_')}),
                 attributes=key(attributes),modifiers=mods)
    return dict(id=key(facts),facts=facts,stats=stats)


def check(ctx,ob,recipe,reference):
    actual = capture(ctx,ob,recipe)
    need(key(actual)==key(reference),'reference and live object differ')
    return actual



def plans(v,f):
    from .features import sections
    return [dict(level=k,**row) for row in sections(v,f) for k in (0,1,2)]


def record(identity,plan,samples,radius_error,diameter_error):
    need(type(samples)==int and samples>0,'missing measurements')
    limit=.08 if plan['level']==1 else .01
    need(0 <= radius_error <= limit and 0 <= diameter_error <= limit, 'section out of tolerance')
    values=dict(id=identity,plan=plan,samples=samples,radius=radius_error,diameter=diameter_error)
    return dict(**values,binding=key(values))


def joined(ctx,ob,recipe,reference,rows,source_path):
    from .source import read
    actual=bindings(ctx,ob,recipe,reference,rows,source_path)
    _,_,source=read(source_path,recipe['input'])
    reduced(source,actual['stats'])
    return actual


def bindings(ctx,ob,recipe,reference,rows,source_path):
    from .source import read
    actual = check(ctx,ob,recipe,reference)
    v,f,info=read(source_path,recipe['input'])
    expected=plans(v,f)
    need(expected and len(rows)==len(expected),'missing feature section')
    for plan,row in zip(expected,rows,strict=True):
        need(row==record(actual['id'],plan,row['samples'],row['radius'],row['diameter']),
             'unbound or repeated section')
    return actual
