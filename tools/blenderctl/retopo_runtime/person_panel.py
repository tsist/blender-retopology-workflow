"""Offline Blender 5.3 character fitting panel. Call register() from the package."""
from pathlib import Path
from types import ModuleType
from hashlib import sha256
import base64
import struct

import bpy
from idprop.types import IDPropertyArray, IDPropertyGroup
from bpy.props import (PointerProperty, IntProperty, FloatProperty, BoolProperty,
                       StringProperty, EnumProperty)
from mathutils.bvhtree import BVHTree
import numpy as np
from appearance_guard import appearance,render_path,expression


def _need(test, message):
    if not test:
        raise ValueError(message)


def _mesh(self, obj):
    return obj.type == 'MESH'


class RTPersonSettings(bpy.types.PropertyGroup):
    draft: PointerProperty(name="工作网格", type=bpy.types.Object, poll=_mesh)
    target: PointerProperty(name="目标表面", type=bpy.types.Object, poll=_mesh)
    method: EnumProperty(name="操作", items=[
        ('REFIT', '局部再贴合', '未绑定、无权重的独立草稿'),
        ('FIT', '保序贴合', '按材质槽配对，允许相对形态键')])
    radius: FloatProperty(name="搜索半径", subtype='DISTANCE', unit='LENGTH',
                          precision=5, default=.012, min=.000001)
    steps: IntProperty(name="迭代", min=1, max=30, default=2)
    source_slot: IntProperty(name="工作槽", min=0)
    target_slot: IntProperty(name="目标槽", min=0)
    group: StringProperty(name="顶点组")
    mask_owner: PointerProperty(type=bpy.types.Object)
    mask_stamp: StringProperty()
    editable: StringProperty()
    fixed: StringProperty()
    movable_n: IntProperty()
    locked_n: IntProperty()
    # Persistent pointers. Never resolve a comparison by object names.
    base: PointerProperty(type=bpy.types.Object)
    high: PointerProperty(type=bpy.types.Object)
    trial: PointerProperty(type=bpy.types.Object)
    stage: StringProperty(default='IDLE')
    before_stamp: StringProperty()
    high_stamp: StringProperty()
    trial_stamp: StringProperty()
    range_stamp: StringProperty()
    target_hidden: BoolProperty()
    target_render_hidden: BoolProperty()
    summary: StringProperty()


def _array(collection, key, width=1, kind=np.int32):
    data = np.empty(len(collection)*width, dtype=kind)
    collection.foreach_get(key, data)
    if data.dtype.kind == 'f':
        _need(np.isfinite(data).all(), "存在非有限坐标或 UV")
    return data


def _custom_value(value):
    """Preserve content, type and order without process-local RNA addresses."""
    if isinstance(value, IDPropertyArray):
        # repr() identifies only the array length. Hash the entire typed buffer.
        return ('array', value.typecode, len(value), sha256(memoryview(value)).digest())
    if isinstance(value, (IDPropertyGroup, dict)):
        return ('group', _custom_items(value))
    if isinstance(value, (list, tuple)):
        return ('list', tuple(_custom_value(v) for v in value))
    if isinstance(value, bpy.types.ID):
        lib = value.library
        return ('id', value.bl_rna.identifier, value.name_full, lib.filepath if lib else None)
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise ValueError(f"无法核对自定义属性类型 {type(value).__name__}")


def _custom_items(owner):
    return tuple((name, _custom_value(value)) for name, value in sorted(owner.items()))


def _range_stamp(p):
    return sha256(repr((p.mask_stamp, p.editable, p.fixed, p.movable_n, p.locked_n)).encode()).hexdigest()


def _payload(obj, *, include_uv=True):
    """Comparable attributes independent of object identity and displacement."""
    mesh = obj.data
    h = sha256()

    def add(value):
        h.update(repr(value).encode('utf-8') + b'\0')

    for scope, owner in (('object', obj), ('mesh', mesh), ('keys', mesh.shape_keys)):
        if owner is not None and owner.keys():
            add((scope, _custom_items(owner)))
    add((len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops)))
    for items, key, width in ((mesh.edges, 'vertices', 2), (mesh.loops, 'vertex_index', 1),
                              (mesh.loops, 'edge_index', 1), (mesh.polygons, 'loop_total', 1),
                              (mesh.polygons, 'material_index', 1)):
        h.update(_array(items, key, width))
    add([(s.link, s.material.name_full if s.material else None) for s in obj.material_slots])
    if include_uv:add(appearance(obj))
    for layer in mesh.uv_layers if include_uv else ():
        add(layer.name)
        h.update(_array(layer.uv, 'vector', 2, np.float32))
    add([(g.name, g.lock_weight) for g in obj.vertex_groups])
    if obj.vertex_groups:
        for v in mesh.vertices:
            for w in v.groups:
                h.update(struct.pack('<IIf', v.index, w.group, w.weight))
    add(expression(obj))
    return h


def _blocks(obj):
    yield _array(obj.data.vertices, 'co', 3, np.float32).reshape(-1, 3)
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            yield _array(key.data, 'co', 3, np.float32).reshape(-1, 3)


def _stamp(obj, *, recording=False):
    # Edit mode exposes no UV vectors. UV changes cannot invalidate point indices.
    h = _payload(obj, include_uv=not recording)
    h.update(repr((obj.name, obj.data.name)).encode('utf-8'))
    h.update(np.asarray(obj.matrix_world, dtype=np.float32).tobytes())
    for block in _blocks(obj):
        h.update(block)
    return h.hexdigest()


def _check_mesh(ctx, obj, *, keys=False):
    _need(obj and obj.type == 'MESH' and obj.data.polygons, "请选择有面的网格")
    name = obj.name
    m = obj.data
    _need(not (obj.library or obj.override_library or m.library or m.override_library),
          f"{name} 需要本地工作副本")
    _need(m.users == 1 and len(obj.users_scene) == len(obj.users_collection) == 1
          and ctx.view_layer.objects.get(name) == obj, f"{name} 需要当前层中的独享网格和单一集合")
    _need(not (obj.parent or obj.constraints or obj.modifiers or obj.animation_data
               or m.animation_data or obj.children or obj.instance_type != 'NONE'),
          f"{name} 请用无骨架、修改器、动画和父子关系的静止副本")
    _need(obj.matrix_world.to_3x3().determinant() > 1.e-12, f"{name} 变换含镜像或奇异缩放")
    k = m.shape_keys
    if k:
        _need(keys and k.users == 1 and k.use_relative and not k.library and not k.animation_data
              and not obj.show_only_shape_key,
              f"{name} 仅保序工作网格可含独享、无驱动的相对形态键")


def _draft(ctx, p):
    obj = p.draft
    _need(ctx.mode == 'OBJECT' or (ctx.mode == 'EDIT_MESH' and ctx.active_object == obj
          and len(ctx.objects_in_mode) == 1), "请单独编辑工作网格")
    if ctx.mode == 'EDIT_MESH':
        _need(not obj.active_shape_key_index, '请回到基形再记录')
        obj.update_from_editmode()
    _check_mesh(ctx, obj, keys=True)
    return obj


def _masks(p, obj):
    n = len(obj.data.vertices)
    if p.editable or p.fixed:
        _need(p.mask_owner == obj and p.mask_stamp == _stamp(obj, recording=True), "选区已过期，请清空后重新记录")

    def read(value):
        if not value:
            return set()
        buf = base64.b64decode(value, validate=True)
        _need(len(buf) == (n+7)//8, "选区长度错误")
        return set(np.flatnonzero(np.unpackbits(np.frombuffer(buf, np.uint8))[:n]).tolist())
    return read(p.editable), read(p.fixed)


def _clear(p):
    p.mask_owner = None
    p.editable = p.fixed = p.mask_stamp = p.group = ''
    p.movable_n = p.locked_n = 0


def _record(ctx, p, action, fixed):
    obj = _draft(ctx, p)
    move, locks = _masks(p, obj)
    verts = obj.data.vertices
    if action == 'SELECT':
        _need(ctx.mode == 'OBJECT' and obj.visible_get() and not obj.hide_select,
              "请回到物体模式并显示可选的工作网格")
        ids = locks if fixed else move
        _need(ids and not any(verts[i].hide for i in ids), "选区为空或含隐藏点")
        _need(not obj.active_shape_key_index, "请回到基形再选取")
        _activate(ctx, obj)
        ctx.tool_settings.mesh_select_mode = (True, False, False)
        for items in (obj.data.polygons, obj.data.edges):
            items.foreach_set('select', np.zeros(len(items), bool))
        verts.foreach_set('select', np.array([v.index in ids for v in verts], bool))
        obj.data.update()
        bpy.ops.object.mode_set(mode='EDIT')
        return f"已选 {len(ids)} 点"
    if action == 'SELECTION':
        _need(ctx.active_object == obj, "请激活工作网格，再记录其选中点")
        mask = [v.select and not v.hide for v in verts]
    elif action == 'GROUP':
        group = obj.vertex_groups.get(p.group)
        _need(group is not None, "请选择已有顶点组")
        mask = [any(w.group == group.index and w.weight > 0 for w in v.groups) for v in verts]
    else:
        mask = [True] * len(verts)
    count = sum(mask)
    _need(count, "选区为空")
    bits = base64.b64encode(np.packbits(mask)).decode('ascii')
    p.mask_stamp = _stamp(obj, recording=True)
    p.mask_owner = obj
    if fixed:
        p.fixed, p.locked_n = bits, count
    else:
        p.editable, p.movable_n = bits, count
    return f"记录{('保护' if fixed else '范围')} {count} 点"


def _renderable(layer, collection):
    if layer.exclude or layer.collection.hide_render or layer.holdout or layer.indirect_only:
        return False
    return layer.collection == collection or any(_renderable(child, collection)
                                                for child in layer.children)


def _check_pair(ctx, p, obj, high):
    _need(ctx.mode == 'OBJECT' and ctx.scene.unit_settings.scale_length == 1,
          "请在物体模式工作，1 Blender 单位对应 1 米")
    _need(len(ctx.scene.view_layers) == 1 and not getattr(ctx.space_data, 'local_view', None),
          "请用单视图层工作场景并退出局部视图")
    _need(obj and high and obj != high and obj.data != high.data, "请选择不同的工作网格和目标")
    _check_mesh(ctx, obj, keys=p.method == 'FIT')
    _check_mesh(ctx, high)
    _need(not obj.hide_select and not obj.hide_viewport and not obj.is_holdout
          and _renderable(ctx.view_layer.layer_collection, obj.users_collection[0]),
          "工作网格需允许选取、显示和渲染")
    if p.method == 'REFIT':
        _need(not any(v.groups for v in obj.data.vertices), "局部再贴合拒绝已有权重，请改用保序贴合")
    else:
        _need(any(f.material_index == p.source_slot for f in obj.data.polygons) and
              any(f.material_index == p.target_slot for f in high.data.polygons),
              "请检查材质槽编号，从 0 开始，两个槽都应有面")


def _preflight(ctx, p):
    ctx.view_layer.update()
    obj, high = p.draft, p.target
    _check_pair(ctx, p, obj, high)
    _need(obj.visible_get() and not obj.hide_render, "工作网格需在视口和渲染中可见")
    move, locks = _masks(p, obj)
    _need(move - locks, "请记录可改范围，保护点优先")
    _need(p.method != 'REFIT' or locks, "局部再贴合需记录保护点")
    return move, locks


def _contacts(obj):
    m = obj.data
    m.calc_loop_triangles()
    faces = [tuple(t.vertices) for t in m.loop_triangles]
    tree = BVHTree.FromPolygons([obj.matrix_world @ v.co for v in m.vertices],
                                faces, all_triangles=True)
    return {(a, b) for a, b in tree.overlap(tree)
            if a < b and set(faces[a]).isdisjoint(faces[b])}


def _verify(src, out, movable, radius):
    _need(_payload(src).digest() == _payload(out).digest(), "连接、材质槽、UV、点组、表情或自定义属性改变")
    fixed = np.ones(len(src.data.vertices), bool)
    fixed[list(movable)] = False
    delta = None
    for a, b in zip(_blocks(src), _blocks(out), strict=True):
        _need(np.array_equal(a[fixed], b[fixed]), "保护区或范围外发生偏移")
        shift = b.astype(float) - a
        if delta is None:
            delta = shift
        else:
            _need(np.allclose(shift, delta, atol=1e-6, rtol=0), "形态键相对偏移异常")
    distances = np.linalg.norm(delta @ np.asarray(src.matrix_world)[:3, :3].T, axis=1)
    _need(distances.any() and distances.max() <= radius + 1.e-6, "没有位移或位移越界")
    _need(not (_contacts(out) - _contacts(src)), "新增非邻接三角面相交")
    return f"{np.count_nonzero(distances)} 点移动 · 最大 {distances.max()*1000:.3f} mm"


def _activate(ctx, obj):
    for old in tuple(ctx.selected_objects):
        old.select_set(False)
    ctx.view_layer.objects.active = obj
    obj.select_set(True)


def _visible(obj, show):
    obj.hide_set(not show)
    obj.hide_render = not show


def _display(ctx, p, trial):
    p.high.hide_set(True)
    p.high.hide_render = True
    _visible(p.base, not trial)
    _visible(p.trial, trial)
    ctx.view_layer.update()
    shown, hidden = (p.trial, p.base) if trial else (p.base, p.trial)
    _need(shown.visible_get() and not hidden.visible_get() and render_path(shown), "请检查集合与视图层可见性和渲染开关")
    _activate(ctx, shown)


def _restore(ctx, p):
    if p.trial:
        _visible(p.trial, False)
    if p.high:
        p.high.hide_set(p.target_hidden)
        p.high.hide_render = p.target_render_hidden
    if p.base:
        _visible(p.base, True)
        ctx.view_layer.update()
        if p.base.visible_get():
            _activate(ctx, p.base)


def _end(p):
    p.stage = 'IDLE'
    p.base = p.high = p.trial = None
    p.before_stamp = p.high_stamp = p.trial_stamp = p.range_stamp = p.summary = ''


def _preview(ctx, p, move, locks):
    obj, high = p.draft, p.target
    p.before_stamp, p.high_stamp = _stamp(obj), _stamp(high)
    p.range_stamp = _range_stamp(p)
    p.base, p.high = obj, high
    p.target_hidden, p.target_render_hidden = high.hide_get(), high.hide_render
    out = None
    try:
        args = dict(max_distance=p.radius, iterations=p.steps)
        if p.method == 'REFIT':
            out, details = _reflow.fit_patch(obj, high, move, locks, **args)
        else:
            out = obj.copy()
            out.data = obj.data.copy()
            out.name = obj.name + '.Fit'
            out.data.name = out.name
            obj.users_collection[0].objects.link(out)
            ctx.view_layer.update()
            _need(out.data != obj.data and (not out.data.shape_keys or
                  out.data.shape_keys != obj.data.shape_keys), "候选数据未分离")
            details = _wrap.wrap(out, high, editable=move, fixed=locks or None, apply=True,
                                 material_map={p.source_slot: p.target_slot}, **args)
        ctx.view_layer.update()
        p.summary = _verify(obj, out, move - locks, p.radius)
        if p.method == 'FIT':
            hits, total = details['projected_per_slot'][p.source_slot]
            p.summary += f" · 命中 {hits}/{total}"
        _need(_stamp(obj) == p.before_stamp and _stamp(high) == p.high_stamp, "输入已变化")
        p.trial, p.trial_stamp = out, _stamp(out)
        _display(ctx, p, True)
        p.stage = 'PREVIEW'
        return p.summary
    except Exception:
        if p.trial:
            _restore(ctx, p)
        _end(p)
        # Only this operation's provisional copy is disposable.
        if out is not None and out != obj and out != high:
            mesh = out.data
            bpy.data.objects.remove(out, do_unlink=True)
            if mesh.users == 0 and mesh != obj.data:
                bpy.data.meshes.remove(mesh)
        raise


def _compare(ctx, p, action):
    _need(ctx.mode == 'OBJECT', "请先退出编辑模式")
    if action == 'REVERT':
        _need(all(not o or (o in tuple(ctx.view_layer.objects) and len(o.users_scene) == 1)
                  for o in (p.base, p.high, p.trial)), "请恢复原视图层及单场景归属再撤回")
        missing = not all((p.base, p.high, p.trial))
        _restore(ctx, p)
        _end(p)
        return "已恢复现存对象，请核对缺失对象" if missing else "已还原原件，隐藏保留候选"
    _need(p.base and p.high and p.trial and p.draft == p.base and p.target == p.high,
          "对照对象已变更，请撤回")
    _need(p.mask_owner == p.base and _range_stamp(p) == p.range_stamp,
          "工作范围或保护记录已变更，请撤回并重新记录")
    ctx.view_layer.update()
    _check_pair(ctx, p, p.base, p.high)
    _check_pair(ctx, p, p.trial, p.high)
    _need(_stamp(p.base) == p.before_stamp and _stamp(p.high) == p.high_stamp and
          _stamp(p.trial) == p.trial_stamp, "对照版本已变更，请撤回并保留手调")
    _need(action in {'ORIGINAL', 'CANDIDATE', 'ACCEPT', 'FINISH'}, "请先结束本次对照")
    _need(action != 'FINISH' or p.stage == 'ACCEPTED', "请先采用候选")
    _display(ctx, p, action != 'ORIGINAL')
    if action == 'ACCEPT':
        p.stage = 'ACCEPTED'
        return "已采用候选，仍可撤回"
    if action == 'FINISH':
        p.draft = p.trial
        _end(p)
        _clear(p)
        return "候选已成为工作网格，原件与目标已隐藏"
    return "显示原件" if action == 'ORIGINAL' else "显示候选"


class RTPERSON_OT_action(bpy.types.Operator):
    bl_idname = 'rt_person.action'
    bl_label = "角色贴合"
    bl_options = {'UNDO'}
    action: EnumProperty(items=[(x, x, '') for x in (
        'ACTIVE', 'SELECTION', 'GROUP', 'ALL', 'SELECT', 'CLEAR', 'CHECK', 'PREVIEW',
        'ORIGINAL', 'CANDIDATE', 'ACCEPT', 'FINISH', 'REVERT')])
    fixed: BoolProperty(default=False)

    def execute(self, ctx):
        p = ctx.scene.rt_person
        a = self.action
        try:
            if p.stage != 'IDLE':
                message = _compare(ctx, p, a)
            elif a == 'ACTIVE':
                _need(ctx.active_object and ctx.active_object.type == 'MESH', "请激活一个网格")
                p.draft = ctx.active_object
                message = p.draft.name
            elif a == 'CLEAR':
                _clear(p)
                message = "已清空工作范围和保护记录"
            elif a in {'SELECTION', 'GROUP', 'ALL', 'SELECT'}:
                message = _record(ctx, p, a, self.fixed)
            elif a in {'CHECK', 'PREVIEW'}:
                move, locks = _preflight(ctx, p)
                message = (_preview(ctx, p, move, locks) if a == 'PREVIEW'
                           else f"可改 {len(move-locks)} 点，保护 {len(locks)} 点")
            else:
                raise ValueError("没有活动对照")
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, message)
        return {'FINISHED'}


def _button(layout, action, label, fixed=False):
    op = layout.operator('rt_person.action', text=label)
    op.action, op.fixed = action, fixed


class RTPERSON_PT_panel(bpy.types.Panel):
    bl_label = "角色贴合"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '重拓扑'

    def draw(self, ctx):
        p, ui = ctx.scene.rt_person, self.layout
        if p.stage != 'IDLE':
            ui.label(text="已采用 · 可撤回" if p.stage == 'ACCEPTED' else "候选预览")
            for obj in (p.base, p.trial):
                ui.label(text=obj.name if obj else '对象已缺失', icon='MESH_DATA')
            for part in p.summary.split(' · '):
                ui.label(text=part)
            row = ui.row(align=True)
            _button(row, 'ORIGINAL', "看原件")
            _button(row, 'CANDIDATE', "看候选")
            if p.stage == 'PREVIEW':
                _button(ui, 'ACCEPT', "采用候选")
            else:
                _button(ui, 'FINISH', "结束对照，继续改候选")
            _button(ui, 'REVERT', "撤回并隐藏候选")
            return
        row = ui.row(align=True)
        row.prop(p, 'draft', text='')
        _button(row, 'ACTIVE', "取活动网格")
        ui.prop(p, 'target')
        ui.prop(p, 'method', expand=True)
        if p.method == 'FIT':
            ui.label(text="拟合基形，材质槽编号从 0 开始")
            row = ui.row(align=True)
            row.prop(p, 'source_slot')
            row.prop(p, 'target_slot')
        else:
            ui.label(text="无键、无权重，需保护点")
        box = ui.box()
        if p.draft:
            box.prop_search(p, 'group', p.draft, 'vertex_groups', text='顶点组')
        for fixed, label, count in ((False, '范围', p.movable_n), (True, '保护', p.locked_n)):
            row = box.row(align=True)
            row.label(text=f"{label} {count}")
            _button(row, 'SELECTION', "记选中", fixed)
            _button(row, 'GROUP', "记组", fixed)
            _button(row, 'SELECT', "选取", fixed)
        row = box.row(align=True)
        _button(row, 'ALL', "范围取全部")
        _button(row, 'CLEAR', "清空两区")
        ui.prop(p, 'radius')
        ui.prop(p, 'steps')
        if ctx.mode != 'OBJECT':
            ui.label(text="记录后请返回物体模式")
        row = ui.row(align=True)
        row.enabled = ctx.mode == 'OBJECT'
        _button(row, 'CHECK', "检查配对与范围")
        _button(row, 'PREVIEW', "生成预览")


_CLASSES = (RTPersonSettings, RTPERSON_OT_action, RTPERSON_PT_panel)


def register(bridge_dir=None):
    """Load only from this package or an explicit, trusted development directory."""
    global _wrap, _reflow
    home = Path(__file__).resolve().parent if bridge_dir is None else Path(bridge_dir).resolve(strict=True)

    def load(name):
        path = (home / (name + '.py')).resolve(strict=True)
        _need(path.parent == home, "模块不在指定目录内")
        mod = ModuleType('_rt_person_' + name)
        mod.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), mod.__dict__)
        return mod

    _wrap, _reflow = load('wrap_surface'), load('reflow')
    registered = []
    _need(not hasattr(bpy.types.Scene, 'rt_person'), "角色面板已注册")
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        bpy.types.Scene.rt_person = PointerProperty(type=RTPersonSettings)
    except Exception:
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    del bpy.types.Scene.rt_person
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == '__main__':
    register()
