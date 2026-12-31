"""Chinese viewport controls. All mesh operations go through the shared core."""
import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .core import VERSION, execute, ids_for, status


_DISPLAY = (
    ("solid", "实体", "只看表面"),
    ("wire", "线框", "检查内部和背面线条"),
    ("overlay", "叠线", "在实体上叠加线框"),
)
_KINDS = (
    ("protect", "保护区", "选面，保留这些面的几何与连接"),
    ("guide", "主线", "选边，保留边的走向，允许拆段"),
    ("dense", "加密边", "选边，沿四边面带的对边传播加密"),
    ("locked", "锁边", "选边，保留端点和连接，禁止拆段"),
    ("bad", "坏区", "选面，标记需要重做的局部"),
)
_POLICIES = (
    ("guided", "结构引导", "按分区、主线与加密边生成"),
    ("zones", "按分区", "保留分区边界，比较基础布线"),
    ("free", "无引导对照", "诊断用，可能忽略锐边与分区边界"),
)
_ACTIONS = {
    "start": "以活动网格新建工作候选，保留原件",
    "show": "切换可见版本和线框显示",
    "mark": "修改当前候选的标记",
    "select": "回选此类标记对应的面或边",
    "generate": "根据当前约束计算新版候选",
    "ring": "对独立同轴圆环重铺，相关各圈同步改段数",
    "repair": "重做标记的坏区，保持其余区域",
    "patch_preview": "对象模式按坏区，编辑模式按当前选面。只比较方案，不创建网格",
    "patch_apply": "重新核对预览和约束，用指定方案创建候选并回到对象模式",
    "adopt": "以当前手调网格继续工作，旧配方需重新核对",
    "back": "回到上一工作版本",
}
_SKIP = {"SKIP_SAVE", "HIDDEN"}
# Only the latest preview is actionable. Keep it out of the .blend, and let
# the shared solver verify the token again against the live geometry on apply.
_trial = {}
_PROFILES = {"uniform": "等距", "support": "支撑", "transition": "过渡",
             "rim": "倒角与顶环", "faceted": "槽壁保形"}
_PATCH_MODES = (
    ("auto", "自动", "只在规则面带和平面过渡之间选择"),
    ("strip", "规则面带", "等段的单排环带，可先合并成对三角面"),
    ("transition", "平面过渡", "在共面环形选区内连接内外两圈"),
    ("rim", "倒角与顶环", "需选完整倒角和顶部平环，保留内外圈。排数只控制顶部平环"),
    ("faceted", "扭曲槽壁保形", "保留内外圈，沿原有三角划分重铺为三排，面数会增加"),
    ("rim_fit", "倒角与顶环 · 细分贴合", "预览倒角与顶环控制笼。应用时用二级细分和几何节点贴合，超限拒绝。改拓扑前须退回"),
)


class RT04_PG_settings(bpy.types.PropertyGroup):
    display: EnumProperty(name="显示", items=_DISPLAY, default="overlay")
    kind: EnumProperty(name="标记", items=_KINDS, default="protect")
    policy: EnumProperty(name="策略", items=_POLICIES, default="guided")
    patch_mode: EnumProperty(name="重铺模式", items=_PATCH_MODES, default="auto", options={"SKIP_SAVE"})
    density: EnumProperty(name="分排方式", items=(
        ("auto", "自动", "根据现有边长估算排数"),
        ("size_mm", "目标边长", "保留边界，按毫米估算排数"),
        ("rows", "固定排数", "指定选区内的排数"),
    ), default="auto")
    rows: IntProperty(name="排数", default=6, min=1, max=512, soft_max=64)
    size_mm: FloatProperty(name="边长 (mm)", default=1., min=.00001, precision=5, step=1)
    segments: IntProperty(name="目标段数", default=72, min=3, max=8192)
    diameter_mm: FloatProperty(
        name="外径变化 (mm)", description="填直径变化量，正数放大，负数缩小。只改段数时填 0",
        default=0.0, precision=3, step=1,
    )


def _patch_settings(ui):
    # Keep the original default payload. A fixed three-row layout must not
    # inherit hidden size/row settings from a previous mode.
    params = {} if ui.patch_mode == "auto" else {"mode": ui.patch_mode}
    if ui.patch_mode != "faceted" and ui.density != "auto":
        params[ui.density] = getattr(ui, ui.density)
    return params


def _sample_error(option):
    return f"最大采样偏差 {option['max_sample_mm']:.4g} mm"


def _patch_details(option):
    parts = [f"{option['poles']} 个极点"]
    if option.get("bevel_rows"):
        parts.append(f"倒角 {option['bevel_rows']} 排")
    if option.get("step_mm") is not None:
        parts.append(f"排距 {option['step_mm']:.4g} mm")
    if option.get("min_clearance_mm") is not None:
        parts.append(f"最小避让距离 {option['min_clearance_mm']:.4g} mm")
    return "，".join(parts)


def _trial_key(context, info):
    return (context.scene.session_uid, context.view_layer.name, context.active_object.session_uid,
            info.get("revision"), context.mode, _patch_settings(context.scene.rt04_ui))


def _patch(context, action, choice):
    info = status(context)
    obj = context.active_object
    if not obj or obj.name != info.get("candidate") or info.get("visible") != "candidate":
        raise ValueError("请先激活工作台候选")
    editing = context.mode == "EDIT_MESH"
    key = _trial_key(context, info)
    params = dict(_patch_settings(context.scene.rt04_ui), limit=3)
    if editing:
        if len(context.objects_in_mode) != 1 or context.edit_object != obj:
            raise ValueError("请只编辑一个候选")
        params["faces"] = sorted(ids_for(context, obj, {"kind": "bad"}))
    if action == "patch_apply":
        if _trial.get("key") != key or _trial.get("params") != params:
            raise ValueError("对象、选面或参数已变化，请重新预览")
        if not any(opt["id"] == choice for opt in _trial["options"]):
            raise ValueError("请从本次预览选择方案")
        params.update(choice=choice, token=_trial["token"])
    _trial.clear()
    if editing:
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        response = execute(context, dict(action=action, **params))
        if action == "patch_preview":
            result = response["result"]
            _trial.update(key=key, params=params, token=result["token"], options=result["options"],
                          selected=result["selected"], tolerance=result["max_error_mm"])
        return response
    finally:
        # On preview or rejection restore the original edit session. A
        # successful apply activates a new candidate in object mode instead.
        if editing and context.active_object == obj and context.mode == "OBJECT":
            bpy.ops.object.mode_set(mode="EDIT")


class RT04_OT_action(bpy.types.Operator):
    bl_idname = "rt04.action"
    bl_label = "重拓扑操作"
    bl_options = {"REGISTER", "UNDO"}

    action: StringProperty(options=_SKIP)
    object: StringProperty(options=_SKIP)
    which: EnumProperty(items=(("source", "原件", ""), ("candidate", "候选", "")), options=_SKIP)
    display: EnumProperty(items=_DISPLAY, default="overlay", options=_SKIP)
    kind: EnumProperty(items=_KINDS, default="protect", options=_SKIP)
    mode: EnumProperty(items=(("add", "添加", ""), ("remove", "移除", ""),
                              ("replace", "替换", ""), ("clear", "清空", "")), options=_SKIP)
    policy: EnumProperty(items=_POLICIES, default="guided", options=_SKIP)
    segments: IntProperty(default=72, options=_SKIP)
    diameter_mm: FloatProperty(default=0.0, precision=3, options=_SKIP)
    choice: IntProperty(default=0, min=0, options=_SKIP)

    @classmethod
    def description(cls, context, properties):
        if properties.action == "patch_apply":
            for opt in _trial.get("options", ()):
                if opt["id"] == properties.choice:
                    detail = _sample_error(opt) + "，" + _patch_details(opt) + "。"
                    if _trial["params"].get("mode") == "rim_fit":
                        return "控制笼" + detail + "应用时验收二级细分与几何节点贴合，偏差超限则拒绝。改拓扑前须退回"
                    return detail + _ACTIONS["patch_apply"]
        if properties.action == "mark":
            return {"add": "把当前选择加入这类标记", "remove": "从这类标记移除当前选择",
                    "replace": "用当前选择替换这类标记", "clear": "清空这一类的全部标记"}[properties.mode]
        return _ACTIONS.get(properties.action, cls.bl_label)

    def _request(self, context):
        if self.action not in _ACTIONS:
            raise ValueError("未识别的重拓扑操作")
        ui = context.scene.rt04_ui
        supplied = self.properties.is_property_set

        def field(name):
            return getattr(self if supplied(name) else ui, name)

        request = {"action": self.action}
        if self.action == "start":
            name = self.object if supplied("object") else getattr(context.active_object, "name", "")
            if not name:
                raise ValueError("请在对象模式激活一个网格")
            request["object"] = name
        elif self.action == "show":
            which = self.which if supplied("which") else status(context).get("visible", "candidate")
            request.update(which=which, display=field("display"))
        elif self.action in {"mark", "select"}:
            request["kind"] = field("kind")
            if self.action == "mark":
                request["mode"] = self.mode
        elif self.action == "generate":
            request["policy"] = field("policy")
        elif self.action == "ring":
            request.update(segments=field("segments"), diameter_mm=field("diameter_mm"))
        return request

    def execute(self, context):
        try:
            if self.action in {"patch_preview", "patch_apply"}:
                result = _patch(context, self.action, self.choice)
            else:
                request = self._request(context)
                result = execute(context, request)
                _trial.clear()
        except ValueError as exc:
            _trial.clear()
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        if self.action == "start":
            context.scene.rt04_ui.display = result.get("display", "overlay")
            context.scene.rt04_ui.patch_mode = "auto"
        elif self.action == "show":
            context.scene.rt04_ui.display = request["display"]
        self.report({"INFO"}, result.get("result", {}).get("summary") or result.get("message") or _ACTIONS[self.action])
        return {"FINISHED"}


def _button(layout, text, action, *, pressed=None, **kwargs):
    extras = {} if pressed is None else {"depress": pressed}
    button = layout.operator(RT04_OT_action.bl_idname, text=text, **extras)
    button.action = action
    for key, value in kwargs.items():
        setattr(button, key, value)


def _patch_buttons(layout, context, info, *, details=True):
    mode = context.scene.rt04_ui.patch_mode
    if not details and mode != "auto":
        layout.label(text=next(label for key, label, _ in _PATCH_MODES if key == mode))
    _button(layout, "预览选面重铺" if context.mode == "EDIT_MESH" else "预览坏区重铺", "patch_preview")
    if context.active_object and _trial.get("key") == _trial_key(context, info):
        layout.label(text=f"实际选区 {_trial['selected']} 面 · 限差 {_trial['tolerance']:.4g} mm")
        if mode == "rim_fit":
            layout.label(text="下方为控制笼偏差，应用时验收细分")
        elif mode in {"rim", "faceted"}:
            layout.label(text="限差针对控制网格，细分轮廓需另验")
        for option in _trial["options"]:
            i = option["id"]
            profile = _PROFILES.get(option.get("profile"), _PROFILES.get(mode, "重铺"))
            if option.get("offset") is not None:
                profile += f" {option['offset']}"
            action = "贴合验收" if mode == "rim_fit" else "应用"
            text = f"{action} {i + 1} · {profile} · {option['rows']} 排 / {option['quads']} 面"
            _button(layout, text, "patch_apply", choice=i)
            layout.label(text=_sample_error(option))
            if details:
                layout.label(text=_patch_details(option))


def _patch_menu(self, context):
    if not context.tool_settings.mesh_select_mode[2] or len(context.objects_in_mode) != 1:
        return
    try:
        info = status(context)
    except ValueError:
        return
    if (info.get("visible") == "candidate" and not info.get("stale")
            and context.edit_object and context.edit_object.name == info.get("candidate")):
        self.layout.separator()
        _patch_buttons(self.layout, context, info, details=False)


class VIEW3D_PT_rt04_workbench(bpy.types.Panel):
    bl_label = "重拓扑工作台"
    bl_idname = "VIEW3D_PT_rt04_workbench"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "重拓扑"

    def draw(self, context):
        layout = self.layout
        ui = context.scene.rt04_ui
        active = context.active_object
        object_mode = context.mode == "OBJECT"
        row = layout.row(align=True)
        row.enabled = object_mode and active is not None and active.type == "MESH"
        _button(row, "从活动网格开始", "start")
        try:
            info = status(context)
        except ValueError as exc:
            layout.label(text=str(exc), icon="ERROR")
            return
        if not info.get("source"):
            layout.label(text="对象模式下选中一个静态网格")
            layout.label(text="独立圆环可带一个细分修改器")
            layout.label(text=VERSION)
            return

        current = info.get("visible", "candidate")
        current_display = info.get("display", ui.display)
        stale = bool(info.get("stale"))
        counts = info.get("counts", {})
        candidate = info.get("candidate")
        on_candidate = current == "candidate" and active is not None and active.name == candidate
        box = layout.box()
        box.label(text=f"第 {info.get('revision', 0)} 版 · {info.get(current) or '未显示'}")
        row = box.row(align=True)
        row.enabled = context.mode in {"OBJECT", "EDIT_MESH"}
        for which, label in (("source", "原件"), ("candidate", "候选")):
            _button(row, label, "show", which=which, display=current_display, pressed=which == current)
        row = box.row(align=True)
        row.enabled = context.mode in {"OBJECT", "EDIT_MESH"}
        for display, label, _ in _DISPLAY:
            _button(row, label, "show", which=current, display=display, pressed=display == current_display)
        if stale:
            box.label(text="网格已变化，请核对手改", icon="ERROR")
        row = box.row(align=True)
        left, right = row.row(align=True), row.row(align=True)
        left.enabled = object_mode and on_candidate
        right.enabled = object_mode and bool(info.get("can_back"))
        _button(left, "接续手改", "adopt")
        _button(right, "上一版", "back")

        box = layout.box()
        box.prop(ui, "kind", text="标记")
        count = counts.get(ui.kind, 0)
        unit = "面" if ui.kind in {"protect", "bad"} else "边"
        if not on_candidate:
            box.label(text="切换并激活候选再标记", icon="INFO")
        else:
            box.label(text=f"编辑模式选{unit} · 已标 {count} 条" if unit == "边"
                      else f"编辑模式选面 · 已标 {count} 张")
        col = box.column(align=True)
        col.enabled = on_candidate and not stale and context.mode == "EDIT_MESH"
        row = col.row(align=True)
        for mode, label in (("add", "添加"), ("remove", "移除"), ("replace", "替换")):
            _button(row, label, "mark", kind=ui.kind, mode=mode)
        row = box.row(align=True)
        row.enabled = on_candidate and not stale and bool(count) and context.mode in {"OBJECT", "EDIT_MESH"}
        _button(row, "回选", "select", kind=ui.kind)
        _button(row, "清空此类", "mark", kind=ui.kind, mode="clear")

        if not object_mode:
            layout.label(text="可直接按选面预览重铺", icon="INFO")
        can_apply = object_mode and on_candidate and not stale
        box = layout.box()
        box.prop(ui, "policy")
        row = box.row(align=True)
        row.enabled = can_apply
        _button(row, "生成候选", "generate", policy=ui.policy)
        repair = row.row(align=True)
        bad_count = counts.get("bad", 0)
        repair.enabled = bool(bad_count)
        _button(repair, f"重做坏区 ({bad_count})", "repair")

        box = layout.box()
        box.label(text="选区重铺 · 保留边界")
        box.prop(ui, "patch_mode")
        if ui.patch_mode in {"rim", "rim_fit"}:
            box.label(text="选完整倒角和顶部平环", icon="INFO")
            box.label(text="平环自动估算至少 5 排")
        if ui.patch_mode == "rim_fit":
            box.label(text="二级细分与几何节点贴合")
            box.label(text="应用时偏差超过 0.01 mm 则拒绝")
            box.label(text="修改拓扑须先退回再重做")
        if ui.patch_mode == "faceted":
            box.label(text="沿槽壁原三角划分重铺", icon="INFO")
            box.label(text="固定 3 排，面数会增加")
        else:
            box.prop(ui, "density")
            if ui.density != "auto":
                box.prop(ui, ui.density)
        col = box.column(align=True)
        col.enabled = on_candidate and not stale and (
            (object_mode and bool(bad_count)) or context.mode == "EDIT_MESH")
        _patch_buttons(col, context, info)
        if object_mode and not bad_count:
            box.label(text="编辑模式选面，或先标记坏区")

        box = layout.box()
        segments = info.get("segments", 0)
        box.label(text=f"独立圆环 · 当前 {segments} 段" if segments else "独立圆环")
        box.prop(ui, "segments")
        box.prop(ui, "diameter_mm")
        row = box.row()
        row.enabled = can_apply
        _button(row, "联动重铺圆环", "ring", segments=ui.segments, diameter_mm=ui.diameter_mm)
        layout.label(text=VERSION)


_CLASSES = (RT04_PG_settings, RT04_OT_action, VIEW3D_PT_rt04_workbench)


def register():
    registered = []
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        bpy.types.Scene.rt04_ui = PointerProperty(type=RT04_PG_settings)
        bpy.types.VIEW3D_MT_edit_mesh_context_menu.append(_patch_menu)
    except Exception:
        if RT04_PG_settings in registered and hasattr(bpy.types.Scene, "rt04_ui"):
            del bpy.types.Scene.rt04_ui
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    _trial.clear()
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(_patch_menu)
    del bpy.types.Scene.rt04_ui
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
