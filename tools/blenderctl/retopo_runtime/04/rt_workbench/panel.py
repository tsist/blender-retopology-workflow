"""Chinese viewport controls. All mesh operations go through the shared core."""
import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .core import VERSION, execute, status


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
    "adopt": "以当前手调网格继续工作，旧配方需重新核对",
    "back": "回到上一工作版本",
}
_SKIP = {"SKIP_SAVE", "HIDDEN"}


class RT04_PG_settings(bpy.types.PropertyGroup):
    display: EnumProperty(name="显示", items=_DISPLAY, default="overlay")
    kind: EnumProperty(name="标记", items=_KINDS, default="protect")
    policy: EnumProperty(name="策略", items=_POLICIES, default="guided")
    segments: IntProperty(name="目标段数", default=72, min=3, max=8192)
    diameter_mm: FloatProperty(
        name="外径变化 (mm)", description="填直径变化量，正数放大，负数缩小。只改段数时填 0",
        default=0.0, precision=3, step=1,
    )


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

    @classmethod
    def description(cls, context, properties):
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
            request = self._request(context)
            result = execute(context, request)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        if self.action == "start":
            context.scene.rt04_ui.display = result.get("display", "overlay")
        elif self.action == "show":
            context.scene.rt04_ui.display = request["display"]
        self.report({"INFO"}, result.get("message") or _ACTIONS[self.action])
        return {"FINISHED"}


def _button(layout, text, action, *, pressed=None, **kwargs):
    extras = {} if pressed is None else {"depress": pressed}
    button = layout.operator(RT04_OT_action.bl_idname, text=text, **extras)
    button.action = action
    for key, value in kwargs.items():
        setattr(button, key, value)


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
            layout.label(text="回对象模式生成或返修", icon="INFO")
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
    except Exception:
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    del bpy.types.Scene.rt04_ui
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
