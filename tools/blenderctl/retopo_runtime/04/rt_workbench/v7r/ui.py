"""Manual edit commit invokes the complete runtime refresh and publication."""
from pathlib import Path
import bpy,uuid
from . import sync

class RT04_OT_v7r_publish(bpy.types.Operator):
    bl_idname='rt04.v7r_publish'
    bl_label='提交母版并同步全部 LOD'
    restore:bpy.props.BoolProperty(default=False)
    def execute(self,context):
        try:
            dest=Path(bpy.data.filepath).resolve(strict=True).parent.parent/('revision-'+uuid.uuid4().hex)
            if self.restore:sync.undo(context,dest)
            else:sync.commit(context,None,dest)
            self.report({'INFO'},str(dest))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

class RT04_PT_v7r_game(bpy.types.Panel):
    bl_label='重拓扑 V7R · 游戏资产'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Retopo'
    @classmethod
    def poll(cls,context):return sync.FIELD in context.scene and context.scene.name=='MASTER'
    def draw(self,context):
        layout=self.layout
        layout.label(text='派生级已过期' if context.scene.get('v7r_dirty') else '提交后将另存新工程')
        layout.operator(RT04_OT_v7r_publish.bl_idname)
        layout.operator(RT04_OT_v7r_publish.bl_idname,text='撤回一次并同步').restore=True
classes=[RT04_OT_v7r_publish,RT04_PT_v7r_game]
