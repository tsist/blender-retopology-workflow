"""Load an isolated, session-only workbench. Never write user preferences."""
import bpy,sys
from mathutils import Vector
from pathlib import Path
sys.dont_write_bytecode=True
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home))
import rt_workbench
assert '--factory-startup' in sys.argv and '--disable-autoexec' in sys.argv and not bpy.app.online_access
assert bpy.app.version==(5,3,0)
bpy.context.preferences.filepaths.save_version=0
bpy.context.preferences.filepaths.use_auto_save_temporary_files=False
bpy.context.preferences.use_preferences_save=False
bpy.context.preferences.view.show_splash=False
bpy.context.preferences.view.language='zh_HANS'
bpy.context.preferences.view.use_translate_interface=True
rt_workbench.register()
sys.path.insert(0,str(home.parent))
import person_panel
person_panel.register()
target=Path(sys.argv[sys.argv.index('--')+1]).resolve()
assert not target.exists() and target.suffix.lower()=='.blend'
assert bpy.ops.wm.save_as_mainfile(filepath=str(target),compress=True,relative_remap=True)=={'FINISHED'}
tries=0
def sidebar():
    global tries
    tries+=1
    win=bpy.context.window_manager.windows[0]
    area=max((a for a in win.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width*a.height,default=None)
    if not area:return None
    with bpy.context.temp_override(window=win,area=area,region=next(r for r in area.regions if r.type=='WINDOW')):
        region=next(r for r in area.regions if r.type=='UI')
        view=area.spaces.active
        view.show_region_ui=True
        obj=bpy.context.active_object
        if tries==1 and obj and obj.type=='MESH' and obj.visible_get():
            span=max(obj.dimensions)
            rv=view.region_3d
            if span>0 and rv.view_distance>5*span:
                center=obj.matrix_world@(sum((Vector(p) for p in obj.bound_box),Vector())/8)
                rotation=Vector((-.56,1.,-.5)).to_track_quat('-Z','Y')
                rv.view_rotation=rotation
                rv.view_location=center+rotation@Vector((.16*span,0,0))
                rv.view_distance=1.65*span
                rv.view_perspective='ORTHO'
                view.clip_start=min(view.clip_start,span*.005)
                view.overlay.show_floor=view.overlay.show_axis_x=view.overlay.show_axis_y=False
                view.overlay.show_cursor=False
        area.tag_redraw()
        if tries>1:
            try:region.active_panel_category='重拓扑'
            except (AttributeError,RuntimeError,TypeError) as exc:print('Sidebar:',exc)
    return .27 if tries<3 else None
if not bpy.app.background:bpy.app.timers.register(sidebar,first_interval=.35)
