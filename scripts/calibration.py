"""Generate a small original offline calibration fixture. No library data."""
from pathlib import Path
import bpy,sys,math
if (not bpy.app.background or bpy.app.online_access or '--disable-autoexec' not in sys.argv
        or '--' not in sys.argv or sys.argv.index('--') != len(sys.argv) - 2):
    raise RuntimeError('Use blenderctl.ps1 examples in a separate offline process')
dest = Path(sys.argv[-1])
if dest.suffix != '.blend' or dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
    raise ValueError('Provide a new .blend path in an existing directory')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
def ball(name,r,n):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=n,ring_count=n//2,radius=r)
    o=bpy.context.object;o.name=name;o.data.name=name
    return o
source=ball('Surface',.1,48)
draft=ball('Draft',.097,16)
base=ball('Character',.098,24)
base.shape_key_add(name='Basis')
smile=base.shape_key_add(name='Expression')
for v in smile.data:
    if v.co.z>.03:v.co.x+=.001
for o in (draft,base):
    g=o.vertex_groups.new(name='lower')
    g.add([v.index for v in o.data.vertices if v.co.z<-.05],1,'REPLACE')
draft.vertex_groups.clear()
smile.vertex_group='lower'
for v in smile.data:
    if v.co.z<-.05:v.co.y+=.002
draft.location.x=base.location.x=source.location.x=.015
s=bpy.context.scene
s.unit_settings.system='METRIC'
s.unit_settings.scale_length=1
bpy.context.view_layer.update()
if bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True) != {'FINISHED'}:
    raise RuntimeError('Could not save the practice file')
