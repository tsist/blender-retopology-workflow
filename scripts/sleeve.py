"""A small independent practice model with a through bore. No external resources."""
from pathlib import Path
import sys,bpy,math
from mathutils import Vector
if (not bpy.app.background or bpy.app.online_access or '--disable-autoexec' not in sys.argv
        or '--' not in sys.argv or sys.argv.index('--') != len(sys.argv) - 2):
    raise RuntimeError('Use blenderctl.ps1 examples in a separate offline process')
dst = Path(sys.argv[-1])
if dst.suffix != '.blend' or dst.exists() or dst.is_symlink() or not dst.parent.is_dir():
    raise ValueError('Provide a new .blend path in an existing directory')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene
s.unit_settings.system='METRIC'
s.unit_settings.length_unit='MILLIMETERS'
profile=[(20,-6),(20,5),(19,6),(14,6),(13,5),(13,-6),(14,-7),(19,-7)]
n=32
vs=[(.001*r*math.cos(math.tau*j/n),.001*r*math.sin(math.tau*j/n),.001*z) for r,z in profile for j in range(n)]
faces=[]
for i in range(len(profile)):
    for j in range(n):
        a,b=i*n+j,i*n+(j+1)%n
        c,d=(b+n)%len(vs),(a+n)%len(vs)
        faces.extend([(a,b,c),(a,c,d)])
m=bpy.data.meshes.new('Sleeve cage')
m.from_pydata(vs,[],faces)
m.update()
assert not m.validate()
o=bpy.data.objects.new('Sleeve',m)
s.collection.objects.link(o)
for e in m.edges:e.use_edge_sharp=(e.vertices[0]//n==e.vertices[1]//n)
o.select_set(True)
bpy.context.view_layer.objects.active=o
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            v=area.spaces.active
            v.clip_start=.0001
            v.region_3d.view_rotation=Vector((-.5,1,-.6)).to_track_quat('-Z','Y')
            v.region_3d.view_distance=.072
            v.region_3d.view_perspective='ORTHO'
            v.overlay.show_floor=v.overlay.show_cursor=False
if bpy.ops.wm.save_as_mainfile(filepath=str(dst),compress=True) != {'FINISHED'}:
    raise RuntimeError('Could not save the practice file')
