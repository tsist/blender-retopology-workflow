# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only material/UV inventory for a local .blend; no caller-selected code."""
import json, sys, hashlib
from pathlib import Path
import bpy
sys.dont_write_bytecode = True
worker_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(worker_dir))
try:
    import surface06, uv06
finally:
    sys.path.pop(0)
for module in (surface06, uv06, uv06.metrics):
    if Path(module.__file__).resolve().parent != worker_dir:
        raise RuntimeError("Conflicting appearance module " + module.__name__)

def run(src,key,name):
    path=Path(src)
    if path.suffix.lower()!='.blend' or not path.is_file():
        raise ValueError('A local .blend is required')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=key.lower(): raise ValueError('Input revision changed')
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    o=bpy.context.scene.objects.get(name)
    if o is None or o.type!='MESH': raise ValueError('Named mesh not found')
    bpy.context.view_layer.update()
    ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    inventory=surface06.inspect(o)
    layer=inventory['render_uv']
    size=max([x['size'][0] for x in inventory['images'].values()]+[1])
    result=dict(scope='One visible mesh, active render UV of the current evaluated surface. Separate material atlases and explicit UV routes need individual review.',
                object=name,sha256=key,material=inventory,groups=len(o.vertex_groups),
                shape_keys=bool(o.data.shape_keys),modifiers=[m.type for m in o.modifiers],
                layers=[u.name for u in o.data.uv_layers],shared_mesh=o.data.users>1,
                uv=uv06.check(ev,layer,size) if layer else dict(ok=False,reason='No active render UV'))
    print('RT06 '+json.dumps(result,ensure_ascii=True,allow_nan=False),flush=True)
if __name__=='__main__':run(*sys.argv[-3:])
