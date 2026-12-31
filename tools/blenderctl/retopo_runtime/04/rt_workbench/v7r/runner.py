"""Two-process offline entry. The caller publishes only after re-reading the actual project."""
from pathlib import Path
import json,sys,time,hashlib
import bpy
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rt_workbench.regrid.source import need
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ctx=bpy.context
    env=dict(build=bpy.app.build_hash.decode(),numpy=np.__version__,numpy_file=str(Path(np.__file__).resolve()))
    need(bpy.app.background and bpy.app.version==(5,3,0) and env['build']=='02f0899d78e3' and
         env['numpy']=='2.3.4' and Path(env['numpy_file']).is_relative_to(Path(bpy.app.binary_path).parent/'5.3/python'),
         'unexpected host')
    args=sys.argv[sys.argv.index('--')+1:]
    if args==['host']:return env
    from rt_workbench.v7r import sync
    mode,src,dst,options=args
    path,dest,options=Path(src),Path(dst),json.loads(options)
    ctx.preferences.filepaths.save_version=0
    need(digest(path)==options['sha256'],'source changed')
    if mode=='build':
        need(not bpy.data.filepath and not any(dest.iterdir()),'need an empty offline session')
        bpy.ops.wm.read_factory_settings(use_empty=True)
        original=ctx.scene
        state=sync.create(ctx,path,options)
        bpy.data.scenes.remove(original)
        return sync.publish(ctx,state,dest,source_path=path)
    need(mode=='check' and dest/'Levels.blend'==Path(bpy.data.filepath),'wrong input')
    start=time.monotonic()
    report=sync.validate(ctx,dest)
    need(report['options']==options and report['source']['sha256']==digest(path),'stale source')
    result=dict(reopened=True,accepted=False,partial=report['partial'],master=report.get('master'),
        levels=[dict(label=row['label'],V=row['export']['V'],T=row['export']['T'],runtime_V=row['export']['runtime_V'],
            sha256=row['export']['sha256']) for row in report['levels']],
        failures=report['failures'],revision=report['revision'],manifest=digest(dest/'manifest.json'),
        blend=report['blend'],check_seconds=time.monotonic()-start)
    sync.write(dest/'audit.json',result)
    return result
if __name__=='__main__':
    print('RTV7R '+json.dumps(main(),allow_nan=False),flush=True)
