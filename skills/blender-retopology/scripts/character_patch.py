"""Read saved repair_region and pins (index arrays) and compare unchanged data.
Run in offline Blender. Never saves a blend. Only writes a new request on explicit --request.
"""
import argparse, sys, json, math
from pathlib import Path
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
sys.dont_write_bytecode=True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retopo_paths import ROOT, KIT
sys.path.insert(0,str(KIT))
from worker import get,signature,indices,need
from appearance_guard import expression
p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('mesh')
p.add_argument('target')
p.add_argument('--region',default='repair_region')
p.add_argument('--locks',default='pins')
p.add_argument('--request',type=Path)
p.add_argument('--radius-mm',type=float)
p.add_argument('--map',type=int,nargs=2,metavar=('FROM','TO'))
p.add_argument('--compare',type=Path)
p.add_argument('--candidate')
p.add_argument('--anchors',action='store_true',help='Only for a prechecked, single, aligned target layer and an explicit slot map')
p.add_argument('--limit-mm',type=float,help='Require lower p95 and a result below this value')
args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
need(not args.anchors or (args.request and args.map),'Anchors require --request and --map')
need(args.limit_mm is None or (args.compare and math.isfinite(args.limit_mm) and args.limit_mm>0),'A limit needs --compare and positive mm')
def read(path):
    f=path.resolve(strict=True)
    need(f.suffix.lower()=='.blend' and f.is_relative_to(ROOT),'Expected project .blend')
    bpy.ops.wm.open_mainfile(filepath=str(f),load_ui=False,use_scripts=False)
    need(bpy.context.scene.unit_settings.scale_length==1,'Use metres')
def ids(obj,attribute):
    if attribute not in obj:return indices(attribute,obj)
    data=obj[attribute]
    need(isinstance(data,str) or hasattr(data,'to_list'),'Expected point array or JSON list')
    result=json.loads(data) if isinstance(data,str) else data.to_list()
    need(type(result)==list,'Expected explicit point list')
    return indices(result,obj)
def marks(obj):
    def kind(name):
        return type(obj[name]).__name__ if name in obj else 'group'
    return tuple((key,kind(key),tuple(ids(obj,key))) for key in (args.region,args.locks))
def coords(o):
    x=np.empty((len(o.data.vertices),3),'f')
    o.data.vertices.foreach_get('co',x.ravel())
    return x
def stack(o):
    return [block(k) for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else []
def block(k):
    a=np.empty((len(k.data),3),'f')
    k.data.foreach_get('co',a.ravel())
    return a
def rmsurface(o,sel):
    d=np.array([tree.find_nearest(o.matrix_world@o.data.vertices[i].co)[3]*1000 for i in sel])
    return dict(p95=round(float(np.percentile(d,95)),6),maximum=round(float(d.max()),6))
need(not bpy.app.online_access and '--disable-autoexec' in sys.argv,'Require --offline-mode --disable-autoexec')
read(args.source)
o=get(args.mesh); t=get(args.target)
need(o!=t and not t.modifiers and not t.data.shape_keys,'Expected a separate static reference')
sel=ids(o,args.region);fixed=ids(o,args.locks)
if args.compare:expected_marks,expected_expression=marks(o),expression(o)
move=sorted(set(sel)-set(fixed));need(move,'No movable vertices')
mp=args.map
faces=[tuple(p.vertices) for p in t.data.polygons if not mp or p.material_index==mp[1]]
need(faces,'No mapped target faces')
tree=BVHTree.FromPolygons([t.matrix_world@v.co for v in t.data.vertices],faces)
old=signature(o); pre=coords(o); matrix=np.array(o.matrix_world)
target_matrix=np.array(t.matrix_world); target_sig=signature(t)
before=rmsurface(o,move)
keys=stack(o) if args.compare else []
report=dict(mesh=o.name,movable=len(move),protected=len(pre)-len(move),before_mm=before,
            slots=[],
            keys=old['keys'],weighted=any(v.groups for v in o.data.vertices),modifiers=[m.type for m in o.modifiers])
active=set(move)
report['slots']=sorted({p.material_index for p in o.data.polygons if active.intersection(p.vertices)})
if args.request:
    need(not args.compare and args.radius_mm and math.isfinite(args.radius_mm) and args.radius_mm>0,'Supply positive --radius-mm separately from compare')
    request=dict(action='fit' if mp else 'refit',object=o.name,target=t.name,editable=sel,fixed=fixed,max_distance=args.radius_mm/1000)
    if mp:request.update(material_map={str(mp[0]):mp[1]})
    else:need(not (report['weighted'] or old['keys'] or o.modifiers or o.parent or o.animation_data),'Refit needs an unbound static draft')
    if args.anchors:
        need(report['slots']==[mp[0]],'Anchor mode requires a single source slot')
        normal=o.matrix_world.to_3x3().inverted().transposed()
        marks={}
        for i in move:
            v=o.data.vertices[i]
            hit,n,_,d=tree.find_nearest(o.matrix_world@v.co)
            need(hit is not None and 1000*d<=args.radius_mm and n.dot((normal@v.normal).normalized())>.8,
                 f'Cross-layer or out-of-bounds anchor {i}')
            marks[str(i)]=list(hit)
        request.update(landmarks=marks)
    dest=args.request.resolve()
    need(dest.suffix=='.json' and any(dest.is_relative_to(ROOT/s) for s in ['work','runtime/audit']), 'New project request only')
    with dest.open('x',encoding='utf8') as f:json.dump(request,f,ensure_ascii=False,allow_nan=False)
    report['request']=str(dest)
if args.compare:
    read(args.compare)
    o=get(args.candidate or args.mesh)
    new=signature(o)
    t=get(args.target)
    actual=signature(t)
    need(all(v==actual[k] for k,v in target_sig.items() if k not in ('visible','renders')) and np.array_equal(target_matrix,np.array(t.matrix_world)),'Reference changed')
    need(np.array_equal(matrix,np.array(o.matrix_world)),'Transform changed')
    for k in ('verts','faces','topo','keys','weights','masks','assignments','uvs','appearance'):
        need(old[k]==new[k],f'Drift: {k}')
    need(marks(o)==expected_marks,'Drift: region or locks')
    need(expression(o)==expected_expression,'Drift: shape settings')
    changed=set(np.where((coords(o)!=pre).any(axis=1))[0].tolist())
    need(changed and changed<=active,'No change or unexpected edit')
    need(o.visible_get() and new['renders'],'Result hidden')
    protected=sorted(set(range(len(pre)))-active)
    offset=coords(o).astype(float)-pre
    peak=0.
    for src,dst in zip(keys,stack(o),strict=True):
        need(np.array_equal(src[protected],dst[protected]),'Changed protected shape key')
        e=np.linalg.norm((dst.astype(float)-src-offset)@matrix[:3,:3].T,axis=1)
        peak=max(peak,float(e.max()))
        need(peak<=1e-6,'Relative pose changed')
    report['peak_key_residual_mm']=peak*1000
    report.update(after_mm=rmsurface(o,move),moved=len(changed),outside=0)
    if args.limit_mm is not None:
        need(report['after_mm']['p95']<min(args.limit_mm,before['p95']),f'P95 target missed: {report}')
print('PATCH '+json.dumps(report,ensure_ascii=False))
