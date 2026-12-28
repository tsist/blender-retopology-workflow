"""Read-only check for exactly one workbench repair. No image or shader verdict."""
import sys
import json
import hashlib
from pathlib import Path
import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retopo_paths import KIT
sys.path.insert(0, str(KIT / "04"))
from rt_workbench.core import read, inspect
from rt_workbench.geometry import signature


def need(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    ctx = bpy.context
    state = read(ctx)
    need(state, '工作台未开始')
    live = inspect(ctx)
    need(not live['stale'] and not live['source_changed'], '有未接收的手改或来源变化')
    need(live['visible'] == 'candidate' and live['view']['candidate'] and
         not live['view']['source'], '请保存显示候选的文件')
    units = ctx.scene.unit_settings
    return state, (units.system, units.scale_length)


def cycle(q):
    q = tuple(q)
    i = q.index(min(q))
    return q[i:] + q[:i]


def props(obj):
    m = obj.data
    return (tuple(tuple(r) for r in obj.matrix_world),
            tuple((s.link, s.material.name if s.material else None) for s in obj.material_slots),
            m.uv_layers.active_index, tuple((l.name, l.active_render) for l in m.uv_layers))


def payload(m, f):
    return (f.material_index, f.use_smooth,
            {m.loops[i].vertex_index: tuple(l.uv[i].vector[:] for l in m.uv_layers)
             for i in f.loop_indices})


def identity(m, marks):
    result = {}
    for kind, ids in marks.items():
        faces = kind in ('protect', 'bad')
        pool = m.polygons if faces else m.edges
        need(all(0 <= i < len(pool) for i in ids), '标记越界')
        keys = {cycle(pool[i].vertices) for i in ids}
        need(len(keys) == len(ids), '标记重复')
        result[kind] = keys
    return result


def compare(before, after):
    a, b = before.data, after.data
    need(props(before) == props(after), '变换、材质槽或 UV 图层不同')
    need(len(a.vertices) == len(b.vertices) and
         all(v.co[:] == w.co[:] for v,w in zip(a.vertices, b.vertices)), '顶点坐标或点序变化')
    old = {cycle(f.vertices): f.index for f in a.polygons}
    new = {cycle(f.vertices): f.index for f in b.polygons}
    need(len(old) == len(a.polygons) and len(new) == len(b.polygons), '存在重复面')
    for q in old.keys() & new.keys():
        need(payload(a, a.polygons[old[q]]) == payload(b, b.polygons[new[q]]),
             f'原面 {old[q]} 的材质索引、平滑或面角 UV 有变化')
    removed, added = old.keys()-new.keys(), new.keys()-old.keys()
    need(added and len(removed) == 2*len(added) and all(len(q)==3 for q in removed),
         '并非成对合并三角面')
    diagonals, used = set(), set()
    for q in added:
        need(len(q)==4 and len(set(q))==4, '新面不是四边面')
        choices = []
        for r in (q, q[1:]+q[:1]):
            x,y = cycle(r[:3]), cycle(r[2:]+r[:1])
            if x in removed and y in removed:
                choices.append((x, y, cycle((r[0], r[2]))))
        need(len(choices)==1, '来源三角面不唯一或绕向变化')
        x,y,edge = choices[0]
        need(x not in used and y not in used, '同一三角面被重复合并')
        used.update((x,y))
        diagonals.add(edge)
        slot, smooth, uv = payload(b, b.polygons[new[q]])
        for t in (x,y):
            i, j, corners = payload(a, a.polygons[old[t]])
            need((i,j)==(slot,smooth) and all(uv[k]==v for k,v in corners.items()),
                 f'原面 {old[t]} 合并处材质、平滑或 UV 不连续')
    need({cycle(e.vertices) for e in a.edges} - diagonals ==
         {cycle(e.vertices) for e in b.edges} and len(diagonals)==len(added)
         and len(a.edges)-len(b.edges)==len(added), '非预期的边变化')
    return removed, len(added)


def verify(first, second):
    need(bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv,
         '需后台、离线且禁用自动执行')
    files = [Path(x).resolve(strict=True) for x in (first, second)]
    need(files[0]!=files[1] and all(p.suffix.lower()=='.blend' for p in files), '需两份独立工程')
    hashes = list(map(digest, files))
    old, units = load(files[0])
    need(old['current']['marks']['bad'], '前版未标坏区')
    new, units2 = load(files[1])
    need(units==units2 and all(old[k]==new[k] for k in ('source','original','scene','layer','version')),
         '来源、场景、图层、版本或单位不一致')
    last = new['last']
    need(new['revision']==old['revision']+1 and last['action']=='repair' and
         new['history']==(old['history']+[old['current']])[-24:], '不是从前版直接执行一次返修')
    obs = bpy.context.view_layer.objects
    prior = obs[old['current']['name']]
    active = obs[new['current']['name']]
    need(prior!=active and prior.get('rt04_id')==old['current']['id'] and
         signature(prior)==old['current']['stamp'], '历史候选已改变')
    left = identity(prior.data, old['current']['marks'])
    right = identity(active.data, new['current']['marks'])
    lost, pairs = compare(prior, active)
    bad = left['bad']
    need(lost<=bad and right==dict(left, bad=bad-lost), '区外面或标记变化')
    kept = len(prior.data.polygons)-len(lost)
    need((pairs,kept,len(right['bad']))==(last['pairs'],last['unchanged'],last['remaining']),
         '实测与工作台计数不一致')
    need(list(map(digest, files))==hashes, '读取期间文件变化')
    return dict(ok=True, before_sha256=hashes[0], after_sha256=hashes[1],
                before_faces=len(prior.data.polygons), after_faces=len(active.data.polygons),
                pairs=pairs, outside_faces=len(prior.data.polygons)-len(bad), unchanged_faces=kept,
                remaining=len(right['bad']), protected=len(right['protect']), locked=len(right['locked']),
                vertices=len(active.data.vertices), uv_layers=len(active.data.uv_layers),
                material_slots=len(active.material_slots))


if __name__=='__main__':
    try:
        report = verify(*sys.argv[sys.argv.index('--')+1:])
    except Exception as exc:
        print('RTCOMPARE '+json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=True), flush=True)
        raise
    print('RTCOMPARE '+json.dumps(report, ensure_ascii=True), flush=True)
