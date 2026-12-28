"""Small, single-part adapters for an isolated Blender worker, no file I/O."""
from pathlib import Path
import sys
import bpy

_lab = Path(__file__).resolve().parents[1] / '04'
if 'rt_workbench' in sys.modules and not Path(sys.modules['rt_workbench'].__file__).resolve().is_relative_to(_lab):
    raise ImportError('unexpected workbench version')
sys.path.insert(0, str(_lab))
from rt_workbench import core, geometry
from rt_workbench.contract import check, validate
from candidates import Request, build as rebuild


def _peers(source, output=None):
    """Fingerprint original meshes, including other hidden variants in the same scene."""
    rows = []
    ctx = bpy.context
    for ob in ctx.scene.objects:
        if ob in (source, output):
            continue
        view = None
        if ctx.view_layer.objects.get(ob.name) == ob:
            view = (ob.hide_get(), ob.visible_get(), ob.select_get())
        stamp = geometry.signature(ob) if ob.type == 'MESH' else None
        rows.append((ob.name, ob.type, stamp, [list(row) for row in ob.matrix_world],
                     ob.hide_viewport, ob.hide_render, view))
    return dict(count=len(rows), digest=geometry.sha(sorted(rows)))


def _guided(obj, progress):
    ctx = bpy.context
    with geometry.raw(ctx, obj) as (raw, plan):
        progress('part_plan', 30)
        request = Request(plan.version, plan.config, policy='guided',
                          mm_per_unit=1000 * ctx.scene.unit_settings.scale_length)
        out, r = rebuild(raw, plan, request, name='RT Draft')
    audit = r['quality']
    return out, dict(issues=r['issues'], alerts=audit['alerts'], lost=len(r['lost_edges']),
                     operations=r['operation_counts'], scope='geometry only',
                     max_mm={k:audit[k]['max_mm'] for k in ('source_to_candidate', 'candidate_to_source')})


def build(obj, options, progress):
    """Run on a disposable worker scene. On error/cancellation the caller discards that scene."""
    ctx = bpy.context
    check(ctx.mode == 'OBJECT', '请先退出编辑模式并保存工作副本')
    ctx.view_layer.update()
    geometry.ensure_static(ctx, obj)
    check(obj.visible_get() and not obj.hide_select, '请先显示源物体并允许选择')
    check(len(obj.data.polygons) <= 250000, '常规路径上限 25 万面，请用高密度路径')
    route = options.get('route')
    check(route in ('guided', 'ring', 'repair'), '未知的常规件处理方式')
    allowed = {'route', 'segments', 'diameter_mm'} if route == 'ring' else {'route'}
    check(not (set(options) - allowed), '常规件参数不匹配')
    check(route == 'repair' or not core.read(ctx), '工作台已在接续中，不能跳过原有约束')
    check(ctx.scene.unit_settings.scale_length > 0, '无效的场景单位')
    progress('part_snapshot', 8)
    source_stamp = geometry.signature(obj)
    peers = _peers(obj)
    progress('part_start', 16)
    if route == 'repair':
        original = core.inspect(ctx)
        check(not original.get('stale', True) and original['candidate'] == obj.name
              and original['visible'] == 'candidate' and original['view']['active'] == obj.name,
              '请在工作台接续手调，并选中当前候选')
        check(original['counts']['bad'] > 0, '请先标出需要返修的面')
        selected = [other for other in ctx.selected_objects if other != obj]
        progress('part_repair', 28)
        action = core.execute(ctx, {'action':'repair', 'expected':original['token']})
        out = ctx.active_object
        for other in selected:
            other.select_set(True)
        info = dict(action['result'], token=core.inspect(ctx)['token'], marked=original['counts']['bad'])
    else:
        if route == 'guided':
            out, info = _guided(obj, progress)
        else:
            req = dict(action='ring', segments=options.get('segments'),
                       diameter_mm=options.get('diameter_mm', 0.0))
            validate(req)
            progress('part_ring', 30)
            out, _, info = geometry.ring(ctx, obj, geometry.blank(), req)
        obj.select_set(False)
        obj.hide_set(True)
        out.hide_set(False)
        out.show_wire = True
        out.show_all_edges = True
        out.select_set(True)
        ctx.view_layer.objects.active = out
    progress('part_check', 78)
    ctx.view_layer.update()
    report = dict(route=route, source=obj.name, output=out.name, source_stamp=source_stamp,
                  output_stamp=geometry.signature(out), peers=peers, source_faces=len(obj.data.polygons),
                  faces=len(out.data.polygons), quads=sum(p.loop_total == 4 for p in out.data.polygons),
                  result=info)
    verify(obj, out, report)
    progress('part_checked', 88)
    return out, report


def verify(source, output, report):
    """Re-check the real source, candidate and neighbours in the saved result scene."""
    ctx = bpy.context
    ctx.view_layer.update()
    for key, ob in [('source', source), ('output', output)]:
        check(ob and ob.name == report[key] and ctx.scene.objects.get(ob.name) == ob
              and ob.type == 'MESH', '结果中的版本或对象不匹配')
        check(geometry.signature(ob) == report[key + '_stamp'], '零件或结果几何已变化')
    check(source.data != output.data and output.data.users == 1, '结果网格必须独立')
    check(not source.visible_get() and output.visible_get() and output.hide_render
          and ctx.active_object == output and output.select_get(), '实际可见性或活动版本不匹配')
    check(report['peers'] == _peers(source, output), '其他零件、位置或显示发生变化')
    mesh = output.data
    check(report['faces'] == len(mesh.polygons) and report['source_faces'] == len(source.data.polygons)
          and report['quads'] == sum(p.loop_total == 4 for p in mesh.polygons), '几何统计不匹配')
    result = dict(faces=len(mesh.polygons), quads=report['quads'],
                  unchanged_peers=report['peers']['count'], source_unchanged=True)
    info = report['result']
    if report['route'] in ('guided', 'repair'):
        # Both routes run without splitting, so every original vertex must be preserved.
        check(len(source.data.vertices) == len(mesh.vertices) and all(
            tuple(v.co) == tuple(w.co) for v,w in zip(source.data.vertices, mesh.vertices)),
            '原始顶点位置或点序变动')
        result['preserved_vertices'] = len(mesh.vertices)
    if report['route'] == 'repair':
        state = core.inspect(ctx)
        history = core.read(ctx)['history']
        check(not state['stale'] and state['token'] == info['token'] and state['candidate'] == output.name
              and history and history[-1]['name'] == source.name
              and history[-1]['stamp'] == report['source_stamp'], '工作台手调历史无法恢复')
        bad = set(history[-1]['marks']['bad'])
        check(len(bad) == info['marked'] == 2 * info['pairs'] + state['counts']['bad']
              and len(source.data.polygons) - len(mesh.polygons) == info['pairs'], '返修数量不符')
        loops = {geometry.cycle(p) for p in mesh.polygons}
        check(all(geometry.cycle(p) in loops for p in source.data.polygons if p.index not in bad),
              '返修范围外面连接发生变化')
        result.update(unchanged_outside=len(source.data.polygons) - len(bad), can_back=True)
    elif report['route'] == 'ring':
        n = info['segments']
        check(output.get('rt04_segments') == n and report['faces'] == report['quads'] == n * len(info['bands'])
              and len(output.modifiers) == 1 and output.modifiers[0].type == 'SUBSURF'
              and output.modifiers[0].levels == output.modifiers[0].render_levels == 2, '圆环面带或细分异常')
        result.update(segments=n, bands=len(info['bands']))
    elif report['route'] == 'guided':
        check(not info['lost'] and 'rt_review' in mesh.attributes, '分区边界或审看标记丢失')
        result['alerts'] = info['alerts']
    else:
        raise ValueError('未知零件处理方式')
    return result
