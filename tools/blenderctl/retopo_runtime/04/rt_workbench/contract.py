"""Shared, strictly validated commands for the panel and the batch adapter."""
from math import isfinite

VERSION='0.4.0-dev'
PATCH_FIELDS='faces seed_face angle_deg mode axis sides rows size_mm avoid_edges avoid_faces avoid_points clearance_mm max_error_mm carry_crease limit'
KINDS=('protect','guide','locked','dense','bad')
ACTIONS={
    'start':('object','从当前网格的独立副本开始。支持静态网格和单个表面细分修改器的控制笼。'),
    'show':('which display','切换 source / candidate 和 solid / overlay / wire。'),
    'mark':('kind mode ids','保护和坏区用面号，主线、锁边、加密用边号。add/remove/replace/clear。'),
    'select':('kind','回选约束。后台保存选择，面板进入编辑模式。'),
    'generate':('policy','free 对照、zones 分区、guided 引导。创建独立几何候选。'),
    'ring':('segments diameter_mm','重排当前同轴件的段数并增减外径（毫米）。'),
    'repair':('','仅重做已选坏区，合并可配对三角面。保留未处理标记。'),
    'patch_preview':(PATCH_FIELDS,'只读比稿。指定 faces、seed_face 或已标坏区，按 rows 或 size_mm 重铺，按避让距离和面形排序。rim_fit 只预览 rim 控制笼。'),
    'patch_apply':(PATCH_FIELDS+' token choice','原样重放预览参数，校验 token 后按编号 choice 接收一个新候选，可退回。rim_fit 在此步验收二级细分和几何节点贴合，超限拒绝。'),
    'adopt':('','接收手调版本。点序或连接变化时清空索引约束。'),
    'back':('','恢复前一操作，保留较新候选。'),
    'inspect':('','复核图层、来源、手改状态和约束，不修改场景。'),
}
def check(condition,message):
    if not condition:raise ValueError(message)

def validate_patch(req):
    def number(x):
        return type(x) in (int,float) and abs(x)<1e15 and isfinite(x)
    def ids(seq):
        return type(seq) is list and 0<len(seq)<=250000 and all(type(i) is int and i>=0 for i in seq)
    def point(v):
        return type(v) is list and len(v)==3 and all(number(x) for x in v)
    mode=req.get('mode','auto')
    check(mode in ('auto','strip','transition','rim','rim_fit','faceted'),'mode 应为 auto、strip、transition、rim、rim_fit 或 faceted')
    if mode in ('rim','rim_fit','faceted'):
        check('sides' not in req and not req.get('carry_crease'),'不要对轮廓重铺指定 sides 或 carry_crease')
        check(number(req.get('max_error_mm',.01)) and req.get('max_error_mm',.01)<=.01,'轮廓重铺偏差上限为 0.01 mm')
    if mode=='faceted':
        check(req.get('rows',3)==3 and 'size_mm' not in req,'分面精铺限定三排主环，请省略 size_mm')
    if mode in ('rim','rim_fit'):
        check('axis' not in req,'环台轴线从轮廓推断，不指定 axis')
    check(not ('faces' in req and 'seed_face' in req),'faces 与 seed_face 只能指定一个')
    for key in ('faces','avoid_edges','avoid_faces'):
        if key in req:check(ids(req[key]) and len(set(req[key]))==len(req[key]),f'{key} 须为非空且不重复的编号数组')
    if 'seed_face' in req:check(ids([req['seed_face']]),'seed_face 需要起始面编号')
    if 'angle_deg' in req:
        check('seed_face' in req and number(req['angle_deg']) and 0<req['angle_deg']<180,'angle_deg 只用于种子扩选，须在 0 到 180 度之间')
    if 'axis' in req:check(point(req['axis']) and any(req['axis']),'axis 需要非零世界方向')
    if 'sides' in req:
        v=req['sides']
        check(type(v) is list and len(v)==2 and all(ids(row) and len(row)>1 for row in v),'sides 需要两条同向边链的点号')
        check(req.get('mode')!='strip','指定 sides 时请使用 transition 或 auto')
    check(not ('size_mm' in req and 'rows' in req),'排数与目标边长只选一个')
    if 'carry_crease' in req:check(type(req['carry_crease']) is bool,'carry_crease 需要布尔值')
    for key in ('size_mm','clearance_mm','max_error_mm'):
        if key in req:check(number(req[key]) and req[key]>0,f'{key} 必须是正数，单位毫米')
    for key,maximum in [('rows',512),('limit',8)]:
        if key in req:check(type(req[key]) is int and 1<=req[key]<=maximum,f'{key} 须为 1 到 {maximum} 的整数')
    if 'avoid_points' in req:
        v=req['avoid_points']
        check(type(v) is list and 1<=len(v)<=1024 and all(point(p) for p in v),'avoid_points 需要世界坐标点数组，单位米')
    if req['action']=='patch_apply':
        check(type(req.get('choice')) is int and 0<=req['choice']<req.get('limit',3),'需要预览返回的 choice 编号')
        check(isinstance(req.get('token'),str) and len(req['token'])==64,'需要本次预览的 token')

def validate(req):
    check(type(req) is dict,'操作须为对象')
    action=req.get('action')
    check(type(action) is str and action in ACTIONS,'未知操作')
    extra=set(req)-{'action','expected'}-set(ACTIONS[action][0].split())
    check(not extra,'未知参数 '+str(sorted(extra)))
    if 'expected' in req:check(isinstance(req['expected'],str) and len(req['expected'])==64,'无效状态签名')
    if action in {'mark','select'}:check(req.get('kind') in KINDS,'未知约束')
    if action=='mark':
        check(req.get('mode','add') in ('add','replace','remove','clear'),'未知标记方式')
        if 'ids' in req:check(type(req['ids']) is list and all(type(i) is int and i>=0 for i in req['ids']),'编号须为非负整数数组')
    if action=='show':
        check(req.get('which') in ('source','candidate'),'请指定 source 或 candidate')
        check(req.get('display','overlay') in ('solid','wire','overlay'),'未知显示方式')
    if action=='start':check(isinstance(req.get('object'),str) and req['object'],'请指定网格')
    if action=='ring':
        check(type(req.get('segments')) is int and 3<=req['segments']<=8192,'段数须为 3 至 8192 的整数')
        check(type(req.get('diameter_mm',0)) in (float,int) and abs(req.get('diameter_mm',0))<1e7,'外径增量无效')
    if action=='generate':check(req.get('policy','guided') in ('free','zones','guided'),'未知策略')
    if action.startswith('patch_'):validate_patch(req)
    return action
