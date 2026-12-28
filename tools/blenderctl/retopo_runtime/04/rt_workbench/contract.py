"""Shared, strictly validated commands for the panel and the batch adapter."""
VERSION='0.4.0-dev'
KINDS=('protect','guide','locked','dense','bad')
ACTIONS={
    'start':('object','从当前网格的独立副本开始。支持静态网格和单个表面细分修改器的控制笼。'),
    'show':('which display','切换 source / candidate 和 solid / overlay / wire。'),
    'mark':('kind mode ids','保护和坏区用面号，主线、锁边、加密用边号。add/remove/replace/clear。'),
    'select':('kind','回选约束。后台保存选择，面板进入编辑模式。'),
    'generate':('policy','free 对照、zones 分区、guided 引导。创建独立几何候选。'),
    'ring':('segments diameter_mm','重排当前同轴件的段数并增减外径（毫米）。'),
    'repair':('','仅重做已选坏区，合并可配对三角面。保留未处理标记。'),
    'adopt':('','接收手调版本。点序或连接变化时清空索引约束。'),
    'back':('','恢复前一操作，保留较新候选。'),
    'inspect':('','复核图层、来源、手改状态和约束，不修改场景。'),
}
def check(condition,message):
    if not condition:raise ValueError(message)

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
    return action
