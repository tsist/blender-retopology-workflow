"""In-memory edit transactions. No stored substitute mesh or scene-scale override."""
import json
import numpy as np
import bpy
from . import native
from .source import need
from .evidence import key,capture,check

STATE='regrid_receipt'
_history={}


def uid(ctx,obj):
    return (ctx.scene.session_uid,obj.session_uid,obj.data.session_uid)


def active(ctx,obj):
    need(ctx.mode=='OBJECT' and obj is not None and ctx.active_object==obj and obj.select_get(),
         '请回到物体模式并选中本次结果')
    scene=ctx.scene
    layer=ctx.view_layer
    root=scene.collection
    live=layer.layer_collection
    need(len(scene.objects)==1 and tuple(obj.users_collection)==(root,) and
         not root.hide_render and not root.hide_viewport and not root.hide_select,
         '结果须单独直接位于当前场景根集合')
    need(len(scene.view_layers)==1 and layer.use and layer.use_solid and layer.use_pass_combined and
         not layer.material_override and not layer.world_override and live.collection==root and
         not live.exclude and not live.holdout and not live.indirect_only and not live.hide_viewport,
         '需要启用单一视图层且无覆盖')
    need(obj.visible_get() and not obj.hide_render and not obj.hide_select and
         not obj.is_holdout and not obj.is_shadow_catcher and not obj.holdout_get() and
         not obj.indirect_only_get() and all(getattr(obj,'visible_'+x) for x in
         ('camera','diffuse','glossy','shadow','transmission','volume_scatter')),
         '物体被遮盖或渲染可见性有改动')
    need(len(obj.users_scene)==1 and obj.users_scene[0]==ctx.scene and obj.data.users==1,
         '共享物体或网格不能作为独立手改结果')


def set_points(ctx,obj,points):
    obj.data.vertices.foreach_set('co',np.asarray(points,dtype='f').ravel())
    obj.data.update()
    ctx.view_layer.update()


def get(ctx):
    state=json.loads(ctx.scene.get(STATE,'{}'))
    need('base' in state and key(state['base']['facts'])==state['base']['id'],'找不到直出记录')
    return state


def write(ctx,state):
    ctx.scene[STATE]=json.dumps(state,ensure_ascii=True,allow_nan=False,separators=(',',':'),sort_keys=True)


def remember(ctx,obj,report,stamp):
    active(ctx,obj)
    base=report['identity']
    check(ctx,obj,base['facts']['recipe'],base)
    state=dict(base=base,code=stamp,current=None)
    write(ctx,state)
    arm(ctx,stamp)


def arm(ctx,stamp):
    state=get(ctx)
    need(state['code']==stamp,'插件已变化')
    obj=ctx.active_object
    active(ctx,obj)
    ref=state['current'] or state['base']
    check(ctx,obj,ref['facts']['recipe'],ref)
    pos=native.arrays(obj.data)[0]
    _history[uid(ctx,obj)]=[(ref,pos)]
    return '已记录手改前的位置，可开始编辑'


def ready(ctx,obj):
    return obj is not None and obj.type=='MESH' and uid(ctx,obj) in _history


def adjust(ctx,action,stamp):
    if action=='arm':
        return arm(ctx,stamp)
    state=get(ctx)
    need(state['code']==stamp,'插件已变化')
    obj=ctx.active_object
    active(ctx,obj)
    log=_history.get(uid(ctx,obj))
    need(log,'请先记录手改前位置')
    ref=state['current'] or state['base']
    recipe=ref['facts']['recipe']
    if action=='back':
        check(ctx,obj,recipe,ref)
        need(len(log)>1 and log[-1][0]['id']==ref['id'],'没有可回退的手改步骤')
        previous,p=log[-2]
        try:
            set_points(ctx,obj,p)
            check(ctx,obj,recipe,previous)
        except Exception:
            set_points(ctx,obj,log[-1][1])
            raise
        log.pop()
        state['current']=previous if previous['id']!=state['base']['id'] else None
        write(ctx,state)
        return '已恢复到上次接收前的位置'
    need(action=='adopt','未知手改操作')
    k=next((i for i,row in enumerate(log) if row[0]['id']==ref['id']),None)
    need(k is not None,'手改前状态已过期')
    new=capture(ctx,obj,recipe)
    need(new['id']!=ref['id'],'没有检测到移点')
    # Quads may choose another tessellation when vertices move.
    for field,val in ref['facts'].items():
        if field not in {'vertices','triangles'}:
            need(key(val)==key(new['facts'][field]),'只允许移点，连接、主环、折痕、单位或设置已变化')
    for level in range(3):
        p,q,t=native.evaluated(ctx,obj,level)
        native.structure(p,q,t,ref['stats']['chi'])
        need(len(q)==ref['stats']['F']*4**level,'细分层级异常')
    pos=native.arrays(obj.data)[0]
    del log[k+1:]
    log.append((new,pos))
    state['current']=new
    write(ctx,state)
    return '已接收移点，手改尺寸不沿用原件精度结论'
