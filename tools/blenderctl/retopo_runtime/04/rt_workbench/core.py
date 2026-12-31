"""Single action dispatcher for bpy operators and headless jobs."""
import json,uuid
import bpy,bmesh
from .contract import VERSION,check,validate
from .geometry import (packed,sha,blank,topology,signature,ensure_static,
                       clone,dispose,generate,repair,ring,fitted)
KEY='rt04_workbench'
FACE={'protect','bad'}

def read(ctx):
    raw=ctx.scene.get(KEY)
    if not raw:return None
    state=json.loads(raw)
    check(state['version']==VERSION,'请用同版工作台打开')
    check(state['layer']==ctx.view_layer.name and state['scene']==ctx.scene.name,'请切回创建工作台的场景和视图层')
    return state

def status(ctx):
    s=read(ctx)
    if not s:return {}
    cur=s['current']
    item=ctx.view_layer.objects.get(cur['name'])
    return dict(source=s['source'],candidate=cur['name'],visible=s['visible'],display=s['display'],
                revision=s['revision'],counts={k:len(v) for k,v in cur['marks'].items()},
                stale=not item or item.get('rt04_id')!=cur['id'] or item.data.users!=1,
                segments=cur['segments'],can_back=bool(s['history']))

def getpair(ctx,s):
    check(s is not None,'请先选择网格并开始')
    src=ctx.view_layer.objects.get(s['source'])
    cur=s['current']
    obj=ctx.view_layer.objects.get(cur['name'])
    ensure_static(ctx,src);ensure_static(ctx,obj)
    check(obj.get('rt04_id')==cur['id'] and obj.data.users==1 and obj!=src,
          '候选已切换或网格被共享，请从实际手改件重新开始')
    return src,obj

def inspect(ctx):
    state=read(ctx)
    if not state:return dict(version=VERSION,message='未开始',revision=0)
    a,b=getpair(ctx,state)
    src_ok=signature(a)==state['original']
    out=status(ctx)
    live=signature(b)
    displayed=a if state['visible']=='source' else b
    observed=dict(source=a.visible_get(),candidate=b.visible_get(),active=ctx.active_object.name if ctx.active_object else None,
        display='wire' if displayed.display_type=='WIRE' else 'overlay' if displayed.show_wire else 'solid')
    selected={}
    for name,seq in [('vertices',b.data.vertices),('edges',b.data.edges),('faces',b.data.polygons)]:
        ids=[x.index for x in seq if x.select]
        selected[name]=dict(count=len(ids),first=ids[:12],digest=sha(ids))
    out.update(view=observed,selection=selected)
    out.update(source_changed=not src_ok,stale=(not src_ok or live!=state['current']['stamp']),geometry=live,
               version=VERSION,token=sha(state),faces=len(b.data.polygons),vertices=len(b.data.vertices),
               edges=len(b.data.edges),marks=state['current']['marks'],last=state.get('last',{}))
    current=state['current']
    if 'fit_result' in current and b.visible_get() and b.mode=='OBJECT' and not out['stale']:
        from .surface_fit import result_digest
        try:
            out['stale']=result_digest(ctx,b)!=current['fit_result']
        except ValueError as exc:
            out.update(stale=True,message=str(exc))
            return out
    out['message']='检测到手改或求值变化，旧操作已停用' if out['stale'] else '已核对工作版本'
    return out

def snapshot(obj,marks,segments=0):
    uid=uuid.uuid4().hex
    obj['rt04_id']=uid
    return dict(name=obj.name,id=uid,stamp=signature(obj),topology=topology(obj.data),marks=marks,segments=segments)

def visible(ctx,s,which,display):
    src,draft=getpair(ctx,s)
    other,item=(draft,src) if which=='source' else (src,draft)
    if ctx.mode=='EDIT_MESH':
        check(len(ctx.objects_in_mode)==1 and ctx.active_object in (src,draft),'请先退出其他物体编辑模式')
        bpy.ops.object.mode_set(mode='OBJECT')
    check(ctx.mode=='OBJECT','请先回物体模式')
    other.select_set(False);other.hide_set(True)
    item.hide_set(False)
    item.display_type='WIRE' if display=='wire' else 'SOLID'
    item.show_wire=display=='overlay'
    item.show_all_edges=display!='solid'
    for o in list(ctx.selected_objects):
        if o!=item:o.select_set(False)
    ctx.view_layer.objects.active=item;item.select_set(True)
    check(item.visible_get() and item.select_get(),'物体受集合或局部视图限制，请在主图层操作')
    s['visible']=which;s['display']=display

def ids_for(ctx,obj,req):
    kind=req['kind']
    face=kind in FACE
    count=len(obj.data.polygons if face else obj.data.edges)
    if req.get('mode')=='clear':return set()
    if 'ids' in req:ids=set(req['ids'])
    else:
        check(ctx.mode=='EDIT_MESH' and ctx.edit_object==obj and len(ctx.objects_in_mode)==1,'请在单件编辑模式选择候选的面或边')
        bm=bmesh.from_edit_mesh(obj.data)
        seq=bm.faces if face else bm.edges
        seq.index_update()
        ids={t.index for t in seq if t.select and not t.hide}
    check(ids and min(ids)>=0 and max(ids)<count,'请先选对面或边，编号不得越界')
    return ids

def reselect(ctx,obj,kind,indices):
    check(indices,'当前约束未标记')
    face=kind in FACE
    if bpy.app.background and ctx.mode=='OBJECT':
        m=obj.data
        ctx.tool_settings.mesh_select_mode=(False,not face,face)
        for seq in (m.vertices,m.edges,m.polygons):
            for x in seq:x.select=False
        for i in indices:
            elem=(m.polygons if face else m.edges)[i]
            elem.select=True
            for j in elem.vertices:m.vertices[j].select=True
            if face:
                for j in elem.loop_indices:m.edges[m.loops[j].edge_index].select=True
        m.update()
        check({x.index for x in (m.polygons if face else m.edges) if x.select}==set(indices),'回选不一致')
        return
    if ctx.mode=='OBJECT':bpy.ops.object.mode_set(mode='EDIT')
    check(ctx.edit_object==obj and len(ctx.objects_in_mode)==1,'请回到候选的单件编辑模式')
    bpy.ops.mesh.select_mode(type='FACE' if face else 'EDGE')
    bm=bmesh.from_edit_mesh(obj.data)
    seq=bm.faces if face else bm.edges
    seq.ensure_lookup_table()
    check(all(not seq[i].hide for i in indices),'请先显示隐藏的选区')
    bpy.ops.mesh.select_all(action='DESELECT')
    for i in indices:seq[i].select_set(True)
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)

def execute(ctx,request):
    # Blender does not expose all Mesh.attributes on an edit mesh. Flush the
    # actual selection, then compare the same object-mode data as the saved file.
    act=validate(request)
    if ctx.mode=='EDIT_MESH' and act in ('mark','select'):
        _,obj=getpair(ctx,read(ctx))
        check(ctx.edit_object==obj and len(ctx.objects_in_mode)==1,'需要单件候选的编辑模式')
        if act=='mark' and 'ids' not in request:
            request=dict(request,ids=sorted(ids_for(ctx,obj,request)))
        bpy.ops.object.mode_set(mode='OBJECT')
        try:return dispatch(ctx,request)
        finally:
            if ctx.mode=='OBJECT' and ctx.active_object==obj:
                bpy.ops.object.mode_set(mode='EDIT')
    return dispatch(ctx,request)

def dispatch(ctx,request):
    act=validate(request)
    if act=='inspect':return inspect(ctx)
    s=read(ctx)
    if 'expected' in request:check(s and sha(s)==request['expected'],'旧操作已过期，请重新读取')
    check(ctx.mode in ('OBJECT','EDIT_MESH'),'请先退出当前模式')
    ctx.view_layer.update()
    if act=='start':
        check(ctx.mode=='OBJECT','请回物体模式')
        src=ctx.view_layer.objects.get(request['object'])
        ensure_static(ctx,src)
        check(src.visible_get() and not src.hide_select,'请先显示并允许选择原件')
        check(not fitted(src),'已保形物体请用原工作台继续，重新布线请从未绑定的控制笼开始')
        orig=signature(src)
        obj=clone(ctx,src,'RT Work')
        try:
            state=dict(version=VERSION,scene=ctx.scene.name,layer=ctx.view_layer.name,source=src.name,
                original=orig,current=snapshot(obj,blank(),int(src.get('rt04_segments',0))),
                history=[],revision=1,visible='candidate',display='overlay',last={'action':'start'})
            visible(ctx,state,'candidate','overlay')
            ctx.scene[KEY]=packed(state)
        except Exception:
            src.hide_set(False);dispose(obj);raise
        return dict(status(ctx),message='已建独立候选，原件保留')
    src,obj=getpair(ctx,s)
    cur=s['current']
    marks=cur['marks']
    check(ctx.mode=='OBJECT' or act in ('mark','select','show'),'请先按 Tab 回物体模式')
    if act=='show':
        visible(ctx,s,request['which'],request.get('display','overlay'))
        ctx.scene[KEY]=packed(s)
        return dict(status(ctx),message='显示已切换')
    check(s['visible']=='candidate' and obj.visible_get(),'请先切回候选')
    check(ctx.mode!='EDIT_MESH' or (ctx.edit_object==obj and len(ctx.objects_in_mode)==1),'请在单个候选上操作')
    check(signature(src)==s['original'],'原件已改变，请核对后重新开始')
    actual=signature(obj)
    if act!='adopt':check(actual==cur['stamp'],'候选已手改，禁止重放旧操作。请先接收手改')
    if act=='patch_preview':
        from .repatch import preview
        result=preview(ctx,obj,marks,request)
        return dict(status(ctx),message=result['summary'],result=result)
    if act=='select':
        if ctx.mode=='OBJECT':ctx.view_layer.objects.active=obj
        reselect(ctx,obj,request['kind'],marks[request['kind']])
        return dict(status(ctx),message='已回选')
    message=''
    result={}
    previous=dict(cur,marks={k:v[:] for k,v in marks.items()})
    if act=='mark':
        kind=request['kind'];mode=request.get('mode','add')
        picked=ids_for(ctx,obj,request)
        current=set(marks[kind])
        target={'replace':picked,'clear':set(),'add':current|picked,'remove':current-picked}[mode]
        check(target!=current,'标记无变化')
        marks[kind]=sorted(target)
        check(not set(marks['bad']).intersection(marks['protect']),'坏区与保护区重叠')
        check(not set(marks['locked']).intersection(marks['dense']),'锁边不能加密')
        message=f'已记录 {len(target)} 项'
    elif act=='back':
        check(s['history'],'已到本次开始版本')
        s['current']=s['history'].pop()
        _,prev=getpair(ctx,s)
        check(signature(prev)==s['current']['stamp'],'上一版也已改变，保留现场')
        if obj!=prev:obj.hide_set(True)
        visible(ctx,s,'candidate',s['display'])
        message='已退回前一步'
    else:
        check(ctx.mode=='OBJECT','请回物体模式')
        if act=='adopt':
            check(actual!=cur['stamp'],'未检测到手改')
            same=topology(obj.data)==cur['topology']
            if 'fit_stamp' in cur or fitted(obj):
                from .surface_fit import fingerprint,result_digest
                check(same and fitted(obj) and cur.get('fit_stamp')==fingerprint(obj),
                      '二级保形只接收固定连接的移点手改，请撤销拓扑或绑定改动')
                previous['fit_result']=result_digest(ctx,obj)
            previous.update(stamp=actual,topology=topology(obj.data))
            if not same:previous.update(marks=blank(),segments=0)
            # Older marker snapshots refer to the pre-edit mesh under the
            # same name. Make the explicitly adopted edit a new baseline.
            s['history']=[]
            new=clone(ctx,obj,'RT Manual')
            new_marks=previous['marks']
            result=dict(segments=previous['segments'],reset=not same,
                        summary='已接收手调，保留选区' if same else '连接已变，已清空旧编号约束')
        elif act=='patch_apply':
            from .repatch import apply
            new,new_marks,result=apply(ctx,obj,marks,request)
        else:
            new,new_marks,result={'generate':generate,'repair':repair,'ring':ring}[act](ctx,obj,marks,request)
        try:
            check(signature(obj)==actual,'计算期间网格发生变化')
            s['current']=snapshot(new,new_marks,result.get('segments',0))
            if fitted(new):
                from .surface_fit import fingerprint,result_digest
                new.hide_set(False)
                s['current']['fit_stamp']=fingerprint(new)
                s['current']['fit_result']=result_digest(ctx,new)
            visible(ctx,s,'candidate',s['display'])
            obj.hide_set(True)
            message=result['summary']
        except Exception:
            dispose(new);obj.hide_set(False);ctx.view_layer.objects.active=obj;raise
    if act!='back':s['history']=(s['history']+[previous])[-24:]
    s['revision']+=1
    s['last']=dict(action=act,**result)
    ctx.scene[KEY]=packed(s)
    return dict(status(ctx),message=message,result=result)
