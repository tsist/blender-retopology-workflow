"""Offline control mesh and live LOD transactions. Distances are millimetres.

The source file is only opened during creation and independent audit. Rest
anchors and committed control positions travel with the project. No reference
scene, hidden original or render-time dependency is created.
"""
from pathlib import Path
import hashlib,json,base64,zlib,os,tempfile
import numpy as np
import bpy
from ..regrid import native,session,evidence,intersect
from ..regrid.source import need,shell
from ..game import glb,host
from ..v2 import input as intake
from ..v7.sync import code as previous_code
from ..v5 import features

LABEL='MASTER'
NAMES=['LOD0','LOD1','LOD2']
ROOT=Path(__file__).resolve().parents[6]
FIELD='v7r_state'
VERSION='7.0r'
def code():
    root=Path(__file__).resolve().parent
    result=previous_code()
    for p in [*root.glob('*.py'),root.parents[3]/'retopo_v7r_cli.py',root.parents[3]/'retopo_v7r.ps1']:
        result[p.relative_to(root.parents[3]).as_posix()]=digest(p)
    return result

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,x):
    with path.open('x',encoding='utf8') as o:
        json.dump(x,o,ensure_ascii=False,allow_nan=False,indent=1,default=lambda z:z.tolist())
def pack(x):
    a=np.ascontiguousarray(x)
    return [a.dtype.str,list(a.shape),base64.b64encode(zlib.compress(a.tobytes(),3)).decode('ascii')]
def unpack(data):
    dtype,shape,b=data
    need(dtype in ('<f4','<f8','<i4','<i8'),'bad recipe type')
    return np.frombuffer(zlib.decompress(base64.b64decode(b)),dtype=dtype).reshape(shape)
def get(label):
    s=bpy.data.scenes.get(label)
    need(s and len(s.objects)==1 and len(s.collection.objects)==1,'missing or duplicate scene mesh '+label)
    ob=s.objects[0]
    need(ob.type=='MESH' and ob.data.users==1 and len(ob.users_scene)==1 and
         ob.get('rg_level')==label and ob.name=='RT '+label,'incorrect level or linked data')
    return s,ob
def focus(ctx,label):
    s,ob=get(label)
    ctx.window.scene=s
    ctx.view_layer.update()
    ctx.view_layer.objects.active=ob
    ob.select_set(True)
    return ob
def layout(label):
    s,ob=get(label)
    m=ob.data
    need(not ob.parent and not ob.constraints and not ob.animation_data and not m.animation_data and
         not m.shape_keys and not m.materials and not m.has_custom_normals and not s.render.use_simplify and
         not ob.hide_render and not ob.hide_viewport and not ob.hide_get(view_layer=s.view_layers[0]) and
         len(s.view_layers)==1 and not s.collection.children and not s.collection.hide_render,
         'unsupported or hidden scene data')
    need(s.unit_settings.system=='METRIC' and abs(s.unit_settings.scale_length-.001)<1e-9 and
         s.unit_settings.length_unit=='MILLIMETERS' and np.array_equal(ob.matrix_world,np.eye(4)),
         'changed axis, transform or unit')
    attrs={}
    for a in m.attributes:
        if a.name in ('position','.edge_verts','.corner_vert','.corner_edge') or a.name.startswith('.select_'):continue
        need(a.data_type in ('FLOAT','INT','BOOLEAN','INT8'),'unsupported attribute '+a.name)
        attrs[a.name]=evidence.key([a.domain,a.data_type,[e.value for e in a.data]])
    if label==LABEL:
        need(len(ob.modifiers)==1 and ob.modifiers[0].type=='SUBSURF','unexpected master stack')
        p,q,t=native.arrays(m)
        conn=features.token(q)
    else:
        need(not ob.modifiers and len(m.loops)==3*len(m.polygons),'unexpected game stack')
        p,t=host.geometry(ob)
        conn=features.token(t)
    need(len(m.edges)==len(m.loops)//2,'loose or missing edge')
    groups=[(g.name,g.lock_weight)for g in ob.vertex_groups]
    marks=[[(g.group,g.weight) for g in v.groups]for v in m.vertices] if groups else []
    edges=np.empty(len(m.edges)*2,'i')
    m.edges.foreach_get('vertices',edges)
    flags=[(a.type,a.levels,a.render_levels,a.subdivision_type,a.use_creases,a.use_limit_surface,a.show_render,a.show_viewport) for a in ob.modifiers]
    signature=evidence.key([label,conn,len(p),features.token(edges),attrs,groups,marks,flags,
        {k:ob[k] for k in ob.keys() if k.startswith('rg_')}])
    return signature,p,t

def record(state):
    text=json.dumps(state,separators=(',',':'),sort_keys=True,allow_nan=False,default=lambda x:x.tolist())
    s=bpy.data.scenes[state['root']]
    s[FIELD]=text
    s['v7r_receipt']=hashlib.sha256(text.encode()).hexdigest()
    for label in state['layouts']:
        sc=bpy.data.scenes[label]
        sc['v7r_dirty']=False
        sc['v7r_revision']=state['revision']

def read_state():
    s=next((s for s in bpy.data.scenes if FIELD in s),None)
    need(s is not None,'no V7R root')
    value=s[FIELD]
    need(hashlib.sha256(value.encode()).hexdigest()==s['v7r_receipt'],'project recipe changed')
    st=json.loads(value)
    need(s.name==st['root'] and st['code']==code(),'stale recipe or plugin')
    return st

def rev(st):
    return evidence.key([VERSION,st['source']['sha256'],st['options'],st['serial'],st['layouts'],st['geometry'],
                         st['features'],st['binding'],st['plans'],st['code'],st['draw'],st['maps'],st.get('rest'),st.get('current'),st.get('history')])

def geometry_stamp(v,t):
    return evidence.key([features.token(v.astype('<f4')),features.token(t.astype('<i4'))])

def assert_live(st,editing=False):
    from ..v6.span import check
    check(st['source'],st['options'])
    need(st['revision']==rev(st),'inconsistent recipe')
    need(set(bpy.data.scenes.keys())==set(st['layouts']),'scene set changed')
    for name,sig in st['layouts'].items():
        actual,x,t=layout(name)
        sc=bpy.data.scenes[name]
        need(sig==actual and sc.get('v7r_revision')==st['revision'],'topology, marks or recipe changed '+name)
        if editing and name==LABEL:continue
        need((editing or not sc.get('v7r_dirty',True)) and geometry_stamp(x,t)==st['geometry'][name],
             'stale mesh '+name)
    return True

def meta(st,label):
    return dict(level=label,source=st['source']['sha256'],master=st['geometry'].get(LABEL),
                revision=st['revision'],version=VERSION,unit='m',source_stl=st['source'].get('stl_attributes'),
                feature_map=st['binding'],partial=st['partial'])
def attach(st,name,p,t,m,x):
    ids,w,d=features.project(p,t,x,m)
    st['maps'][name]=[pack(ids),pack(w),pack(x.astype('<f4'))]
    return dict(max_attachment_mm=float(d.max()),support=features.token(ids),weights=features.token(w))
def add(ctx,st,name,p,f,rings,local=False):
    p=np.asarray(p,'f').astype(float)
    sc,ob=host.create(ctx,name,p,np.asarray(f,dtype='i'),[] if local else rings,st['source'])
    if local:
        # A local ring describes selection. It does not indicate that all
        # other faces support the global smooth-annulus crease solver.
        need(name==LABEL and rings,'expected local control rings')
        for i,row in enumerate(rings):
            need(len(set(row))==len(row)>3,'invalid local ring')
            ob.vertex_groups.new(name=f'Ring {i+1:02d}').add(row,1.,'REPLACE')
        ob['rg_control']=native.geometry(p,f)
        ob['rg_rings']=evidence.key(rings)
        ob['rg_crease_policy']='faceted with local loops'
        for attr in ('crease_edge','crease_vert'):
            layer=ob.data.attributes[attr]
            need(all(d.value==1 for d in layer.data),'required faceted crease missing')
        ctx.view_layer.update()
    need(sc.name==name,'duplicate scene')
    ob['rg_v7r']=True
    host.frame(ctx)
    sig,x,t=layout(name)
    need(np.array_equal(x,p),'point drift')
    st['layouts'][name]=sig
    st['geometry'][name]=geometry_stamp(x,t)
    return x,t
def remove_failed(name):
    sc=bpy.data.scenes.get(name)
    if sc:
        for ob in list(sc.objects):
            if ob.data.users==1 and len(ob.users_scene)==1:native.dispose(ob)
        bpy.data.scenes.remove(sc)

def clean_plan(plan):
    return {k:plan[k] for k in ('Q','V','T','method','selection','initial') if k in plan}


def create(ctx,path,options):
    v,t,source=intake.read(path,options['unit'],expected=options['sha256'],stitch=options['stitch'])
    from ..v6.span import check
    check(source,options)
    from ..v6 import cage
    from ..v7 import gameplay
    st=dict(code=code(),options=options,source=source,layouts={},geometry={},history=[],serial=0,
            failures={},maps={},master=None,plans={},binding={},partial=False)
    fields,st['features']=features.describe(v,t)
    try:
        from ..v6 import planes,unknown
        rejected=None
        try:
            control=cage.solve(v,t)
        except (ValueError,RuntimeError,IndexError,KeyError,ArithmeticError,StopIteration) as exc:
            control=None
            rejected=str(exc)[-500:]
        chart=unknown.improve(v,t,control)
        if chart is not None:control=chart
        need(control is not None,'no valid control mesh '+str(rejected))
        p,q,rings,plan=planes.improve(v,t,*control)
        from ..v7 import plank, rings as cylinder, elastic
        for operation in (cylinder,plank,elastic):
            if operation is plank and (not rings or plan.get('method')!='coupled profiles and tapers'):continue
            try:p,q,rings,plan=operation.improve(v,t,p,q,rings,plan)
            except (ValueError,RuntimeError,ArithmeticError,IndexError,KeyError,StopIteration) as exc:
                plan=dict(plan,optimization_error=[operation.__name__,str(exc)[:160]])
        local=plan.get('method')=='local wall corridors'
        x,tr=add(ctx,st,LABEL,p,q,host.plain(rings),local=local)
        stats=native.structure(x,q,tr,source['clean']['chi'])
        need(stats['max_angle']<180,'folded quad')
        idx=features.TriangleIndex(x,tr)
        ids,w,errors=features.project(x,tr,v,idx)
        foot=features.transfer(x,ids,w)
        residual=v-foot
        # Reference is a rest-space residual field on the confirmed cage.
        # Materialize the design surface now. Store only runtime anchors later.
        points=foot+residual
        need(np.max(np.abs(points-v))<1.e-8,'unresolved feature surface')
        st['master']=dict(Q=len(q),V=len(x),rings=len(rings),chi=stats['stats']['chi'],
                          method=plan.get('method'),
                          crease_mode='local-faceted' if local else ('annulus' if rings else 'faceted'),
                          fit_mm=float(errors.max()),support=features.token(ids),
                          residual=features.token(residual),selection=host.plain(plan.get('selection',{})),
                          design=host.plain({k:plan[k] for k in ('planes','axis6','chart_update','plank','rings7','elastic','optimization_error') if k in plan}))
        st['rest']=pack(x.astype('f'))
        st['current']=st['rest']
    except (ValueError,RuntimeError,IndexError,KeyError,ArithmeticError,StopIteration) as e:
        st['failures'][LABEL]=type(e).__name__+' '+str(e)[:800]
        st['master']=None
        for z in ('layouts','geometry'):st[z].pop(LABEL,None)
        remove_failed(LABEL)
        points=v
    cap=2*min(4*len(v)//5-source['clean']['chi'],2*len(t)//5)
    previous=None
    master=(x,tr) if st['master'] else None
    sections=(gameplay.capture(points,t),gameplay.capture(x,tr) if master else None)
    for i,label in enumerate(NAMES):
        try:
            a,b,details=gameplay.solve(points,t,i,fields,cap,previous,master,sections)
            live,tri=add(ctx,st,label,a,b,[])
            if st['master']:st['binding'][label]=attach(st,label,x,tr,idx,live)
            st['plans'][label]=host.plain(details)
            previous=(live,tri)
            cap=len(tri)*3//8*2
        except (ValueError,RuntimeError,KeyError,IndexError,ArithmeticError,StopIteration) as e:
            for z in ('layouts','geometry','maps','binding','plans'):st[z].pop(label,None)
            remove_failed(label)
            st['failures'][label]=type(e).__name__+' '+str(e)[:800]
    need(st['layouts'],'no usable branch '+str(st['failures']))
    st['root']=next(iter(st['layouts']))
    st['partial']=bool(st['failures'])
    quantized=v.astype('f').astype(float)
    info=dict(level='ORIGINAL',source=source['sha256'],unit='m')
    try:
        st['draw']=dict(original=glb.inspect(glb.encode(quantized,t,info),quantized,t,info))
    except ValueError as error:
        st['draw']=dict(original_error=str(error))
    st['revision']=rev(st)
    focus(ctx,st['root'])
    record(st)
    need(code()==st['code'],'plugin changed during solve')
    return st

def bundle(st,validate_contact=False):
    data={}
    for name in NAMES:
        if name not in st['layouts']:continue
        ob=get(name)[1]
        p,t=host.geometry(ob)
        if validate_contact:need(not intersect.audit(p,t)['hits'],'runtime self-contact '+name)
        info=meta(st,name)
        blob=glb.encode(p,t,info)
        data[name]=(blob,glb.inspect(blob,p,t,info))
    return data

def publish(ctx,st,dest,source_path=None,cache=None):
    need(dest.is_dir() and not any(dest.iterdir()),'output staging directory not empty')
    assert_live(st)
    report={k:st[k] for k in ('source','master','features','binding','geometry','layouts','options','serial','code','revision','partial','failures')}
    report.update(build=bpy.app.build_hash.decode(),version=VERSION,levels=[],mode='master' if st['master'] else 'source_only')
    if source_path:
        v,t,_=intake.read(source_path,st['options']['unit'],expected=st['source']['sha256'],stitch=st['options']['stitch'])
        v=v.astype('f').astype(float)
        info=dict(level='ORIGINAL',source=st['source']['sha256'],unit='m')
        raw=glb.encode(v,t,info)
        try:
            report['original']=glb.inspect(raw,v,t,info)
        except ValueError as e:report['original_error']=str(e)
        else:
            with (dest/'original.glb').open('xb') as fp:fp.write(raw)
    data=cache if cache is not None else bundle(st)
    for name,(raw,stats) in data.items():
        with (dest/(name+'.glb')).open('xb') as fp:fp.write(raw)
        report['levels'].append(dict(label=name,scene=name,export=stats,plan=st['plans'][name]))
    focus(ctx,st['root'])
    target=dest/'Levels.blend'
    ctx.preferences.filepaths.save_version=0
    need(bpy.ops.wm.save_as_mainfile(filepath=str(target),compress=True,check_existing=False,copy=True)=={'FINISHED'},'save failed')
    report['blend']=digest(target)
    write(dest/'manifest.json',report)
    return dict(manifest=digest(dest/'manifest.json'),blend=report['blend'],revision=st['revision'])

def validate(ctx,dest):
    try:
        need(ctx.mode=='OBJECT','object mode required')
        return _validate(ctx,dest)
    except Exception:
        dirty()
        raise

def _validate(ctx,dest):
    dest=Path(dest)
    m=json.loads((dest/'manifest.json').read_bytes())
    st=read_state()
    assert_live(st)
    need(m['mode']==('master' if st['master'] else 'source_only'),'wrong project mode')
    expected=st['draw'] if st['serial']==0 else {}
    need({k:m[k] for k in ('original','original_error') if k in m}==expected and
         (dest/'original.glb').exists()==('original' in expected),'changed source export or diagnostics')
    need(st['code']==code() and m['build']==bpy.app.build_hash.decode() and m['version']==VERSION,'old software')
    for k in ('revision','code','serial','source','master','features','binding','options','geometry','layouts','partial','failures'):
        need(st[k]==m[k],'inconsistent project '+k)
    need(digest(dest/'Levels.blend')==m['blend'],'changed project')
    need(st['partial']==bool(st['failures']) and st['partial']==(len(st['layouts'])!=4),'false completion')
    need([r['label'] for r in m['levels']]==[k for k in NAMES if k in st['layouts']],'missing, extra or swapped level')
    for row in m['levels']:
        name=row['label']
        p,t=host.geometry(get(name)[1])
        stats=glb.inspect((dest/(name+'.glb')).read_bytes(),p,t,meta(st,name))
        need(row['scene']==name and row['plan']==st['plans'][name] and stats==row['export'],'wrong draw or version')
    if 'original' in m:need(digest(dest/'original.glb')==m['original']['sha256'],'original draw changed')
    focus(ctx,st['root'])
    return m


_BUSY=False
def dirty():
    for name in (LABEL,*NAMES):
        s=bpy.data.scenes.get(name)
        if s and 'v7r_dirty' in s and not s['v7r_dirty']:s['v7r_dirty']=True

def current(ctx):
    try:
        st=read_state()
        need(ctx.mode=='OBJECT','object mode required')
        need(not st['partial'],'partial project')
        assert_live(st)
        return st['revision']
    except Exception:
        dirty()
        raise

@bpy.app.handlers.persistent
def watch(scene,updates):
    """Dependency graph notifier. Export also validates every dependency synchronously."""
    if _BUSY or LABEL not in bpy.data.scenes:return
    root=bpy.data.scenes[LABEL]
    if FIELD not in root or root.get('v7r_dirty'):return
    if any(isinstance(u.id,(bpy.types.Mesh,bpy.types.Object,bpy.types.Scene)) for u in updates.updates):
        try:
            need(bpy.context.mode=='OBJECT','edit pending')
            st=json.loads(root[FIELD])
            assert_live(st)
        except Exception:dirty()

def _location(path):
    path=Path(path)
    need(path.is_absolute() and path.parent.is_dir() and not os.path.lexists(path),'new absolute output directory required')
    root=Path(__file__).resolve().parents[6]
    need(path.resolve().parent==path.parent and any(path.resolve().is_relative_to(root/d) for d in ('work','runtime/audit')),
         'outside project output roots')
    return path

def _update(ctx,points,dest,revert):
    global _BUSY
    need(not _BUSY,'synchronization in progress')
    st=read_state()
    need(not st['partial'] and st['master'] and st['root']==LABEL,'complete editable master required')
    need(ctx.mode=='OBJECT' and ctx.scene.name==LABEL,'select the master in Object mode')
    ob=get(LABEL)[1]
    session.active(ctx,ob)
    try:
        assert_live(st,editing=True)
        target=_location(dest)
        old=unpack(st['current']).astype(float)
        live=host.geometry(ob)[0]
        if revert:
            need(len(st['history'])>0 and np.array_equal(live,old),'nothing to undo or unsubmitted edits')
            x=unpack(st['history'][-1]).astype(float)
        else:
            x=live if points is None else np.array(points,dtype='f').astype(float)
            need(np.array_equal(live,old) or np.array_equal(live,x),'unsubmitted edits conflict')
        need(x.shape==old.shape and np.isfinite(x).all() and not np.array_equal(old,x),'no valid change')
    except Exception:
        dirty()
        raise
    _BUSY=True
    prev={name:host.geometry(get(name)[1])[0] for name in NAMES}
    backup=json.dumps(st)
    dirty()
    try:
        session.set_points(ctx,ob,x)
        p,q,t=native.arrays(ob.data)
        need(np.array_equal(p,x),'master input changed')
        stats=native.structure(p,q,t,st['master']['chi'])
        need(stats['max_angle']<180,'folded master')
        st['geometry'][LABEL]=geometry_stamp(p,t)
        from ..v7 import precision,gameplay
        from . import motion
        moved=gameplay.capture(x,t)
        controls=unpack(st['rest']).astype(float)
        st['master']['current_angle']=[stats['min_angle'],stats['max_angle']]
        st['master']['current_ratio']=stats['max_ratio']
        st['master']['current_long']=stats['long']
        for name in NAMES:
            idx,weight,rest=[unpack(z) for z in st['maps'][name]]
            obj=get(name)[1]
            _,tri=host.geometry(obj)
            aligned,info=motion.deform(controls,x,q,rest.astype(float),tri,idx,weight)
            need(aligned.shape==rest.shape and np.isfinite(aligned).all(),'invalid motion')
            aligned=aligned.astype('f').astype(float)
            if not np.array_equal(x,controls):
                aligned,info['rounding']=precision.align(rest.astype(float),aligned,tri)
            info['wall_test']=gameplay.audit(aligned,tri,moved)
            log=st['plans'][name]
            log['motion']=host.plain(info)
            log['diagnostic_only']=not (log['initial_feasible'] and info['wall_test']['feasible'])
            need(not np.array_equal(prev[name],aligned),'edit has no support on '+name)
            # The attachment fixes connectivity. Preserve winding relative to rest.
            def normals(pp):
                a,b,c=pp[tri].astype(float).transpose(1,0,2)
                return np.cross(b-a,c-a)
            need(((normals(rest)*normals(aligned)).sum(1)>0).all(),'inverted runtime face '+name)
            session.set_points(ctx,obj,aligned)
            actual,runtime=host.geometry(obj)
            need(np.array_equal(actual,aligned),'runtime points changed')
            st['geometry'][name]=geometry_stamp(actual,runtime)
        if revert:st['history'].pop()
        else:st['history'].append(st['current'])
        st['current']=pack(p.astype('<f4'))
        st['serial']+=1
        st['revision']=rev(st)
        data=bundle(st,validate_contact=True)
        need(geometry_stamp(*host.geometry(ob))==st['geometry'][LABEL] and code()==st['code'],'master or code changed during update')
        record(st)
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='.v7r-') as tmp:
            stage=Path(tmp)/'ready'
            stage.mkdir()
            result=publish(ctx,st,stage,cache=data)
            validate(ctx,stage)
            need(not os.path.lexists(target),'output appeared during commit')
            stage.rename(target)
        return result
    except Exception:
        for name,a in prev.items():session.set_points(ctx,get(name)[1],a)
        session.set_points(ctx,ob,live)
        record(json.loads(backup))
        dirty()
        raise
    finally:
        _BUSY=False
        focus(ctx,LABEL)

def commit(ctx,new_points,dest):
    """Commit absolute points or None for a live, position-only hand edit."""
    return _update(ctx,new_points,dest,False)

def undo(ctx,dest):
    """Restore one committed step including all runtime positions. History survives reopen."""
    return _update(ctx,None,dest,True)
