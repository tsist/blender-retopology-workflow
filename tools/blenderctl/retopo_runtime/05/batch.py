"""Public offline queue. Each invocation has its own host and state root."""
from pathlib import Path
import argparse, hashlib, json, os, re, sqlite3, time, uuid, msvcrt
from contextlib import contextmanager
from protocol import ROOT
from . import supervise

HOME=Path(__file__).resolve().parent
VERSION='0.5.1-dev'
FORMAT='blenderctl.retopo-queue/1'
DLLS=('reducer_local.dll','stats.dll')
REQUIRED=(
    '01/retopology/__init__.py','01/retopology/regions.py',
    '02/candidates/__init__.py','02/quality/__init__.py','03/lathe/__init__.py',
    '04/rt_workbench/__init__.py','04/rt_workbench/contract.py',
    '04/rt_workbench/core.py','04/rt_workbench/geometry.py',
    '05/automatic.py','05/batch.py','05/dense_patch.py','05/mesh_stats.py',
    '05/parts.py','05/supervise.py','05/worker.py',
)
ROUTES={'guided','ring','repair','auto','patch'}

def require(test,reason):
    if not test:raise ValueError(reason)

def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))

def load(path):
    return json.loads(path.read_text('utf-8-sig'))

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def preflight():
    for name in REQUIRED:
        require((HOME.parent/name).is_file(),f'队列依赖缺失: {name}')

def check_libraries(items):
    manifest = HOME / 'native.json'
    if not any((HOME / name).exists() for name in (*DLLS, 'native.json')):
        require(not any(item['route'] == 'auto' for item in items),
                'auto 需要运行 scripts/build_native.ps1 或使用 Windows x64 发行包')
        return
    require(manifest.is_file() and manifest.resolve() == manifest, '缺少本地构建清单 native.json 或文件被重定向')
    hashes = load(manifest)
    require(type(hashes) is dict and set(hashes) == set(DLLS), '本地构建清单无效')
    for name in DLLS:
        path = HOME / name
        require(path.is_file() and path.resolve() == path and digest(path) == hashes[name],
                f'队列计算库缺失或版本不符: {name}')

def version():
    # The 01–05 code tree includes quality checks. Job logs live outside it.
    files=sorted(p for folder in ('01','02','03','04','05')
                 for p in (HOME.parent/folder).rglob('*')
                 if p.is_file() and p.suffix.lower() in {'.py','.dll'})
    return hashlib.sha256(encode([(p.relative_to(ROOT).as_posix(),digest(p)) for p in files]).encode()).hexdigest()

def label(name):
    require(isinstance(name,str) and re.fullmatch('[A-Za-z0-9_-]{1,60}',name) and not os.path.isreserved(name),'名称限 1–60 位英文字母、数字、下划线或短横')
    return name

def queue_path(state_dir,name):
    base=state_dir/'queues'/label(name)
    require(base.resolve()==base,'不接受重定向队列')
    return base

def init(manifest,name,base):
    def unique(pairs):
        fields=dict(pairs)
        require(len(fields)==len(pairs),'清单字段重复')
        return fields
    doc=json.loads(manifest.read_text('utf-8-sig'),object_pairs_hook=unique)
    require(type(doc)==dict and set(doc)<={'items','limit_mb','timeout_s'},'清单字段错误')
    limit=doc.get('limit_mb',3584)
    timeout=doc.get('timeout_s',480)
    require(type(limit)==int and 256<=limit<=8192 and type(timeout)==int and 1<=timeout<=3600,'无效内存或时间限制')
    items=doc.get('items')
    require(type(items)==list and 0<len(items)<=500,'需要 1 至 500 个零件')
    plan=dict(format=FORMAT,version=VERSION,engine=version(),limit_mb=limit,timeout_s=timeout,items=[])
    names=set()
    for raw in items:
        require(type(raw)==dict and set(raw)<={'id','source','sha256','object','route','options'},'未知零件字段')
        k=label(raw['id'])
        require(k.lower() not in names,'零件 id 重复')
        names.add(k.lower())
        require(raw['route'] in ROUTES and isinstance(raw['object'],str) and raw['object'],'未知路线或未选物体')
        require(type(raw.get('options',{}))==dict,'options 必须为对象')
        source=Path(raw['source'])
        require(source.drive.upper() in ('',ROOT.drive.upper()) and not os.path.isreserved(source),
                '输入限项目内本地文件')
        path=(ROOT/source).resolve(strict=True)
        require(path.is_relative_to(ROOT) and path.is_file() and path.suffix.lower()=='.blend','输入限项目内 .blend')
        sig=digest(path)
        require(raw.get('sha256',sig).lower()==sig,'输入版本不是清单指定版本')
        plan['items'].append(dict(raw,source=str(path),sha256=sig))
    check_libraries(plan["items"])
    encoded=encode(plan)
    base.mkdir(parents=True,exist_ok=False)
    with (base/'plan.json').open('x',encoding='utf8') as f:f.write(encoded)
    with sqlite3.connect(base/'state.sqlite') as db:
        db.executescript("""
        CREATE TABLE meta(plan TEXT,owner TEXT,cancelled INT);
        CREATE TABLE parts(id TEXT PRIMARY KEY,record TEXT);
        CREATE TABLE events(n INTEGER PRIMARY KEY,id TEXT,ts REAL,details TEXT);
        """)
        db.execute("INSERT INTO meta VALUES(?,NULL,0)",(digest(base/'plan.json'),))
        for row in plan['items']:
            db.execute('INSERT INTO parts VALUES(?,?)',(row['id'],encode(dict(status='pending',attempt=0))))
    return dict(ok=True,queue=name,items=len(items),version=VERSION,root=str(base))

@contextmanager
def lock(base):
    with (base/'writer.lock').open('a+b') as f:
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:raise ValueError('已有队列执行进程') from e
        try:yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def snapshot(db):
    return {k:json.loads(data) for k,data in db.execute('SELECT * FROM parts ORDER BY rowid')}

def read_plan(db,base):
    raw=(base/'plan.json').read_bytes()
    require(db.execute('SELECT plan FROM meta').fetchone()[0]==hashlib.sha256(raw).hexdigest(),'队列清单已改，请重新建队')
    plan=json.loads(raw)
    require(plan.get('format')==FORMAT and plan.get('version')==VERSION,
            '非当前公共入口创建的队列，请从原入口恢复')
    return plan

def log_state(db,k,rec,why,**updates):
    rec.update(updates)
    with db:
        db.execute('UPDATE parts SET record=? WHERE id=?',(encode(rec),k))
        db.execute('INSERT INTO events(id,ts,details) VALUES(?,?,?)',(k,time.time(),encode(dict(
            action=why,attempt=rec['attempt'],status=rec['status'],**{a:b for a,b in updates.items() if a in (
            'error','sha256','peak_mb','elapsed_s','phase','stage')}))))

def fresh(item,plan):
    return digest(Path(item['source']))==item['sha256'] and version()==plan['engine']

def process(db,base,plan,item,rec,cancel,retry,host,temp):
    k=item['id']
    target=base/(k+'.blend')
    def save(why,**changes):log_state(db,k,rec,why,**changes)
    def refuse(why):
        save('blocked',status='conflict',error=why)
    def valid():
        try:return fresh(item,plan)
        except OSError:return False
    def seal():
        if not valid():return refuse('输入或程序已变，禁止接续旧结果')
        if target.exists():
            if digest(target)!=rec['sha256']:return refuse('目标已手改或被占用，保留现场')
        else:
            stage=base/rec['pending']
            require(stage.parent==base and stage.name.startswith('.stage-'),'临时文件名无效')
            if not stage.is_file() or digest(stage)!=rec['sha256']:return refuse('已验暂存件发生变化')
            if cancel():return
            os.rename(stage,target) # Windows refuses to replace a concurrent winner.
        save('published',status='done',stage='verified',percent=100,error='',output=target.name)
    if rec['status']=='conflict':return
    if rec['status']=='done':
        if not target.is_file() or digest(target)!=rec['sha256']:return refuse('已完成件被修改或移走，保留手改')
        if not valid():return refuse('源文件或求解器变化，已有结果只作历史参考')
        return
    if rec['status']=='sealed':
        seal()
        return
    if target.exists():return refuse('已有同名结果，禁止覆盖')
    if rec['status']=='failed' and not retry:return
    if not valid():return refuse('输入或程序已改变，需核对后另建队列')
    if rec['status']=='running':
        save('interrupted',status='interrupted',error='上次进程中断，丢弃未验算的进度')
    if cancel():return
    attempt=rec['attempt']+1
    nonce=uuid.uuid4().hex
    job=temp/'workers'/base.name/(k+'-'+nonce)
    require(job.resolve()==job,'不接受重定向作业目录')
    job.mkdir(parents=True,exist_ok=False)
    stage=base/('.stage-'+nonce+'.blend')
    spec={a:item[a] for a in ('object','route','options') if a in item}
    request=dict(source=item['source'],hash=item['sha256'],spec=spec,stage=str(stage))
    with (job/'request.json').open('x',encoding='utf8') as f:f.write(encode(request))
    t0=time.monotonic()
    rec.clear()
    save('started',status='running',attempt=attempt,phase='build',percent=0,peak_mb=0,
         work=str(job),pending=stage.name,elapsed_s=0,phases=[])
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',TMP=str(job),TEMP=str(job),
        BLENDER_USER_CONFIG=str(job),BLENDER_USER_EXTENSIONS=str(job),BLENDER_USER_SCRIPTS=str(job))
    def clock():return round(time.monotonic()-t0,3)
    def tick(info):
        try:data=load(job/'phase.json')
        except (OSError,ValueError):data={}
        if data.get('phase')!=phase:data={'stage':'opening','percent':0}
        percent=(0 if phase=='build' else 50)+data['percent']//2
        rec.update(pid=info['pid'],stage=data['stage'],phase=phase,percent=min(99,percent),
                   elapsed_s=clock(),peak_mb=max(rec['peak_mb'],info['peak_mb']))
        with db:db.execute('UPDATE parts SET record=? WHERE id=?',(encode(rec),k))
    try:
        for phase,src in [('build',item['source']),('verify',str(stage))]:
            if cancel():
                save('cancelled',status='cancelled',elapsed_s=clock(),stage=rec.get('stage','starting'))
                return
            require(valid(),'输入或程序在处理期间改变')
            before=digest(stage) if phase=='verify' else None
            argv=[host,'-b','--factory-startup','--offline-mode','--disable-autoexec','-t','4',src,
                  '--python-exit-code','1','--python',HOME/'worker.py','--',job,phase]
            metrics=supervise.run(argv,cwd=job,env=env,log=job/(phase+'.log'),limit_mb=plan['limit_mb'],
                timeout_s=plan['timeout_s'],cancel=cancel,on_tick=tick)
            rec['phases'].append(dict(phase=phase,**metrics))
            rec['peak_mb']=max(rec['peak_mb'],metrics['peak_mb'])
            if metrics['status']=='cancelled' or cancel():
                save('cancelled',status='cancelled',stage=rec.get('stage','starting'),elapsed_s=clock(),peak_mb=rec['peak_mb'])
                return
            require(metrics['status']=='ok',phase+': '+metrics['status']+' exit='+str(metrics['exit_code']))
            reply=load(job/(phase+'.json'))
            require(reply.get('ok'),reply.get('error','工作进程无有效报告'))
            if phase=='verify':require(digest(stage)==before,'重开期间候选被修改')
            rec[phase]=reply['result']
            save('checked',phase=phase,peak_mb=rec['peak_mb'],elapsed_s=clock())
        if not valid() or target.exists():return refuse('输入、引擎或输出被外部修改，未提交')
        save('sealed',status='sealed',sha256=before,elapsed_s=clock(),peak_mb=rec['peak_mb'])
        seal()
    except Exception as exc:
        if rec.get('status')=='sealed':raise
        state='conflict' if not valid() or target.exists() else 'failed'
        save('rejected',status=state,error=str(exc)[:500],elapsed_s=clock(),peak_mb=rec['peak_mb'])
    finally:
        # Only this attempt's uncommitted, random scratch name in the queue we own.
        if rec.get('status') in ('cancelled','failed') and stage.is_file():
            try:stage.unlink()
            except OSError:save('scratch_locked',scratch_retained=stage.name)

def reconcile(db,base,plan,records,*,persist):
    """Never infer readiness from the original success receipt alone."""
    current=version()
    for item in plan['items']:
        k=item['id']
        r=records[k]
        if r['status']!='done':continue
        target=base/(k+'.blend')
        try:
            if not target.is_file() or digest(target)!=r['sha256']:
                error='已完成件被改动或移走，保留现场'
            elif plan['engine']!=current or digest(Path(item['source']))!=item['sha256']:
                error='已完成件的来源或求解器已改变，需另建队列'
            else:continue
        except OSError:
            error='来源或目标被占用，暂不能确认版本'
        if persist:log_state(db,k,r,'external_change',status='conflict',error=error)
        else:r.update(status='conflict',error=error)

def report(db,base):
    records=snapshot(db)
    owner,flag=db.execute('SELECT owner,cancelled FROM meta').fetchone()
    if owner:
        try:
            with lock(base):owner=None
        except ValueError:pass
    if not owner:
        reconcile(db,base,read_plan(db,base),records,persist=False)
    data={k:{key:r[key] for key in ('status','attempt','stage','percent','elapsed_s','peak_mb','error','output','work') if key in r}
          for k,r in records.items()}
    for k,r in data.items():
        if not owner and r['status']=='running':r['status']='interrupted'
    return dict(ok=True,queue=base.name,running=bool(owner),cancel_requested=bool(flag and owner),
                complete=not owner and all(r['status']=='done' for r in data.values()),parts=data)

def execute(a,blender,state_dir):
    base=queue_path(state_dir,a.queue)
    if a.cmd in ('init','run'):preflight()
    if a.cmd=='init':return init(a.manifest,a.queue,base)
    for filename in ('state.sqlite','plan.json','writer.lock'):
        entry=base/filename
        require(entry.resolve()==entry,'队列文件被重定向')
        if filename!='writer.lock':require(entry.is_file(),'队列不存在或缺少文件')
    db=sqlite3.connect(base/'state.sqlite',timeout=8)
    try:
        read_plan(db,base)
        if a.cmd=='cancel':
            with db:
                cur=db.execute('UPDATE meta SET cancelled=1 WHERE owner IS NOT NULL')
            return dict(ok=True,requested=bool(cur.rowcount),queue=base.name)
        if a.cmd=='status':return report(db,base)
        with lock(base):
            plan=read_plan(db,base)
            check_libraries(plan['items'])
            require(plan['engine']==version(),'求解器已更新，请核对后新建队列')
            with db:db.execute('UPDATE meta SET owner=?,cancelled=0',(uuid.uuid4().hex,))
            def stopped():return bool(db.execute('SELECT cancelled FROM meta').fetchone()[0])
            try:
                records=snapshot(db)
                for item in plan['items']:
                    if stopped():break
                    rec=records[item['id']]
                    try:process(db,base,plan,item,rec,stopped,a.retry,blender,state_dir/'jobs/queue')
                    except OSError as exc:
                        log_state(db,item['id'],rec,'io_conflict',status='conflict',error=str(exc)[:500])
                reconcile(db,base,read_plan(db,base),records,persist=True)
                cancelled=stopped()
            finally:
                with db:db.execute('UPDATE meta SET owner=NULL,cancelled=0')
        return dict(report(db,base),cancelled=cancelled)
    finally:db.close()

class Parser(argparse.ArgumentParser):
    def __init__(self,**kwargs):
        super().__init__(add_help=False,allow_abbrev=False,**kwargs)

    def error(self,message):
        raise ValueError(message)

def dispatch(argv,blender,state_dir):
    """The parent handles help, version, host selection and the JSON envelope."""
    p=Parser(prog='blenderctl.ps1 retopo-queue')
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('init',help='从 JSON 清单固定输入和引擎版本')
    q.add_argument('manifest',type=Path)
    q.add_argument('--queue',required=True)
    for key,helptext in [('run','运行或恢复，跳过已完成件'),('status','查看各件进度'),('cancel','请求中断当前执行')]:
        q=sub.add_parser(key,help=helptext)
        q.add_argument('queue')
        if key=='run':q.add_argument('--retry',action='store_true',help='重试原输入和引擎均未改变的失败件')
    a=p.parse_args(argv)
    result=execute(a,blender,state_dir)
    return result, 3 if a.cmd=='run' and not result['complete'] else 0
