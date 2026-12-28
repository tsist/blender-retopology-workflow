"""Closed dense triangle input -> simplification with link checks -> quad-dominant draft."""
import ctypes as C
from pathlib import Path
import bpy,bmesh
import numpy as np
from mathutils.bvhtree import BVHTree
from mesh_stats import closed

def check(ok, reason):
    if not ok:raise ValueError(reason)

def coords(mesh):
    a=np.empty(3*len(mesh.vertices),np.float32)
    mesh.vertices.foreach_get('co',a)
    check(np.isfinite(a).all(),'坐标中存在非有限值')
    return a.reshape(-1,3)

def corners(mesh):
    b=np.empty(len(mesh.loops),np.int32)
    mesh.loops.foreach_get('vertex_index',b)
    return b

def compress(m,goal,progress,pinned,schedule):
    nv,nf=len(m.vertices),len(m.polygons)
    check(4<=goal<nf and len(m.loops)==3*nf,'自动路径要求原始三角面数高于目标')
    xyz=coords(m).astype(np.float64,order='C')
    tri=corners(m)
    check(tri.min()>=0 and tri.max()<nv,'无效顶点索引')
    trace=[]
    def tick(i,n):
        trace.append(n)
        progress('collapse_'+str(i),12+int(40*(1-n/nf)))
    callback=C.CFUNCTYPE(None,C.c_int,C.c_int)
    func=C.CDLL(str(Path(__file__).with_name('reducer_local.dll'))).reduce_local
    func.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,callback]
    count=func(xyz.ctypes.data,nv,tri.ctypes.data,nf,goal,pinned.ctypes.data,schedule.ctypes.data,callback(tick))
    check(0<count<=min(480000,goal),f'安全折叠未达到预算，实际 {count}，目标 {goal}')
    ids,map_to=np.unique(tri[:3*count],return_inverse=True)
    points=xyz[ids].astype('f').ravel()
    del xyz,tri
    mesh=bpy.data.meshes.new('RT Reduced')
    mesh.vertices.add(len(ids))
    mesh.vertices.foreach_set('co',points)
    mesh.loops.add(3*count)
    mesh.loops.foreach_set('vertex_index',map_to.astype('i'))
    mesh.polygons.add(count)
    mesh.polygons.foreach_set('loop_start',np.arange(0,3*count,3,dtype=np.int32))
    mesh.update(calc_edges=True)
    check(not mesh.validate(),'压缩结果存在无效面')
    return mesh,trace,pinned[ids]

def compare(a,b):
    check(a['euler']==b['euler'] and a['components']==b['components']==1,'闭合件的连通或孔洞拓扑发生变化')

def project_original(src,out,edge,progress):
    """Fit the new cage to real source triangles, never to the planning mesh."""
    m=out.data
    xyz=coords(m)
    normal=np.empty(xyz.size,dtype='f')
    m.vertices.foreach_get('normal',normal)
    normals=normal.reshape(-1,3)
    u,v=edge.reshape(-1,2).T
    d=.34*np.linalg.norm(xyz[u]-xyz[v],axis=1)
    cap=np.full(len(xyz),np.inf,dtype='f')
    np.minimum.at(cap,u,d)
    np.minimum.at(cap,v,d)
    tree=BVHTree.FromObject(src,bpy.context.evaluated_depsgraph_get(),deform=False)
    fitted=xyz.copy()
    blocked=0
    for i,x in enumerate(xyz):
        if i%25000==0:progress('fit_original',80+int(i*9/len(xyz)))
        point,n,_,distance=tree.find_nearest(x)
        if n.dot(normals[i])<.7:
            blocked+=1
            continue
        fitted[i]+=(np.asarray(point,dtype='f')-x)*min(1.,float(cap[i])/max(distance,1e-15))
    del tree
    ids=corners(m).reshape(-1,4)
    # Check all four oriented corners (both possible triangulations) and pin
    # the whole quad when any of its corners would turn or collapse.
    def cross(p):
        return np.cross(np.roll(p,-1,axis=1)-p,np.roll(p,1,axis=1)-p)
    for iteration in range(12):
        rejects=0
        for start in range(0,len(ids),50000):
            quads=ids[start:start+50000]
            a=cross(xyz[quads]);b=cross(fitted[quads])
            dot=(a*b).sum(axis=2)
            aa=(a*a).sum(axis=2)
            bb=(b*b).sum(axis=2)
            bad=((dot<=0)|(dot*dot<.6*aa*bb)|(bb<.08*aa)).any(axis=1)
            rejects+=int(bad.sum())
            if bad.any():
                index=quads[bad]
                fitted[index]=xyz[index]
        if not rejects:break
    check(not rejects,'贴合未能避免局部翻面')
    moved=np.linalg.norm(fitted-xyz,axis=1)
    m.vertices.foreach_set('co',fitted.ravel())
    m.update()
    return dict(moved=int((moved>0).sum()),normal_rejected=blocked,
                max_shift=float(moved.max()),verified_against='original triangles')

def crossing_zones(out):
    bpy.context.view_layer.update()
    tree=BVHTree.FromObject(out,bpy.context.evaluated_depsgraph_get(),deform=False)
    fs=[tuple(f.vertices) for f in out.data.polygons]
    xyz=coords(out.data)
    hits=[]
    for i,j in tree.overlap(tree):
        if i<j and not set(fs[i]).intersection(fs[j]):
            group=xyz[list(fs[i]+fs[j])]
            hits.append((group.mean(0),np.linalg.norm(np.ptp(group,axis=0))))
    return hits

def build(obj,opt,progress):
    check(not set(opt)-{'target_triangles','max_error','p95_error','all_quads'},'未知高密度参数')
    goal=opt.get('target_triangles',96000)
    check(type(opt.get('all_quads',True)) is bool,'all_quads 只接受布尔值')
    check(type(goal)==int and 1000<=goal<=480000,'三角预算超出范围')
    for key in ['max_error','p95_error']:
        if key in opt:check(type(opt[key]) in (float,int) and 0<opt[key]<1e8,'无效误差阈值')
    m=obj.data
    progress('source_topology',4)
    src=closed(m)
    check(src['components']==1 and len(m.loops)==3*len(m.polygons),'高模必须是单个闭合三角网格')
    xyz=coords(m)
    pinned=np.zeros(len(xyz),dtype=np.uint8)
    density=np.linalg.norm(np.ptp(xyz,axis=0))/np.sqrt(goal)
    attempts=[]
    schedule=np.zeros(84,dtype=np.int32)
    for attempt in range(3):
        def step(stage,n):
            progress(stage if not attempt else f'refine{attempt}_'+stage,6+attempt*29+int(n*.28))
        # Default budget is for the unprotected part. Explicit budgets stay hard.
        budget=opt.get('target_triangles',goal+3*int(pinned.sum()))
        out,r=_draft(obj,src,opt,budget,pinned,schedule,step)
        hits=crossing_zones(out)
        attempts.append(dict(pinned=int(pinned.sum()),non_adjacent_pairs=len(hits)))
        if not hits:
            r['intersection_passes']=attempts
            return out,r
        progress('intersection_'+str(len(hits)),34+29*attempt)
        check(len(hits)<=500 and attempt<2,f'局部加密后仍有交叉风险，禁止提交 {attempts}')
        # Keep original triangles near both lips of every detected crossing.
        # Pinning only one lip could fuse two opposite walls.
        for center,diag in hits:
            radius=max(diag*1.45,density*1.1)*(1+attempt*.30)
            use=np.flatnonzero(np.abs(xyz[:,0]-center[0])<=radius)
            delta=xyz[use]-center
            pinned[use[np.einsum('ij,ij->i',delta,delta)<=radius*radius]]=1
        check(int(pinned.sum())<goal*.29,'需要更高的面预算以保护薄层')
        old=out.data
        bpy.data.objects.remove(out,do_unlink=True)
        if not old.users:bpy.data.meshes.remove(old)

def _draft(obj,src,opt,goal,pinned,schedule,progress):
    mesh,trace,keep=compress(obj.data,goal,progress,pinned,schedule)
    progress('proxy_check',56)
    proxy=closed(mesh)
    compare(src,proxy)
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        progress('quad_pairing',64)
        usable=list(bm.faces) if not keep.any() else [f for f in bm.faces if not any(keep[v.index] for v in f.verts)]
        bmesh.ops.join_triangles(bm,faces=usable,angle_face_threshold=.40,
            angle_shape_threshold=.82,cmp_uvs=False,cmp_vcols=False,cmp_materials=False)
        bm.normal_update()
        bm.to_mesh(mesh)
    finally:bm.free()
    mesh.update()
    check(not mesh.validate(),'候选需修正，停止提交')
    paired=closed(mesh)
    compare(src,paired)
    check(paired['quads']>0,'没有可合并的面')
    out=bpy.data.objects.new('RT Dense Draft',mesh)
    bpy.context.scene.collection.objects.link(out)
    out.matrix_world=obj.matrix_world.copy()
    final=paired
    if opt.get('all_quads',True):
        # Split each side once, also on triangle/quad interfaces. No smoothing.
        progress('conforming_quads',77)
        obj.select_set(False)
        out.select_set(True)
        bpy.context.view_layer.objects.active=out
        sub=out.modifiers.new('Conforming','SUBSURF')
        sub.subdivision_type='SIMPLE'
        sub.levels=1
        check(bpy.ops.object.modifier_apply(modifier=sub.name)=={'FINISHED'},'等分失败')
        final=closed(out.data)
        check(final['quads']==final['faces'],'补片未全四边化')
        compare(src,final)
    edge=np.empty(2*len(out.data.edges),dtype='i')
    out.data.edges.foreach_get('vertices',edge)
    fitted=None
    if opt.get('all_quads',True):
        fitted=project_original(obj,out,edge,progress)
        check(final==closed(out.data),'贴合后拓扑改变')
    valence=np.bincount(edge,minlength=len(out.data.vertices))
    poles=int((valence!=4).sum())
    progress('candidate_check',92)
    return out,dict(source=src,proxy=proxy,rounds=trace,paired=paired,output=final,options=opt,
        irregular_valence=poles,projection=fitted,
        pending_triangles=final['faces']-final['quads'],scope='geometry draft only')

def distance(src,dst,progress,label,start,end):
    """Every vertex and face centre, without building Python lists of high-res faces."""
    mesh=src.data
    tree=BVHTree.FromObject(dst,bpy.context.evaluated_depsgraph_get(),deform=False)
    pts=coords(mesh)
    loops=corners(mesh)
    offsets=np.empty(len(mesh.polygons)+1,dtype='i')
    mesh.polygons.foreach_get('loop_start',offsets[:-1])
    offsets[-1]=len(loops)
    ds=np.empty(len(pts)+len(mesh.polygons),dtype='f')
    far=-1.;worst=None
    size=100000
    for key,n,base in (('vertex',len(pts),0),('face',len(mesh.polygons),len(pts))):
        for lo in range(0,n,size):
            hi=min(n,lo+size)
            if key=='vertex':x=pts[lo:hi]
            else:
                a,b=offsets[lo],offsets[hi]
                x=np.add.reduceat(pts[loops[a:b]],offsets[lo:hi]-a,axis=0)/np.diff(offsets[lo:hi+1])[:,None]
            d=ds[base+lo:base+hi]
            d[:]=np.fromiter((tree.find_nearest(v)[3] for v in x),dtype='f',count=hi-lo)
            peak=int(d.argmax())
            if d[peak]>far:
                far=float(d[peak]);worst=dict(kind=key,index=lo+peak,xyz=x[peak].tolist())
            progress(label,start+int((end-start)*(base+hi)/len(ds)))
    check(np.isfinite(ds).all(),'距离检查出现非有限值')
    p50,p95,p99=np.quantile(ds,[.5,.95,.99])
    return dict(vertices=len(pts),centres=len(mesh.polygons),max=far,far=worst,
                p50=float(p50),p95=float(p95),p99=float(p99))

def verify(src,out,r,progress):
    check(closed(src.data)==r['source'] and closed(out.data)==r['output'],'重开拓扑不一致')
    compare(r['source'],r['output'])
    check(not crossing_zones(out),'重开后有非相邻面交叉')
    a=distance(src,out,progress,'all_original_samples',8,75)
    b=distance(out,src,progress,'back_to_original',76,97)
    for bound,k in [('max_error','max'),('p95_error','p95')]:
        if bound in r['options']:
            check(max(a[k],b[k])<=r['options'][bound],f'超出 {bound}，候选未提交')
    return dict(original_to_candidate=a,candidate_to_original=b,
        units='mesh local units',source_scale=list(src.scale),topology_preserved=True,non_adjacent_pairs=0,
        review='Check thin walls, self-intersections, highlights and remaining triangles before use')
