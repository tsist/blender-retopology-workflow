"""Single Blender object. Only native edge/vertex creases and Catmull-Clark."""
import bpy
import numpy as np
import hashlib
from .source import need,read,reduced,shell
from .construct import build,quality
from .evidence import capture,check,plans,record,joined,key
from .profiles import measure
from .distance import surface
from .intersect import audit


def arrays(me):
    me.calc_loop_triangles()
    p=np.empty(3*len(me.vertices),'f')
    q=np.empty(len(me.loops),np.int32)
    t=np.empty(3*len(me.loop_triangles),np.int32)
    me.vertices.foreach_get('co',p)
    me.loops.foreach_get('vertex_index',q)
    me.loop_triangles.foreach_get('vertices',t)
    need(len(q)==len(me.polygons)*4 and all(len(x.vertices)==4 for x in me.polygons),'non-quad')
    return p.astype(float).reshape(-1,3),q.reshape(-1,4),t.reshape(-1,3)


def evaluated(ctx,ob,level):
    if not level:return arrays(ob.data)
    mod,=ob.modifiers
    orig=mod.levels
    try:
        mod.levels=level
        ctx.view_layer.update()
        return arrays(ob.evaluated_get(ctx.evaluated_depsgraph_get()).data)
    finally:
        mod.levels=orig
        ctx.view_layer.update()


def geometry(p,q):
    return hashlib.sha256(p.astype('<f4').tobytes()+q.astype('<i4').tobytes()).hexdigest()


def geometric(p,q,e):
    a,b,c,d=np.moveaxis(p[q],1,0)
    n=np.cross(c-a,d-b)
    n/=np.linalg.norm(n,axis=1)[:,None]
    adj={(i,j):k for k,r in enumerate(q.tolist()) for i,j in zip(r,r[1:]+r[:1])}
    lo,hi=np.array([(adj[i,j],adj[j,i]) for i,j in e]).T
    nonplanar=np.max(abs(np.sum((p[q]-a[:,None])*n[:,None],axis=2)),axis=1)>.00004
    cut=(np.sum(n[lo]*n[hi],axis=1)<1.-2.e-8)|nonplanar[lo]|nonplanar[hi]
    return cut

def folds(ctx,ob,p,q):
    me=ob.data
    e=np.array([tuple(edge.vertices) for edge in me.edges])
    x=geometric(p,q,e)
    y=np.bincount(e[x].ravel(),minlength=len(p))>0
    for _ in range(4):
        me.attributes['crease_edge'].data.foreach_set('value',x.astype('f'))
        me.attributes['crease_vert'].data.foreach_set('value',y.astype('f'))
        me.update()
        ctx.view_layer.update()
        bad=[]
        for lev in (1,2):
            coords,faces,t=evaluated(ctx,ob,lev)
            a,r=quality(coords,faces)
            sel=faces[a.min(1)<.3]
            if len(sel):
                bad.append(coords[sel].reshape(-1,3))
        if not bad:
            return int(x.sum()),int(y.sum())
        # A constraint is needed near a concavity. Bind only nearby control cells.
        from .distance import TriangleIndex
        tri=q[:,[0,1,2,0,2,3]].reshape(-1,3)
        _,hit=TriangleIndex(p,tri).nearest(np.vstack(bad))
        active=np.zeros(len(p),bool)
        active[q[np.unique(hit//2)]]=True
        y[active]=True
        x[active[e].any(1)]=True
    raise ValueError('cannot preserve convexity with local crease constraints')


def spawn(ctx,points,q,rings,info):
    need(ctx.mode=='OBJECT' and not ctx.scene.render.use_simplify,'object mode and Simplify off required')
    mesh=bpy.data.meshes.new('Regrid | Control')
    obj=bpy.data.objects.new('Regrid | Part',mesh)
    try:
        mesh.from_pydata(points.tolist(),[],q.tolist())
        mesh.update()
        ctx.scene.collection.objects.link(obj)
        for kind,name,n in [('POINT','crease_vert',len(mesh.vertices)),('EDGE','crease_edge',len(mesh.edges))]:
            attr=mesh.attributes.new(name,'FLOAT',kind)
            attr.data.foreach_set('value',np.ones(n,'f'))
        for i,row in enumerate(rings):
            group=obj.vertex_groups.new(name=f'Ring {i+1:02d}')
            group.add(row,1.,'REPLACE')
        obj['rg_source']=info['sha256']
        obj['rg_control']=geometry(points,q)
        obj['rg_rings']=key(rings)
        sub=obj.modifiers.new('Creased control surface','SUBSURF')
        sub.subdivision_type='CATMULL_CLARK'
        sub.levels=sub.render_levels=2
        sub.use_limit_surface=True
        sub.use_creases=True
        sub.show_only_control_edges=True
        mesh.update()
        ctx.view_layer.update()
        obj['rg_edges'],obj['rg_corners']=folds(ctx,obj,points,q)
        return obj
    except Exception:
        dispose(obj)
        raise


def dispose(ob):
    m=ob.data
    bpy.data.objects.remove(ob,do_unlink=True)
    if m.users==0:bpy.data.meshes.remove(m)


def structure(p,q,t,chi):
    stats=shell(p,q)
    need(len(t)==stats['T'] and stats['chi']==chi,'evaluated topology changed')
    a,r=quality(p,q)
    intersects=audit(p,t)
    need(a.min()>0 and intersects['hits']==0,
         f"invalid evaluated surface angle={a.min()} intersections={intersects['pairs']}")
    return dict(stats=stats,intersections=intersects,min_angle=float(a.min()),max_angle=float(a.max()),
                sharp=int(sum(a.min(1)<3)),flat=int(sum(a.max(1)>177)),long=int(sum(r>20)),max_ratio=float(r.max()))


def inspect(ctx,obj,path,recipe,reference,thorough=False):
    v,f,s=read(path,recipe['input'])
    identity=check(ctx,obj,recipe,reference)
    reduced(s,identity['stats'])
    u=ctx.scene.unit_settings
    need(u.system=='METRIC' and abs(u.scale_length-.001)<1.e-9 and u.length_unit=='MILLIMETERS','require millimetres')
    need(np.array_equal(np.asarray(obj.matrix_world),np.eye(4)),'unexpected transform')
    need(len(obj.modifiers)==1,'single native subdivision required')
    mod=obj.modifiers[0]
    need(mod.type=='SUBSURF' and mod.subdivision_type=='CATMULL_CLARK' and mod.use_creases and
         mod.levels==mod.render_levels==2 and mod.show_render and mod.show_viewport,'subdivision changed')
    layers=[]
    by_contour={}
    for level in range(3):
        w,q,t=evaluated(ctx,obj,level)
        result=structure(w,q,t,s['chi'])
        need(len(q)==identity['stats']['F']*4**level,'wrong evaluated level')
        if level==0:need(geometry(w,q)==recipe['control']==obj['rg_control'],'control mesh changed')
        tol=.08 if level==1 else .01
        distances=surface(v,f,w,t,steps=(10,6,6)[level] if thorough else 4,refine=128 if thorough else 32)
        axial=measure(v,f,w,t,steps=64 if thorough else 18,directions=8192 if thorough else 1024)
        peak=max(distances['forward']['max_mm'],distances['reverse']['max_mm'],axial['radius'],axial['diameter'])
        need(peak<=tol,f"level {level} {peak:.8f} mm; {distances}; axial {axial['radius']}/{axial['diameter']}")
        for section in axial['columns']:
            for band in section['bands']:
                for k in band['contours']:
                    by_contour.setdefault((level,k),[]).append(band)
        layers.append(dict(**result,id=identity['id'],level=level,surface=distances,sections=axial,
                           geometry=geometry(w,q)))
    records=[]
    for plan in plans(v,f):
        bands=by_contour[(plan['level'],plan['contour'][0])]
        records.append(record(identity['id'],plan,sum(b['rays'] for b in bands),
                              max(b['radius'] for b in bands),max(b['diameter'] for b in bands)))
    joined(ctx,obj,recipe,reference,records,path)
    return dict(levels=layers,section_count=len(records),measurement=key(records))


def generate(ctx,path,expected,thorough=False):
    v,f,s=read(path,expected)
    pts,q,rings,report=build(v,f,s)
    need(len(rings)>0,'no editable cylindrical families')
    ob=spawn(ctx,pts,q,rings,s)
    try:
        recipe=dict(input=s['sha256'],control=geometry(pts,q),rings=key(rings),method='regrid')
        ref=capture(ctx,ob,recipe)
        measurements=inspect(ctx,ob,path,recipe,ref,thorough)
        return ob,dict(source=s,identity=ref,construction=report,**measurements)
    except Exception:
        dispose(ob)
        raise
