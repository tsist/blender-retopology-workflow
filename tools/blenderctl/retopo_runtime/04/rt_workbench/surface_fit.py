# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind a quad detail surface to the live L2 cage, without an old scene object.

The carrier stores (u, v, signed height) in place of positions. Its connectivity
is the reference's L2 sampling grid. Every rendered point is reconstructed from
three live L2 points, never sampled from an old surface or a normal map.
"""
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from .contract import check
from .geometry import clone, dispose, topology

TAG = 'rt04_l2_fit'
KEYS = ('rt_l2_a', 'rt_l2_b', 'rt_l2_c')


def field(items, key, n=3, dtype=np.float32):
    data = np.empty(len(items)*n, dtype)
    items.foreach_get(key, data)
    return data.reshape((-1,n))


def positions(mesh):
    return field(mesh.vertices, 'co').astype(np.float64)


def triangles(mesh):
    mesh.calc_loop_triangles()
    return field(mesh.loop_triangles, 'vertices', 3, np.int32)


def coordinates(v, t, p, matrix):
    # Nearest triangle in millimetres, in a translated frame for float BVHs.
    origin = v.mean(0)
    local = (v-origin) @ matrix
    tree = BVHTree.FromPolygons(local.tolist(), t.tolist(), all_triangles=True)
    near = [tree.find_nearest(x) for x in ((p-origin) @ matrix).tolist()]
    ids = t[[q[2] for q in near]]
    a,b,c = v[ids].transpose(1,0,2)
    x,y,r = b-a,c-a,p-a
    n = np.cross(x,y)
    scale = np.linalg.norm(n,axis=1)
    check(np.all(scale>0),'二级细分有零面积三角面，无法绑定')
    n /= scale[:,None]
    def dot(z):
        return np.einsum('ij,ij->i',z,n)
    coeff = np.column_stack((dot(np.cross(r,y))/scale, dot(np.cross(x,r))/scale, dot(r)))
    check(np.isfinite(coeff).all(),'绑定坐标无效')
    # Use an exact anchor at shared vertices. Cyclic permutations keep the
    # winding and avoid introducing a+(b-a) roundoff on unaffected surfaces.
    for j in (0,1,2):
        same=np.all(v[ids[:,j]]==p,axis=1)
        ids[same]=np.roll(ids[same],-j,axis=1)
        coeff[same]=0
    return ids, coeff, max(q[3] for q in near)


def graph(group, table, count):
    group.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    def node(kind, x, y, **attrs):
        obj=group.nodes.new(kind)
        obj.location=(x,y)
        for k,v in attrs.items():
            setattr(obj,k,v)
        return obj
    def link(src,dst):
        group.links.new(src,dst)
    def vector(op,u,v,x,y):
        m=node('ShaderNodeVectorMath',x,y,operation=op)
        link(u,m.inputs[0])
        if v is not None:
            link(v,m.inputs['Scale' if op=='SCALE' else 1])
        return m.outputs[0]
    live=node('NodeGroupInput',-1300,500).outputs[0]
    info=node('GeometryNodeObjectInfo',-1200,-640,transform_space='ORIGINAL')
    info.inputs['Object'].default_value=table
    pos=node('GeometryNodeInputPosition',-1260,90).outputs[0]
    xyz=node('ShaderNodeSeparateXYZ',-510,-610)
    link(pos,xyz.inputs[0])
    abc=[]
    for i,key in enumerate(KEYS):
        y=390-i*315
        attr=node('GeometryNodeInputNamedAttribute',-1000,y-100,data_type='INT')
        attr.inputs['Name'].default_value=key
        sample=node('GeometryNodeSampleIndex',-755,y,data_type='FLOAT_VECTOR',domain='POINT')
        link(live,sample.inputs['Geometry'])
        link(pos,sample.inputs['Value'])
        link(attr.outputs['Attribute'],sample.inputs['Index'])
        abc.append(sample.outputs['Value'])
    a,b,c=abc
    x=vector('SUBTRACT',b,a,-490,220)
    y=vector('SUBTRACT',c,a,-490,-30)
    normal=vector('NORMALIZE',vector('CROSS_PRODUCT',x,y,-280,-260),None,-70,-260)
    u=vector('SCALE',x,xyz.outputs[0],-50,250)
    v=vector('SCALE',y,xyz.outputs[1],-50,40)
    h=vector('SCALE',normal,xyz.outputs[2],150,-240)
    delta=vector('ADD',vector('ADD',u,v,160,170),h,370,95)
    setpos=node('GeometryNodeSetPosition',815,70)
    link(info.outputs['Geometry'],setpos.inputs['Geometry'])
    link(vector('ADD',a,delta,590,110),setpos.inputs['Position'])
    geo=setpos.outputs[0]
    for i,key in enumerate(KEYS):
        remove=node('GeometryNodeRemoveAttribute',1030+i*205,70)
        link(geo,remove.inputs['Geometry'])
        remove.inputs['Name'].default_value=key
        geo=remove.outputs[0]
    size=node('GeometryNodeAttributeDomainSize',350,620)
    link(live,size.inputs['Geometry'])
    ok=node('FunctionNodeCompare',640,620,data_type='INT',operation='EQUAL')
    ia,ib=[i for i in ok.inputs if i.enabled][:2]
    link(size.outputs['Point Count'],ia)
    ib.default_value=count
    switch=node('GeometryNodeSwitch',1670,440,input_type='GEOMETRY')
    link(ok.outputs[0],switch.inputs['Switch'])
    link(live,switch.inputs['False'])
    link(geo,switch.inputs['True'])
    link(switch.outputs[0],node('NodeGroupOutput',1900,450).inputs[0])


def evaluated(ctx, obj):
    ctx.view_layer.update()
    return obj.evaluated_get(ctx.evaluated_depsgraph_get()).data


def subdivide(obj):
    obj.hide_set(False)
    m=obj.modifiers.new('二级细分','SUBSURF')
    m.levels=m.render_levels=2
    m.show_only_control_edges=True


def preflight(ctx, obj, tolerance):
    check(0<tolerance<=.01,'二级保形公差上限为 0.01 mm')
    check(not obj.vertex_groups and not obj.data.materials,
          '细分保形适用于未绑定、未分材质的白模，保留带权重或材质的原稿')
    check(not ctx.scene.render.use_simplify,'请先关闭场景简化，核对真实二级细分')
    check(len(obj.data.loops)<=125000,'细分保形请先截取独立部件')


def result_digest(ctx,obj):
    from hashlib import sha256
    check(not ctx.scene.render.use_simplify,'请关闭场景简化再验收二级保形')
    check(obj.visible_get(),'请显示控制笼，再核对实际细分')
    mesh=evaluated(ctx,obj)
    check(len(mesh.polygons)==obj.modifiers[1].node_group['rt04_detail_faces'],
          '细分保形已失效，请检查修改器与点序')
    digest=sha256()
    digest.update(field(mesh.vertices,'co').tobytes())
    digest.update(triangles(mesh).tobytes())
    return digest.hexdigest()


def fingerprint(obj):
    from .geometry import sha, mesh_digest
    sub,mod=obj.modifiers
    group=mod.node_group
    nodes=[]
    for n in group.nodes:
        params=[]
        for k in ('operation','data_type','input_type','domain','transform_space','clamp'):
            if hasattr(n,k):params.append((k,getattr(n,k)))
        for i,s in enumerate(n.inputs):
            if not s.enabled or s.is_linked or not hasattr(s,'default_value'):continue
            value=s.default_value
            if isinstance(value,bpy.types.Object):
                value=mesh_digest(value)
            elif hasattr(value,'__len__') and not isinstance(value,str):
                value=list(value)
            params.append((i,value))
        nodes.append((n.name,n.bl_idname,n.mute,params))
    links=sorted((l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier,l.is_muted)
                 for l in group.links)
    return sha([mesh_digest(obj,ignore_positions=True),group[TAG],sub.use_limit_surface,mod.show_viewport,mod.show_render,
                sub.levels,sub.render_levels,sub.quality,sub.subdivision_type,
                sub.show_viewport,sub.show_render,sub.use_creases,sub.boundary_smooth,nodes,links])


def mark_rim(data, plan, marks):
    # Flat STL facets make a visible shading seam if smoothed only one row down.
    # Follow the connected cylindrical walls, never a neighbouring concentric shell.
    from collections import defaultdict
    from .repatch import edge_protection
    rim=plan['rim']
    blocked=edge_protection(data,marks)
    locked=set(marks['protect'])
    neighbours=defaultdict(list)
    for f in data.polygons:
        for i in f.loop_indices:
            neighbours[data.loops[i].edge_index].append(f.index)
    region=set(plan['region'])
    mask=np.zeros(len(data.polygons),np.int32)
    mask[list(region)]=2
    center,axis=rim['center'],rim['axis']
    def on_wall(i,r):
        x=plan['coords'][i]-center
        return abs((x-axis*x.dot(axis)).length-r)<min(.25*plan['tolerance']*.001,r*.0005)
    def inward_wall(f):
        # Let the shading continue down an inward taper at the mouth, but
        # stop at a horizontal step, the opposite cap or a widening socket.
        points=[plan['coords'][i]-center for i in f.vertices]
        heights=[p.dot(axis) for p in points]
        radii=[(p-axis*h).length for p,h in zip(points,heights)]
        eps=.25*plan['tolerance']*.001
        return (max(heights)<=eps and min(radii)>eps and max(radii)<=rim['ri']+eps
                and max(heights)-min(heights)>max(radii)-min(radii)+eps)
    for loop,r in ((rim['base'],rim['rb']),(rim['bore'],rim['ri'])):
        ids=set(loop)
        pending=[e.index for e in data.edges if set(e.vertices)<=ids]
        seen=set()
        while pending:
            e=pending.pop()
            if e in seen or e in blocked or len(neighbours[e])!=2:continue
            seen.add(e)
            for j in neighbours[e]:
                if mask[j] or j in locked:continue
                f=data.polygons[j]
                if not all(on_wall(i,r) for i in f.vertices):
                    if loop is not rim['bore'] or not inward_wall(f):continue
                mask[j]=1
                pending.extend(data.loops[i].edge_index for i in f.loop_indices)
    attr=data.attributes.new('rt_l2_rim','INT','FACE')
    attr.data.foreach_set('value',mask)
    data.update()
    return attr.name


def shade(mesh, output, plan, key):
    # Same local fairing as match_rim.py. Encode tangent-space split normals
    # on the detail mesh only. The position reconstruction never reads normals.
    marker=mesh.attributes[key]
    region=get(marker.data,'value',1,np.int32)>0
    mesh.attributes.remove(marker)
    smooth=get(mesh.polygons,'use_smooth',1,bool)
    mesh.polygons.foreach_set('use_smooth',smooth|region)
    mesh.update()
    rim=plan['rim']
    height=abs((plan['coords'][rim['base'][0]]-rim['center']).dot(rim['axis']))
    return smooth_on_mesh(mesh,output.matrix_world,plan['unit'],rim['center'],rim['axis'],
                          rim['rb'],rim['rt'],rim['ri'],height,np.repeat(region,4))


def get(items,key,n=3,kind=np.float32):
    a=field(items,key,n,kind)
    return a if n>1 else a.ravel()

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)

def smooth_on_mesh(mesh,matrix,scale,center,axis,radius,tip,bore,height,affected):
    M=np.array(matrix)
    p=(get(mesh.vertices,'co')@M[:3,:3].T+M[:3,3])*scale-np.array(center)
    axis=np.array(axis)
    z=p@axis
    vec=p-z[:,None]*axis
    r=np.linalg.norm(vec,axis=1)
    radial=unit(vec)
    vnorm=unit(get(mesh.vertices,'normal')@np.linalg.inv(M[:3,:3]))
    # Slope along each section of the surface of revolution, averaged across azimuth.
    tilt=np.arctan2(vnorm@axis,np.einsum('ij,ij->i',vnorm,radial))
    loops=get(mesh.loops,'vertex_index',1,np.int32)
    new=get(mesh.corner_normals,'vector')
    ids=np.unique(loops[affected])
    keep=ids[(r[ids]>tip-(tip-bore)*.47)&(z[ids]>-height*2)&(r[ids]<radius*1.06)]
    if not 32<=len(keep)<=24000:
        raise ValueError("Rim resolution outside the supported range")
    level=z[keep]/height
    anchors=np.linspace(-2.,.015,104)
    delta=np.abs(anchors[:,None]-level[None,:])
    sigma=.112
    w=np.exp(-(delta/sigma)**2)
    pred=(w@np.clip(tilt[keep],0.,np.pi/2))/np.maximum(w.sum(1),1e-18)
    pred=np.maximum.accumulate(pred)
    angle=np.interp(z/height,anchors,pred)
    nv=unit(np.cos(angle[:,None])*radial+np.sin(angle[:,None])*axis)
    blend=np.clip((r-tip)/(tip-bore)*4+1.6,0,1)*np.clip((z/height+1.9)*1.6,0,1)
    weight=np.zeros(len(z))
    weight[keep]=blend[keep]
    # Fit the normals that Blender actually interpolates in each triangle.
    # Use interior samples and one-ring hats, then normalise again.
    mesh.calc_loop_triangles()
    tri=get(mesh.loop_triangles,'vertices',3,np.int32)
    tri=tri[np.all(weight[tri]>.999,axis=1)]
    b=np.array([[1/3]*3,[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    xyz=(p[tri].transpose(0,2,1)@b.T).transpose(0,2,1)
    levels=xyz@axis
    theta=np.interp(levels/height,anchors,pred)
    aim=unit(xyz-levels[:,:,None]*axis)*np.cos(theta)[:,:,None]+np.sin(theta)[:,:,None]*axis
    for step in range(5):
        error=aim-unit((nv[tri].transpose(0,2,1)@b.T).transpose(0,2,1))
        correction=(b.T@error).reshape(-1,3)
        sums=np.zeros_like(nv)
        np.add.at(sums,tri.ravel(),correction)
        d=np.bincount(tri.ravel(),minlength=len(nv))
        nv=unit(nv+.7*sums/np.maximum(1,d[:,None]))
    normals=unit(nv@M[:3,:3])
    w=weight[loops,None]*affected[:,None]
    new=unit(new*(1-w)+normals[loops]*w)
    mesh.normals_split_custom_set(new.tolist())
    mesh.update()
    return len(keep)

def fit(ctx, source, output, plan, marks):
    tolerance=plan['tolerance']
    preflight(ctx,source,tolerance)
    check(max(len(o.data.loops) for o in (source,output))<=125000,'细分保形请先截取独立部件')
    ref=clone(ctx,source,'RT sampling')
    mesh=table=group=None
    try:
        key=mark_rim(ref.data,plan,marks)
        subdivide(ref)
        subdivide(output)
        reference=evaluated(ctx,ref)
        p=positions(reference)
        faces=triangles(reference)
        mesh=bpy.data.meshes.new_from_object(ref.evaluated_get(ctx.evaluated_depsgraph_get()))
        mesh.name='RT L2 · 局部绑定网格'
        check(len(mesh.polygons)==4*len(source.data.loops),'原稿未按二级细分求值')
        shaded=shade(mesh,output,plan,key)
        driver=evaluated(ctx,output)
        check(len(driver.polygons)==4*len(output.data.loops),'新控制笼未按二级细分求值')
        v,t=positions(driver),triangles(driver)
        matrix=np.array(output.matrix_world)[:3,:3].T*(1000*ctx.scene.unit_settings.scale_length)
        ids,coeff,before=coordinates(v,t,p,matrix)
        check(all(mesh.attributes.get(k) is None for k in KEYS),'已有同名绑定属性')
        mesh.vertices.foreach_set('co',coeff.astype(np.float32).ravel())
        for i,key in enumerate(KEYS):
            attr=mesh.attributes.new(key,'INT','POINT')
            attr.data.foreach_set('value',ids[:,i].copy())
        mesh.update()
        table=bpy.data.objects.new('RT L2 · 局部坐标',mesh)
        table['rt04_l2_data']=True
        group=bpy.data.node_groups.new('RT L2 · 轮廓绑定','GeometryNodeTree')
        group[TAG]=topology(output.data)
        group['rt04_detail_faces']=len(mesh.polygons)
        graph(group,table,len(v))
        mod=output.modifiers.new('轮廓保形 · 固定拓扑','NODES')
        mod.node_group=group
        actual=evaluated(ctx,output)
        q=positions(actual)
        check(q.shape==p.shape and np.array_equal(faces,triangles(actual)),
              '绑定后实际细分三角划分已改变，拒绝接收')
        # Equal loop triangles give an upper bound for BOTH entire surfaces:
        # the same barycentric weights in either triangle interpolate residuals
        # whose norm cannot exceed the largest vertex residual.
        err=float(np.linalg.norm((q-p)@matrix,axis=1).max())
        check(err<=tolerance<=.01,f'细分后双向误差上界 {err:.6g} mm 超出公差')
        return dict(shaded=shaded,level=2,driver_points=len(v),detail_points=len(q),detail_faces=len(actual.polygons),
                    before_reference_vertices_mm=before,bound_mm=err,limit_mm=tolerance)
    except Exception:
        if group:
            bpy.data.node_groups.remove(group,do_unlink=True)
        if table:
            bpy.data.objects.remove(table,do_unlink=True)
        if mesh and not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise
    finally:
        dispose(ref)
