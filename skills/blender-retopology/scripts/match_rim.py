# SPDX-License-Identifier: GPL-3.0-or-later
"""Match the original level-2 evaluated mesh exactly and fair outer-rim shading.
Blender --background INPUT --offline-mode --disable-autoexec --python-exit-code 1
-P match_rim.py -- KIT PREVIEW.json INPUT_SHA256 NEW.blend
The input is the pre-apply workbench. The result is a separate static surface.
"""
import sys
import json
import hashlib
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import bpy


def get(items,field,n=3,kind=np.float32):
    a=np.empty(len(items)*n,dtype=kind)
    items.foreach_get(field,a)
    return a.reshape(-1,n) if n>1 else a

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
    w=weight[loops,None]
    new=unit(new*(1-w)+normals[loops]*w)
    mesh.normals_split_custom_set(new.tolist())
    mesh.update()
    return len(keep)

def main():
    kit,request,expected,dst=sys.argv[sys.argv.index('--')+1:]
    if not (bpy.app.background and not bpy.app.online_access and '--disable-autoexec' in sys.argv):
        raise ValueError('Use offline background Blender with disabled auto-execution')
    kit=Path(kit).resolve(strict=True)
    sys.path.insert(0,str(kit/'04'))
    from rt_workbench import core,repatch
    from rt_workbench.contract import check
    root=kit.parents[2]
    dest=Path(dst)
    check(dest.is_absolute() and dest.parent.is_dir() and dest.resolve()==dest and not dest.exists()
          and dest.suffix.lower()=='.blend' and ':' not in str(dest)[2:]
          and any(dest.is_relative_to(root/d) for d in ('work','runtime/audit')), 'Use a new work or audit .blend')
    src=Path(bpy.data.filepath)
    def digest():
        with src.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    check(digest()==expected.lower(),'Input has changed')
    ctx=bpy.context
    doc=json.loads(Path(request).read_text(encoding='utf-8-sig'))
    actions=doc['actions']
    check(len(actions)==1 and actions[0].get('mode')=='rim' and actions[0].get('action')=='patch_preview',
          'Expected one rim preview on an existing workbench')
    op=actions[0]
    report=core.execute(ctx,op)['result']
    state=core.inspect(ctx)
    obj=ctx.scene.objects[state['candidate']]
    check(len(obj.data.loops)<=120000 and not obj.data.materials and not obj.data.uv_layers and
          not obj.data.has_custom_normals and not obj.vertex_groups and not obj.data.color_attributes,
          'Use an untextured static control mesh with no authored normals, colours or groups')
    plan=repatch.region_recipe(ctx,obj,state['marks'],op)
    rim=plan['rim']
    work=obj.copy()
    work.data=obj.data.copy()
    ctx.scene.collection.objects.link(work)
    work.hide_set(False)
    data=work.data
    mark=data.attributes.new('Rim surface','INT','FACE')
    name=mark.name
    flags=np.zeros(len(data.polygons),np.int32)
    flags[report['selected_faces']]=2
    spoke=set(rim['base'])
    for f in data.polygons:
        if flags[f.index]==0 and not spoke.isdisjoint(f.vertices):
            flags[f.index]=1
    mark.data.foreach_set('value',flags)
    # The reference is exactly the uniformly smooth L2 diagnostic, not a new control cage.
    data.polygons.foreach_set('use_smooth',np.ones(len(data.polygons),bool))
    mod=work.modifiers.new('Reference L2','SUBSURF')
    mod.levels=mod.render_levels=2
    ctx.view_layer.update()
    deps=ctx.evaluated_depsgraph_get()
    ref=bpy.data.meshes.new_from_object(work.evaluated_get(deps),preserve_all_data_layers=True,depsgraph=deps)
    check(len(ref.polygons)==len(data.loops)*4,'Unexpected subdivision level')
    corrected=ref.copy()
    mask=get(ref.attributes[name].data,'value',1,np.int32)
    affected=np.repeat(mask>0,get(ref.polygons,'loop_total',1,np.int32))
    n=smooth_on_mesh(corrected,obj.matrix_world,plan['unit'],rim['center'],rim['axis'],
                     rim['rb'],
                     rim['rt'],rim['ri'],abs((plan['coords'][rim['base'][0]]-rim['center']).dot(rim['axis'])),affected)
    def exact(a,b):
        a.calc_loop_triangles()
        b.calc_loop_triangles()
        check(np.array_equal(get(a.vertices,'co'),get(b.vertices,'co')) and
              np.array_equal(get(a.loop_triangles,'vertices',3,np.int32),get(b.loop_triangles,'vertices',3,np.int32)),
              'Surface changed')
    exact(ref,corrected)
    check(np.all(np.isfinite(get(corrected.corner_normals,'vector'))),'Non-finite normals')
    outside=~affected
    if np.any(outside):
        residual=get(corrected.corner_normals,'vector')[outside]-get(ref.corner_normals,'vector')[outside]
        check(np.max(np.abs(residual))<=1.e-5,'Normals outside the rim changed')
    bpy.data.objects.remove(work,do_unlink=True)
    if not data.users:
        bpy.data.meshes.remove(data)
    check(corrected.has_custom_normals and digest()==expected.lower(),'Reference changed')
    scene=bpy.data.scenes.new('Fixed L2 profile')
    scene.unit_settings.system=ctx.scene.unit_settings.system
    scene.unit_settings.scale_length=plan['unit']
    objects=[]
    for label,m in (('Reference L2',ref),('Matched L2',corrected)):
        item=bpy.data.objects.new(label,m)
        item.matrix_world=obj.matrix_world
        item['source_control']=obj.name
        item['rim_faces']=name
        item['role']=label
        scene.collection.objects.link(item)
        objects.append(item)
    ctx.window.scene=scene
    ctx.view_layer.update()
    a,b=objects
    a.hide_set(True)
    a.hide_render=True
    b.select_set(True)
    ctx.view_layer.objects.active=b
    check(not dest.exists(),'Output exists')
    # A full file keeps the original workbench scene available and opens on
    # the static comparison without a library-only loading warning.
    ctx.preferences.filepaths.save_version=0
    check(bpy.ops.wm.save_as_mainfile(filepath=str(dest),copy=True,compress=True,relative_remap=True)=={'FINISHED'},
          'Could not save matched L2')
    check(digest()==expected.lower(),'Source changed during export')
    print('RIM_MATCH',json.dumps(dict(reference=a.name,result=b.name,vertices=len(ref.vertices),
          faces=len(ref.polygons),smoothed=n,output=str(dest)),ensure_ascii=True))


if __name__=='__main__':
    main()
