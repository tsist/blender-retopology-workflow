"""Offline local patch wire comparison. Run under Blender with source result request candidate output."""
import bpy,sys,json
import numpy as np
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import view
from retopo_paths import ROOT
if bpy.app.online_access or '--disable-autoexec' not in sys.argv:raise ValueError('Require --offline-mode --disable-autoexec')
src,dst,request,meshname,out=sys.argv[sys.argv.index('--')+1:]
out=Path(out).resolve()
if out.suffix.lower()!='.png' or out.exists() or not any(out.is_relative_to(ROOT/s) for s in ('work','runtime/audit')):raise ValueError('New work or audit .png only')
def read(file,name):
    bpy.ops.wm.open_mainfile(filepath=str(file),load_ui=False,use_scripts=False)
    o=bpy.data.objects[name]
    x=np.array([o.matrix_world@v.co for v in o.data.vertices])
    poly=[tuple(p.vertices) for p in o.data.polygons]
    return x.astype(float),poly
def unit(x):
    return x/np.linalg.norm(x)
def main():
    r=json.loads(Path(request).read_text('utf-8-sig'))
    sel=r['editable'];pins=r['fixed']
    X,F=read(Path(src),r['object'])
    Y,G=read(Path(dst),meshname)
    if F!=G or X.shape!=Y.shape:raise ValueError('Expected preserved topology')
    if not all(isinstance(a,list) and all(type(k)==int and 0<=k<len(X) for k in a) for a in (sel,pins)):raise ValueError('Use explicit vertex index lists')
    sel=set(sel);pins=set(pins)
    if not sel or not pins:raise ValueError('Empty patch or locks')
    # isolate local patch with adjacent unchanged ring only
    region=[p for p in F if sel.intersection(p)]
    ids=sorted(set().union(*map(set,region)))
    lk={v:i for i,v in enumerate(ids)}
    delta=Y-X
    q=np.linalg.norm(delta,axis=1)
    warn=set(np.where(q>q.max()*.30)[0].tolist())
    print(meshname,len(ids),X[ids].min(0),X[ids].max(0),len(warn))
    mesh=bpy.data.meshes.new('crop')
    mesh.from_pydata(X[ids].tolist(),[],[tuple(lk[v] for v in p) for p in region])
    mesh.update()
    mesh.calc_loop_triangles()
    edge={i for i,e in enumerate(mesh.edges) if set(ids[k] for k in e.vertices)<=pins}
    label={'bad':{i for i,p in enumerate(region) if warn.intersection(p)},'protect':set(),'locked':edge}
    view.PALETTE[0]=[238,242,245]
    view.PALETTE[1]=[182,204,219]
    view.PALETTE[2]=[32,51,66]
    view.PALETTE[5]=[38,158,137]
    view.W,view.H,view.S=490,640,2
    axis=np.linalg.eigh(np.cov(X[sorted(sel)].T))[1][:,-1]
    if axis[2]<0:axis=-axis

    strongest=-delta[q.argmax()]
    if q.max()<1e-10 or not warn.issubset(sel-pins):raise ValueError('Inspect changed region before preview')
    eye=strongest-axis*(strongest@axis)
    if np.linalg.norm(eye)<1e-10:eye=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    eye=unit(eye)
    print('strongest eye',eye)
    ref=np.vstack((X[ids],Y[ids])).mean(0)
    frames=[]
    for theta in (1.55,-.28):
        front=eye*np.cos(theta)+np.cross(axis,eye)*np.sin(theta)
        right=unit(np.cross(axis,front))
        rot=np.column_stack((right,-front,axis))
        both=np.vstack((X[ids]-ref,Y[ids]-ref))@rot
        bounds=np.vstack((both.min(0),both.max(0)))
        frames.append(np.hstack([view.preview(mesh,np.vstack(((Z[ids]-ref)@rot,bounds)),np.array([0.,-1.,0.]),label) for Z in [X,Y]]))
    for frame in frames:
        a,b=np.split(frame,2,axis=1)
        ref=np.any(a!=view.PALETTE[0],axis=2)
        cur=np.any(b!=view.PALETTE[0],axis=2)
        edge=ref & ~(np.roll(ref,1,1)&np.roll(ref,-1,1))
        gap=edge & ~(cur|np.roll(cur,2,1)|np.roll(cur,-2,1))
        b[gap|np.roll(gap,1,1)]=[217,81,32]
    pix=np.vstack(frames)
    view.H,view.W=pix.shape[:2]
    pix[view.H//2-1:view.H//2+1]=[217,225,231]
    pix[:,view.W//2-1:view.W//2+1]=[217,225,231]
    with out.open('xb') as h:h.write(view.encode(pix))
main()
