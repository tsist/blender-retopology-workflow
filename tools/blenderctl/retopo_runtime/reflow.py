"""Blender 5.x • offline helpers for independent quad cages.
All exposed distances / points are in world-space Blender units.
No automatic part recognition. A source is one isolated shell, not a stack of garments.
"""
import math
from operator import index
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def _tree(obj):
    if obj.type!='MESH' or not len(obj.data.polygons) or len(obj.modifiers) or obj.data.shape_keys:
        raise ValueError('Supply an applied non-empty ordinary source mesh without keys or modifiers')
    obj.data.calc_loop_triangles()
    if abs(obj.matrix_world.to_3x3().determinant())<1e-12:
        raise ValueError('Singular transform')
    return BVHTree.FromPolygons([obj.matrix_world@v.co for v in obj.data.vertices],
                                [p.vertices[:] for p in obj.data.loop_triangles],all_triangles=True)

def section_loops(source, centers, axis, spokes, *, max_distance):
    """Sample inside-out rings on a single star-shaped surface. +X first, or +Y near X.
    Right-handed about axis. Caller must segment before sampling and check the resulting rings.
    """
    n=index(spokes)
    z=Vector(axis).normalized()
    if n<4 or n>4096 or n%2 or not z.length or not math.isfinite(z.length+max_distance) or max_distance<=0:
        raise ValueError('Expected a valid axis, positive finite range and even count in [4,4096]')
    tree=_tree(source)
    seed=Vector((1,0,0) if abs(z.x)<.95 else (0,1,0))
    x=(seed-z*z.dot(seed)).normalized()
    y=z.cross(x)
    result=[]
    for j,c in enumerate(centers):
        ring=[]
        c=Vector(c)
        if not math.isfinite(c.length):
            raise ValueError('Invalid center')
        for i in range(n):
            a=math.tau*i/n
            d=x*math.cos(a)+y*math.sin(a)
            p,normal,_,r=tree.ray_cast(c,d,max_distance)
            if p is None or normal.dot(d)<=1e-4 or r<1e-8:
                raise ValueError(f'Section {j}, spoke {i} missed the intended outer surface')
            ring.append(p)
        result.append(ring)
    if not result:
        raise ValueError('No section centers')
    return result

def fit_patch(obj, source, indices, pinned, *, max_distance, iterations=2):
    """Relax tangentially and reproject selected vertices to one applied mesh.
    No remeshing or implicit attribute transfer. All point indices refer to the current draft.
    Only unsigned displacement and normal consistency are tested; check folds and layer choices.
    """
    if obj==source or obj.type!='MESH' or obj.mode!='OBJECT' or source.mode!='OBJECT':
        raise ValueError('Select two distinct object-mode meshes')
    if obj.data.shape_keys or len(obj.modifiers) or any(v.groups for v in obj.data.vertices):
        raise ValueError('Repair an unbound draft without keys, weights or modifiers')
    if not math.isfinite(max_distance) or max_distance<=0 or not 1<=index(iterations)<=30:
        raise ValueError('Positive distance and 1-30 iterations required')
    if not obj.users_collection or abs(obj.matrix_world.to_3x3().determinant())<1e-12:
        raise ValueError('Draft needs a collection and non-singular transform')
    sel,locks={index(i) for i in indices},{index(i) for i in pinned}
    move=sel-locks
    if not move or min(sel|locks)<0 or max(sel|locks)>=len(obj.data.vertices):
        raise ValueError('No movable vertices or stale indices')
    tree=_tree(source)
    adjacency={i:[] for i in move}
    for e in obj.data.edges:
        i,j=e.vertices
        if i in move:adjacency[i].append(j)
        if j in move:adjacency[j].append(i)
    original=[obj.matrix_world@v.co for v in obj.data.vertices]
    current=original.copy()
    inv=obj.matrix_world.inverted()
    nt=inv.transposed().to_3x3()
    for _ in range(iterations):
        updated={}
        for i in sorted(move):
            if not adjacency[i]:raise ValueError(f'Loose vertex {i}')
            p=current[i]
            avg=sum((current[j] for j in adjacency[i]),Vector())/len(adjacency[i])
            n=(nt@obj.data.vertices[i].normal).normalized()
            delta=avg-p
            seed=p+(delta-n*delta.dot(n))*.22
            hit,normal,_,dist=tree.find_nearest(seed,max_distance)
            if hit is None or (hit-original[i]).length>max_distance or normal.dot(n)<.25:
                raise ValueError(f'Vertex {i} outside tolerance or wrong surface orientation')
            updated[i]=hit
        for i,v in updated.items():current[i]=v
    obj.data.calc_loop_triangles()
    for tri in obj.data.loop_triangles:
        a,b,c=tri.vertices
        if a not in move and b not in move and c not in move:continue
        old=(original[b]-original[a]).cross(original[c]-original[a])
        new=(current[b]-current[a]).cross(current[c]-current[a])
        if old.dot(new)<=.01*old.length_squared:
            raise ValueError(f'Fold or collapse at polygon {tri.polygon_index}')
    copy=obj.copy()
    copy.data=obj.data.copy()
    copy.name=obj.name+'.Refit'
    copy.data.name=copy.name
    for i in move:copy.data.vertices[i].co=inv@current[i]
    copy.data.update()
    changed={i for i in move if obj.data.vertices[i].co!=copy.data.vertices[i].co}
    report=dict(changed_vertices=len(changed),max_move=max((current[i]-original[i]).length for i in move),
                locked_vertices=len(original)-len(move),
                outside_changed=sum(v.co!=copy.data.vertices[v.index].co for v in obj.data.vertices if v.index not in move))
    obj.users_collection[0].objects.link(copy)
    copy.matrix_world=obj.matrix_world
    return copy,report
