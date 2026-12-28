"""Full closed manifold test for triangle and quad Blender meshes in object space.
Compile mesh_stats.cpp once with scripts/build_native.ps1. No file I/O on the meshes.
This is a topological and face degeneracy check, not a self-intersection test.
"""
import ctypes as C
from pathlib import Path
import numpy as np

_errors = {
    1:'边与角点总数不符合封闭三四边网格，或超出处理规模',
    2:'仅支持三角和四边面',3:'顶点越界',4:'存在非有限坐标',
    5:'同面重复顶点或重合顶点',6:'退化或共线角点',7:'四边面自交',
    8:'边号越界',9:'面角与实际边不一致',10:'一条边关联超过两面',
    11:'同一条边两侧绕向相同',12:'闭合重叠的反向重复面',13:'边界或松散边',
    14:'未被面使用的孤立点',15:'同一顶点有多个面扇区',16:'顶点扇区不闭合',
    17:'相同端点存在重复边',18:'本地校验器内存或执行异常'
}

def _buffer(seq,name,width=1,dtype=np.int32):
    a=np.empty(len(seq)*width,dtype=dtype)
    seq.foreach_get(name,a)
    return a

def closed(mesh):
    """Return counts for one or more disjoint closed components, or raise ValueError."""
    if mesh.is_editmode:
        raise ValueError('原密度复核需先退出编辑模式')
    v,e,f,l=(len(seq) for seq in (mesh.vertices,mesh.edges,mesh.polygons,mesh.loops))
    if not (3<=v<=16_000_000 and 3<=e<=64_000_000 and 2<=f<=32_000_000
            and l==2*e and 3*f<=l<=4*f):
        raise ValueError(_errors[1])
    library=C.CDLL(str(Path(__file__).resolve().with_name('stats.dll')))
    check=library.rt_closed
    check.argtypes=[C.c_int]*4+[C.c_void_p]*5+[C.POINTER(C.c_int)]
    check.restype=C.c_int
    data=(_buffer(mesh.vertices,'co',3,np.float32),_buffer(mesh.edges,'vertices',2),
          _buffer(mesh.polygons,'loop_start'),_buffer(mesh.loops,'vertex_index'),
          _buffer(mesh.loops,'edge_index'))
    result=(C.c_int*2)()
    code=check(v,e,f,l,*(a.ctypes.data for a in data),result)
    if code:
        field='顶点' if 14<=code<=17 else '边' if code==13 else '面'
        message=_errors[code]
        if code not in (1,18):
            message+=f'（{field} {result[0]}）'
        raise ValueError(message)
    components,quads=result
    return dict(vertices=v,edges=e,faces=f,quads=quads,triangles=f-quads,
                euler=v-e+f,components=components,closed=True,oriented=True,
                single_fan=True,isolated=0,degenerate=0)
