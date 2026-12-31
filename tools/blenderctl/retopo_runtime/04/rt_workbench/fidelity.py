# SPDX-License-Identifier: GPL-3.0-or-later
"""Profile-aware bands. Inputs are validated in repatch before replacing any face."""
from collections import defaultdict
from math import dist, fsum, pi, sin
from statistics import median
from mathutils import Vector
from .contract import check
from .charts import perforated


def pairs(seq):
    return zip(seq, seq[1:]+seq[:1])


def centre(coords, ids):
    return Vector(tuple(fsum(coords[i][k] for i in ids)/len(ids) for k in range(3)))


def radius(coords, ids, c):
    return median(dist(coords[i],c) for i in ids)


def grow_rim(region, borders, coords, faces, marks):
    """The seed denotes a flat annulus. Include exactly its outer neighbouring course."""
    check(len(borders)==2,'从顶面平环选一张面，或显式选择平环和整圈外倒角')
    outer=max(borders,key=lambda r:radius(coords,r,centre(coords,r)))
    rim=set(outer)
    region=region | {i for i,q in enumerate(faces) if not rim.isdisjoint(q)}
    check(region.isdisjoint(marks['protect']),'外倒角触及保护面')
    return region


def rim_geometry(coords, faces, region, rings, tolerance):
    check(len(rings)==2 and min(map(len,rings))>=8,'需要完整同轴平环及外倒角')
    base, bore=sorted(rings,key=lambda r:-radius(coords,r,centre(coords,r)))
    inside=sorted({i for j in region for i in faces[j]} - set(base) - set(bore))
    check(8<=len(inside)<=2048 and max(map(len,rings))<=2048,'选区内必须只有一圈倒角转折点')
    cb,ci,ct=[centre(coords,r) for r in (base,bore,inside)]
    rb,ri,rt=[radius(coords,r,c) for r,c in ((base,cb),(bore,ci),(inside,ct))]
    eps=min(tolerance*.001*.25, rb*.0005)
    check(rb>rt>ri>eps and dist(ci,cb)>eps and dist(ci,ct)<eps,'轮廓须为同心顶面及向内收的外倒角')
    axis=(ci-cb).normalized()
    for ring,c,r in ((base,cb,rb),(inside,ct,rt),(bore,ci,ri)):
        check(all(abs(dist(coords[i],c)-r)<eps and abs((coords[i]-c).dot(axis))<eps for i in ring),
              '环线不圆、偏心或存在有意起伏，保留原轮廓')
    for ring,r in ((base,rb),(bore,ri)):
        chord=2*r*sin(pi/len(ring))
        check(all(abs(dist(coords[i],coords[j])-chord)<eps*3 for i,j in pairs(ring)),
              '固定端并非均匀圆环')
    ids=set(inside)
    links=defaultdict(set)
    for j in region:
        q=faces[j]
        for u,v in pairs(q):
            if u in ids and v in ids:
                links[u].add(v)
                links[v].add(u)
    chord=2*rt*sin(pi/len(ids))
    check(all(len(links[u])==2 and all(abs(dist(coords[u],coords[v])-chord)<eps*3
          for v in links[u]) for u in ids),'倒角转折线不连续或不等分')
    top=[ci+(coords[i]-cb).normalized()*rt for i in base]
    bore=bore[::-1]
    j=min(range(len(bore)),key=lambda k:dist(top[0],coords[bore[k]]))
    bore=bore[j:]+bore[:j]
    return dict(base=base,bore=bore,top=top,axis=axis,center=ci,rt=rt,ri=ri,rb=rb,
                bevel=dist(coords[base[0]],top[0]),old_segments=len(inside))


def rim_variants(plan):
    """Make the bevel regular; put the change in valence away from the highlight."""
    rim=plan['rim']
    base,bore,top,center=[rim[k] for k in ('base','bore','top','center')]
    n=len(base)
    V=plan['coords']
    rows=plan['target']
    check(5<=rows<=64 and max(n,len(bore))*rows<=4096,'顶面需要 5 至 64 排，且不超过 4096 面')
    # Project onto an orthonormal frame to avoid losing planar precision far from the origin.
    x=(top[0]-center).normalized()
    y=rim['axis'].cross(x).normalized()
    def flat(p):
        return ((p-center).dot(x),(p-center).dot(y),0.)
    for cuts in (2,3,1):
        # A regular buffer row separates the curved crown from all transition poles.
        spacing=min(plan['depth']/rows, rim['bevel']/cuts)
        scale=1-spacing/rim['rt']
        guide=[center+(p-center)*scale for p in top]
        patch=perforated(list(map(flat,guide)),[flat(V[i]) for i in bore],rows=rows-1)
        points=[]
        quads=[]
        prev=base
        for j in range(1,cuts+2):
            row=list(range(len(V)+len(points),len(V)+len(points)+n))
            if j<=cuts:
                points.extend(tuple(V[a].lerp(b,j/cuts)) for a,b in zip(base,top))
            else:
                points.extend(tuple(p) for p in guide)
            quads.extend((a,b,d,c) for (a,b),(c,d) in zip(pairs(prev),pairs(row)))
            prev=row
        # charts.bridge starts on the shorter chain and reverses face winding when needed.
        left,right=(prev,bore) if n<=len(bore) else (bore,prev)
        order=list(left)
        for a,b,_ in patch.vertices[len(left):-len(right)]:
            order.append(len(V)+len(points))
            points.append(tuple(center+x*a+y*b))
        order.extend(right)
        quads.extend(tuple(order[k] for k in q) for q in patch.faces)
        yield dict(rows=rows,profile='rim',bevel_rows=cuts,quads=quads,new_points=points)


def true_triangles(mesh, indices):
    mesh.calc_loop_triangles()
    out=defaultdict(list)
    for tri in mesh.loop_triangles:
        if tri.polygon_index in indices:
            out[tri.polygon_index].append(tuple(tri.vertices))
    return out


def faceted_plan(mesh,plan):
    """Keep both one-third loops four-valent and on the original two triangles."""
    ring=set(plan['rings'][0])
    check(len(plan['region'])*11<=100000,'分面精铺超过面数预算')
    cells=[]
    for i in sorted(plan['region']):
        q=plan['faces'][i]
        check(len(q)==4,'分面精铺需要原始四边面带')
        a,b=plan['triangles'][i]
        diagonal=set(a)&set(b)
        k=next(k for k,(u,v) in enumerate(pairs(q)) if u in ring and v in ring)
        a,b,c,d=q[k:]+q[:k]
        reverse=a not in diagonal
        if reverse:
            a,b,c,d=b,a,d,c
        check(diagonal=={a,c},'无法追踪原始面内折线')
        cells.append((i,a,b,c,d,reverse))
    return cells


def loop_order(edges):
    graph=defaultdict(set)
    for a,b in edges:
        graph[a].add(b)
        graph[b].add(a)
    check(all(len(v)==2 for v in graph.values()),'分排环线分叉')
    order=[min(graph)]
    prev=None
    while True:
        u=order[-1]
        v=min(graph[u]-{prev})
        if v==order[0]:
            break
        check(len(order)<len(graph),'分排环线闭合异常')
        order.append(v)
        prev=u
    check(len(order)==len(graph),'分排未形成单圈')
    return order


def build_facets(bm,mesh,plan,variant,original,ed,fs):
    # Per-face interpolation must not weld UV islands or average across a sharp edge.
    points={}
    weights={i:((i,1.),) for r in plan['rings'] for i in r}
    deform=bm.verts.layers.deform.active
    def add(*parts):
        key=tuple(sorted(parts))
        if key in points:
            return points[key]
        total=sum(w for _,w in parts)
        coeff=tuple((i,w/total) for i,w in parts)
        co=tuple(fsum(mesh.vertices[i].co[k]*w for i,w in coeff) for k in range(3))
        v=bm.verts.new(co)
        if deform is not None:
            for i,w in coeff:
                for g in mesh.vertices[i].groups:
                    v[deform][g.group]=v[deform].get(g.group,0.)+w*g.weight
        points[key]=v
        weights[v]=coeff
        return v
    def third(a,b):
        return add((a,2),(b,1))
    loops=[[],[]]
    info=[]
    for i,a,b,c,d,reverse in plan['facets']:
        A,B,C,D=[original[j] for j in (a,b,c,d)]
        L1,L2=third(a,d),third(d,a)
        R1,R2=third(b,c),third(c,b)
        P1,P2=third(a,c),third(c,a)
        H1,H2=add((a,1),(b,1),(c,1)),add((a,1),(c,1),(d,1))
        Z=add((a,67),(b,17),(c,16))
        W=add((a,34),(b,50),(c,16))
        N=add((c,67),(d,17),(a,16))
        M=add((c,34),(d,50),(a,16))
        # Keep A-P1, P1-P2, P2-C as actual tessellation diagonals (corners 0 and 2).
        qs=[(A,Z,P1,L1),(Z,W,H1,P1),(B,R1,H1,W),(A,B,W,Z),
            (L1,P1,H2,L2),(P1,H1,P2,H2),(H1,R1,R2,P2),
            (C,N,P2,R2),(N,M,H2,P2),(D,L2,H2,M),(C,D,M,N)]
        for seq,chain in zip(loops,((L1,P1,H1,R1),(L2,H2,P2,R2))):
            seq.extend(zip(chain,chain[1:]))
        for q in qs:
            if reverse:
                q=q[:1]+q[:0:-1]
            f=bm.faces.new(q)
            f.material_index,f.smooth=fs[i].material_index,fs[i].smooth
            info.append((f,i))
    for i in sorted(plan['region']):
        bm.faces.remove(fs[i])
    for i in plan['cuts']:
        e=ed[i]
        a,b=mesh.edges[i].vertices
        chain=(original[a],third(a,b),third(b,a),original[b])
        for x,y in zip(chain,chain[1:]):
            bm.edges.get((x,y)).copy_from(e)
        bm.edges.remove(e)
    bm.verts.index_update()
    bm.faces.index_update()
    variant['loops']=[loop_order([(u.index,v.index) for u,v in seq]) for seq in loops]
    check(all(len(v.link_edges)==4 for seq in loops for pair in seq for v in pair),'分排环线上有极点')
    verts=list(bm.verts)
    for loop in variant['loops']:
        for j,k in enumerate(loop):
            prev,nxt=verts[loop[j-1]],verts[loop[(j+1)%len(loop)]]
            check(not any(prev in f.verts and nxt in f.verts for f in verts[k].link_faces),
                  '主环在同一面内转弯，不能独立回选')
    variant['weights']={k if type(k)==int else k.index:w for k,w in weights.items()}
    variant['sources']={f.index:i for f,i in info}


def verify_facets(variant,plan,ids,full,new_ids):
    """Every generated triangle must lie in a single original render triangle."""
    for k in new_ids:
        parent=variant['sources'][ids[k]]
        sources={u for v in full[k] for u,_ in variant['weights'][v]}
        check(any(sources.issubset(t) for t in plan['triangles'][parent]),
              '实际三角划分没有保留原面内折线')


def interpolate(before,mesh,variant):
    """Resolve corner attributes in the parent face even on split seams."""
    normal_map={}
    uv_layers=[(layer.uv,mesh.uv_layers[layer.name].uv) for layer in before.uv_layers]
    for j,i in variant['sources'].items():
        f=before.polygons[i]
        indices=dict(zip(f.vertices,f.loop_indices))
        for k in mesh.polygons[j].loop_indices:
            weights=[(indices[u],w) for u,w in variant['weights'][mesh.loops[k].vertex_index]]
            for src,dst in uv_layers:
                dst[k].vector=tuple(fsum(src[h].vector[d]*w for h,w in weights) for d in range(2))
            if before.has_custom_normals:
                normal_map[k]=sum((before.corner_normals[h].vector*w for h,w in weights),Vector()).normalized()
    return normal_map
