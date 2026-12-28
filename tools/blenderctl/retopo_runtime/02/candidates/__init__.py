"""Offline adjacency based retopology candidates, for Blender 5.3, geometry only."""
from collections import Counter, defaultdict
from dataclasses import dataclass,replace
from math import cos, radians, isfinite
import json
import bpy
from retopology import classify_input, mesh_digest
from retopology.regions import require, Conflict
from quality import evaluate_full

def key(a,b):
    return (a,b) if a<b else (b,a)

def sides(q):
    return [key(a,b) for a,b in zip(q,q[1:]+q[:1])]

def incidence(faces):
    index=defaultdict(list)
    for i,f in enumerate(faces):
        for e in sides(f):index[e].append(i)
    return index

@dataclass(frozen=True)
class Request:
    version:str
    config:tuple
    policy:str="zones"          # free, zones, guided
    guides:tuple=()              # immutable paths, indexed source edges, splitting allowed
    lock_edges:tuple=()          # must retain exact endpoint pair
    dense:tuple=()               # split opposite-edge family through a quad strip
    quad_components:tuple=()     # rebuild any residual triangles as conforming quads
    preserve:tuple=()            # additional source face IDs
    preserve_components:tuple=()
    max_angle:float=18.0
    tolerance_mm:float=.10
    mm_per_unit:float=1000.
    face_budget:int=200000

    @classmethod
    def from_json(cls,value):
        data=json.loads(value)
        require(type(data) is dict,"expected a candidate recipe")
        return cls(**{k:tuple(v) if isinstance(v,list) else v for k,v in data.items()})

def _pair(f,g,shared,positions,normals,normal_limit):
    # Rotating the two cyclic triples around their shared edge gives a CCW perimeter.
    if normals[0].dot(normals[1])<normal_limit:return None
    i=next(i for i in range(3) if key(f[i],f[(i+1)%3])==shared)
    a,b,c=f[i],f[(i+1)%3],f[i-1]
    j=g.index(b)
    if g[(j+1)%3]!=a:return None
    q=(a,g[j-1],b,c)
    if len(set(q))!=4:return None
    coords=[positions[t] for t in q]
    v=[coords[(i+1)%4]-coords[i] for i in range(4)]
    lengths=[x.length for x in v]
    if min(lengths)<=1e-10:return None
    u=[x.normalized() for x in v]
    avg=(normals[0]+normals[1]).normalized()
    if min(u[i-1].cross(u[i]).dot(avg) for i in range(4))<.24:return None
    skew=max(abs(u[i-1].dot(u[i])) for i in range(4))
    # Favor opposing parallel sides and regular angles, penalize twist.
    mismatch=sum(1+u[i].dot(u[i+2]) for i in range(2))
    aspect=max(lengths)/min(lengths)
    cost=skew+.35*mismatch+3*(1-normals[0].dot(normals[1]))+.001*aspect
    if skew>.84 or aspect>160:return None
    return cost,q

def _prepare(source,plan,r):
    plan.executable(source)
    require(classify_input(bpy.context,source)=="raw_mesh","static local mesh required")
    require(r.version==plan.version and r.config==plan.config,"request is stale or partition recipe differs")
    require(all(why!=("loose",) for _,why,_ in plan.borders),"loose edges need separate preservation")
    require(r.policy in {"free","zones","guided"},"unknown candidate policy")
    require(0<r.max_angle<80 and isfinite(r.mm_per_unit) and r.mm_per_unit>0 and
            isfinite(r.tolerance_mm) and r.tolerance_mm>=0,"invalid units, angle or error bound")
    require(source.matrix_world.to_3x3().determinant()>1e-12,"singular or negative transform")
    require(type(r.face_budget) is int and 1<=r.face_budget<=1_000_000,"invalid candidate budget")
    m=source.data
    for items,n in [(r.guides+r.lock_edges+r.dense,len(m.edges)),(r.preserve,len(m.polygons))]:
        require(all(type(x) is int and 0<=x<n for x in items),"bad face or edge index")
    groups=set(plan.components)
    require(all(type(x) is int and x in groups for x in r.quad_components+r.preserve_components),"bad component")
    require(r.policy=='guided' or not (r.dense or r.guides or r.quad_components),"guidance needs guided policy")
    require(not (set(r.lock_edges)&set(r.dense)),"cannot split a locked edge")
    require(len(m.polygons)<=250000,"use a smaller planning object until batching is validated")

def _merge(m,p,r,world,cancel):
    fs=[tuple(f.vertices) for f in m.polygons]
    nrm=[(world[f[1]]-world[f[0]]).cross(world[f[2]]-world[f[0]]).normalized() for f in fs]
    idx=incidence(fs)
    edgelist=[key(*e.vertices) for e in m.edges]
    locked=set(r.preserve)|{i for i,flag in enumerate(p.locked) if flag}
    locked.update(i for i,c in enumerate(p.components) if c in r.preserve_components)
    banned=set(r.guides+r.lock_edges+r.dense)
    hints={k for k,why,_ in p.borders if "material" in why or "uv_seam" in why or
           (r.policy!="free" and set(why)&{"angle","sharp","partition","protection"})}
    banned.update(hints)
    options=[]
    normal_limit=cos(radians(r.max_angle))
    for k,edge in enumerate(edgelist):
        if k%2048==0:cancel()
        if k in banned or len(idx[edge])!=2:continue
        i,j=idx[edge]
        if i in locked or j in locked or len(fs[i])!=3 or len(fs[j])!=3:continue
        if r.policy!='free' and p.zones[i]!=p.zones[j]:continue
        trial=_pair(fs[i],fs[j],edge,world,(nrm[i],nrm[j]),normal_limit)
        if trial:
            cost,q=trial
            if key(q[1],q[3]) in idx:continue
            options.append((round(cost,8),i,j,q))
    # Each pair is chosen once. Stable tie breaking is by input face ID.
    matched={};used=set()
    for cost,i,j,q in sorted(options):
        if i not in used and j not in used:
            matched[i]=(q,(i,j));used.update((i,j))
    cells=[]
    for i,face in enumerate(fs):
        if i in matched:cells.append(matched[i])
        elif i not in used:cells.append((face,(i,)))
    return cells,edgelist,locked

def _refine(coords,cells,edgelist,p,r,locked,cancel):
    # A midpoint is allocated once per edge. A request travels through opposite
    # edges only. Hitting a triangle or a frozen neighbor is an actionable conflict.
    edges=incidence([q for q,_ in cells])
    stops={edgelist[i] for i in r.lock_edges}
    fixed={i for i,(_,src) in enumerate(cells) if any(k in locked for k in src)}
    split=set()
    whole=set(r.quad_components)
    for i,(q,src) in enumerate(cells):
        if p.components[src[0]] in whole:
            require(i not in fixed,f"rebuild would touch protected face {src[0]}")
            require(len(q) in (3,4),f"unsupported polygon at source face {src[0]}")
            split.update(sides(q))
    frontier=[edgelist[k] for k in r.dense]
    while frontier:
        e=frontier.pop()
        if e in split:continue
        require(e in edges,f"missing density seed {e}")
        split.add(e)
        for i in edges[e]:
            q,src=cells[i]
            require(i not in fixed,f"density crosses protection at face {src[0]}, edge {e}")
            require(len(q)==4,f"quad strip ends at face {src[0]}, edge {e}")
            links=sides(q)
            frontier.append(links[(links.index(e)+2)%4])
    require(not split.intersection(stops),f"propagation crosses locked edge {min(split&stops,default=None)}")
    mids={}
    for a,b in sorted(split):
        mids[a,b]=len(coords)
        coords.append((coords[a]+coords[b])*.5)
    output=[]
    for i,(q,src) in enumerate(cells):
        if i%2048==0:cancel()
        qedges=sides(q)
        hits=[j for j,e in enumerate(qedges) if e in split]
        if not hits:output.append((q,src));continue
        require(i not in fixed,f"split would change a locked face {src}")
        vectors=[coords[b]-coords[a] for a,b in zip(q,q[1:]+q[:1])]
        crosses=[vectors[j-1].cross(v) for j,v in enumerate(vectors)]
        require(all(n.length>0 and all(n.dot(t)>0 for t in crosses) for n in crosses),
                f"cannot refine concave or folded face {src[0]}")
        if len(hits)==len(q):
            center=len(coords)
            coords.append(sum((coords[a] for a in q),coords[q[0]]*0)/len(q))
            for j,a in enumerate(q):
                output.append(((a,mids[qedges[j]],center,mids[qedges[j-1]]),src))
        else:
            require(len(q)==4 and len(hits)==2 and hits[1]-hits[0]==2,f"unmatched cut at face {src[0]}")
            j=hits[0]
            a,b,c,d=q[j:]+q[:j]
            x,y=mids[key(a,b)],mids[key(c,d)]
            output.extend([((a,x,y,d),src),((x,b,c,y),src)])
    require(len(output)<=r.face_budget,f"needs {len(output)} faces, budget {r.face_budget}")
    return output,mids

def _verify(cells,mids,edgelist,m,p,r,locked):
    output=incidence([q for q,_ in cells])
    require(all(len(v)<=2 for v in output.values()),"candidate has a non-manifold edge")
    def trace(e):
        x,y=e
        return [key(x,mids[e]),key(y,mids[e])] if e in mids else [e]
    required=set(r.guides+r.dense+r.lock_edges)
    required.update(k for k,why,_ in p.borders if r.policy!='free' or 'boundary' in why)
    for k in required:
        require(all(e in output for e in trace(edgelist[k])),f"lost structural edge {k}")
    boundary={e for k,why,_ in p.borders if 'boundary' in why for e in trace(edgelist[k])}
    require({k for k,v in output.items() if len(v)==1}==boundary,"open boundary drift or T junction")
    preserved={src[0] for q,src in cells if len(src)==1 and src[0] in locked and tuple(m.polygons[src[0]].vertices)==q}
    require(locked<=preserved,"changed protected face")
    lost=[(k,why,faces) for k,why,faces in p.borders if not all(e in output for e in trace(edgelist[k]))]
    return len(required),len(boundary),lost

def _set(m,name,kind,domain,values):
    attr=m.attributes.new(name,kind,domain)
    attr.data.foreach_set('value',values)

def build(source,proposal,request,*,name="Retopo candidate",cancelled=None):
    """Return a hidden independent geometry draft and its report. Never writes the source."""
    def check():
        if cancelled and cancelled():raise InterruptedError("cancelled")
    check()
    p,r=proposal,request
    _prepare(source,p,r)
    mesh=source.data
    coords=[v.co.copy() for v in mesh.vertices]
    world=[source.matrix_world@v for v in coords]
    raw,edgelist,locked=_merge(mesh,p,r,world,check)
    cells,mids=_refine(coords,raw,edgelist,p,r,locked,check)
    nrequired,nboundary,lost=_verify(cells,mids,edgelist,mesh,p,r,locked)
    check()
    m=bpy.data.meshes.new(name+".Mesh");obj=None
    try:
        m.from_pydata([tuple(x) for x in coords],[],[q for q,_ in cells]);m.update()
        require(len(m.polygons)==len(cells) and not m.validate(verbose=False,clean_customdata=False),"invalid output")
        obj=bpy.data.objects.new(name,m)
        obj.matrix_world=source.matrix_world.copy()
        obj.hide_render=True
        face_ids=[ids[0] for _,ids in cells]
        # Paired and rebuilt surfaces have no implied data correspondence.
        _set(m,'rt_source','INT','FACE',face_ids)
        _set(m,'rt_source_b','INT','FACE',[s[1] if len(s)==2 else -1 for _,s in cells])
        _set(m,'rt_zone','INT','FACE',[p.zones[i] for i in face_ids])
        _set(m,'rt_component','INT','FACE',[p.components[i] for i in face_ids])
        _set(m,'rt_protected','BOOLEAN','FACE',[i in locked for i in face_ids])
        sharp=set()
        guide=set()
        for k in set(r.guides+r.lock_edges+r.dense)|{i for i,reasons,_ in p.borders if 'sharp' in reasons or 'angle' in reasons}:
            a,b=edgelist[k]
            parts=[key(a,mids[a,b]),key(b,mids[a,b])] if (a,b) in mids else [(a,b)]
            if mesh.edges[k].use_edge_sharp:sharp.update(parts)
            if k in r.guides or k in r.lock_edges or k in r.dense:guide.update(parts)
        _set(m,'rt_guide','BOOLEAN','EDGE',[key(*e.vertices) in guide for e in m.edges])
        for e in m.edges:
            if key(*e.vertices) in sharp:e.use_edge_sharp=True
        for f,i in zip(m.polygons,face_ids):f.use_smooth=mesh.polygons[i].use_smooth
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        obj.hide_set(True)
        check()
        audit,hits=evaluate_full(source,obj,mm_per_unit=r.mm_per_unit,tolerance_mm=r.tolerance_mm)
        issues=[0 if len(q)==4 else 1 for q,_ in cells]
        lost_faces={i for _,_,pair in lost for i in pair}
        for j,(_,ids) in enumerate(cells):
            if lost_faces.intersection(ids):issues[j]|=8
        for direction,flag in [('candidate_to_source',2),('source_to_candidate',4)]:
            samples=hits[direction]
            fields='first_incident_face' if flag==2 else 'other_face'
            for idx in (samples['error_mm']>r.tolerance_mm).nonzero()[0]:
                j=int(samples[fields][idx])
                if j>=0:issues[j]|=flag
            for idx in samples['opposed_faces']:
                j=int(idx) if flag==2 else int(samples['other_face'][samples['vertex_count']+idx])
                if j>=0:issues[j]|=16
        _set(m,'rt_review','INT','FACE',issues)
        mode=Counter('rebuilt' if any(i>=len(mesh.vertices) for i in q) else
                     ('paired' if len(ids)==2 else 'unchanged') for q,ids in cells)
        report=dict(method=r.policy,request=vars(r),source=source.name,object=obj.name,
                    operation_counts=dict(mode),protected=len(locked),required_edges=nrequired,
                    boundary_segments=nboundary,split_edges=len(mids),guide_segments=len(guide),
                    faces=len(cells),quads=sum(len(q)==4 for q,_ in cells),
                    review_by_flag={str(b):sum(bool(i&b) for i in issues) for b in (1,2,4,8,16)},
                    lost_edges=[dict(edge=k,reason=why,faces=pair,
                        center_mm=[round(x*r.mm_per_unit,6) for x in
                            (world[edgelist[k][0]]+world[edgelist[k][1]])*.5]) for k,why,pair in lost],
                    issues=sum(bool(i) for i in issues),nonquad_faces=sum(i&1 for i in issues),
                    review_examples=[dict(face=j,source_face=face_ids[j],zone=p.zones[face_ids[j]],
                     xyz_mm=[round(c*r.mm_per_unit,6) for c in (obj.matrix_world@m.polygons[j].center)],
                     flags=i) for j,i in enumerate(issues) if i][:10],quality=audit,
                    missing_data="Geometry study only. Source UVs, materials, keys, weights and custom attributes not transferred.",
                    status='repair' if any(issues) or audit['alerts'] else 'review')
        obj['rt_request']=json.dumps(vars(r),separators=(',',':'))
        obj['rt_status']=report['status']
        report['fingerprint']=mesh_digest(obj)
        obj['rt_at_build']=report['fingerprint']
        p.validate(source)
        check()
        return obj,report
    except Exception:
        if obj is not None:bpy.data.objects.remove(obj,do_unlink=True)
        if m.users==0:bpy.data.meshes.remove(m)
        raise

def protect_suspect_pairs(candidate,request):
    """Suggest local rollback of unsafe pairings; no edits or repeated retries."""
    m=candidate.data
    require(mesh_digest(candidate)==candidate.get('rt_at_build'),"changed candidate, evaluate again")
    require(json.loads(candidate['rt_request'])==json.loads(json.dumps(vars(request))),"different recipe")
    keep=set(request.preserve)
    for i,flags in enumerate(m.attributes['rt_review'].data):
        if flags.value & (2|4|8|16):
            keep.update(x for x in (m.attributes[n].data[i].value for n in ('rt_source','rt_source_b')) if x>=0)
    return replace(request,preserve=tuple(sorted(keep)))
