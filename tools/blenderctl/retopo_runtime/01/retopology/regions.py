"""Read-only indexed face charts. Blender 5.3 raw meshes, object mode only."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import cos, radians, isfinite
import json
from array import array

SCHEMA=1
ZONE="rt_zone"
LOCK="rt_protected"
PART="rt_component"
DERIVED=(ZONE,LOCK,PART)

class Conflict(ValueError):
    """Never turn ambiguous correspondence into a mesh edit."""

def require(condition,reason):
    if not condition:
        raise Conflict(reason)

def read_field(attr,domain,kind):
    require(attr is not None and attr.domain==domain and attr.data_type==kind,"bad attribute schema")
    return tuple(v.value for v in attr.data)

def mesh_digest(ob,fields=(),*,ignore_positions=False):
    require(ob and ob.type=="MESH" and ob.mode=="OBJECT","requires an object-mode mesh")
    m=ob.data
    h=sha256()
    def meta(value):
        h.update(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\0')
    def values(items,prop,kind,stride=1):
        buf=array(kind,[0])*(len(items)*stride)
        if buf:
            items.foreach_get(prop,buf)
        meta((prop,len(items),stride))
        h.update(buf.tobytes())
    meta((SCHEMA,tuple(fields),ob.name,m.name,[list(row) for row in ob.matrix_world],
          [s.material.name if s.material else None for s in ob.material_slots],
          [g.name for g in ob.vertex_groups],[(mod.name,mod.type) for mod in ob.modifiers]))
    if ignore_positions:
        meta(("fixed_topology",len(m.vertices)))
    else:
        values(m.vertices,"co","f",3)
    values(m.edges,"vertices","i",2)
    values(m.loops,"vertex_index","i")
    values(m.loops,"edge_index","i")
    values(m.polygons,"loop_total","i")
    values(m.polygons,"material_index","i")
    for uv in m.uv_layers:
        meta(uv.name)
        values(uv.uv,"vector","f",2)
    if ob.vertex_groups:
        for v in m.vertices:
            meta([(g.group,g.weight) for g in v.groups])
    meta((m.uv_layers.active_index,[(u.name,u.active_render) for u in m.uv_layers]))
    if m.has_custom_normals:
        values(m.corner_normals,"vector","f",3)
    # Ignore transient selection. Include face flags, protection, seams and colors.
    known={"position",".edge_verts",".corner_vert",".corner_edge","material_index","custom_normal"}
    known.update(u.name for u in m.uv_layers)
    for a in sorted(m.attributes,key=lambda a:a.name):
        if a.name in known or a.name.startswith((".select_",".uv_select_")):continue
        meta((a.name,a.domain,a.data_type))
        if a.data_type in {"INT","BOOLEAN","FLOAT","INT8"}:
            meta([v.value for v in a.data])
        elif a.data_type in {"BYTE_COLOR","FLOAT_COLOR"}:
            values(a.data,"color","f",4)
        elif a.data_type in {"FLOAT2","FLOAT_VECTOR"}:
            values(a.data,"vector","f",2 if a.data_type=="FLOAT2" else 3)
        else:
            raise Conflict("unsupported attribute: "+a.name)
    return h.hexdigest()

class Union:
    def __init__(self,n):
        self.root=list(range(n))
    def get(self,x):
        while x!=self.root[x]:
            self.root[x]=self.root[self.root[x]]
            x=self.root[x]
        return x
    def join(self,a,b):
        a,b=self.get(a),self.get(b)
        if a!=b:self.root[max(a,b)]=min(a,b)
    def labels(self):
        ids={}
        return tuple(ids.setdefault(self.get(i),len(ids)) for i in range(len(self.root)))

def _fingerprint(ob,faces):
    """Exact world-space face sets for re-finding unchanged regions after unrelated edits."""
    matrix=ob.matrix_world
    m=ob.data
    def corners(i):
        points=tuple(tuple(matrix@m.vertices[j].co) for j in m.polygons[i].vertices)
        at=points.index(min(points))
        return points[at:]+points[:at]
    return sha256(repr(sorted(corners(i) for i in faces)).encode()).hexdigest()

@dataclass(frozen=True)
class Bookmark:
    source: str
    config: tuple
    fingerprint: str

    def locate(self,ob):
        """Return a fresh plan and a suggestion only. Never revive stale IDs."""
        require(ob.name==self.source,"not the bookmarked source")
        fresh=plan(ob,*self.config)
        require(not fresh.warnings,"review changed partition before relocation")
        groups=defaultdict(list)
        for face,zone in enumerate(fresh.zones):groups[zone].append(face)
        matches=[z for z,fs in groups.items() if _fingerprint(ob,fs)==self.fingerprint]
        require(len(matches)==1,"no unique unchanged face set, reselect")
        fresh.selected(matches[0])
        return fresh,matches[0]

@dataclass(frozen=True)
class Plan:
    source: str
    version: str
    fields: tuple
    components: tuple
    zones: tuple
    locked: tuple
    neighbors: tuple
    borders: tuple
    warnings: tuple
    config: tuple

    def interfaces(self):
        """Undirected shared edges, indexed by the two real zones, without positional welding."""
        cuts=defaultdict(list)
        for edge,_,faces in self.borders:
            if len(faces)==2:
                left,right=(self.zones[i] for i in faces)
                if left!=right:cuts[min(left,right),max(left,right)].append(edge)
        return {pair:tuple(edges) for pair,edges in cuts.items()}

    def summary(self):
        counts=defaultdict(int)
        for _,reasons,_ in self.borders:
            for reason in reasons:counts[reason]+=1
        return dict(schema=SCHEMA,source=self.source,version=self.version,faces=len(self.zones),
                    indexed_components=len(set(self.components)),zones=len(set(self.zones)),
                    protected=sum(self.locked),border_reasons=dict(counts),zone_pairs=len(self.interfaces()),
                    warnings=self.warnings)

    def selected(self,zone):
        ids=tuple(i for i,z in enumerate(self.zones) if z==zone)
        require(ids,"unknown zone")
        require(not any(self.locked[i] for i in ids),"protected zone")
        return ids

    def validate(self,ob):
        require(self.source==ob.name and self.version==mesh_digest(ob,self.fields),"stale source or different object")

    def executable(self,ob):
        self.validate(ob)
        require(not self.warnings,"unresolved partition or topology conflict")
        require(plan(ob,*self.config)==self,"plan contents do not match current inputs")

    def bookmark(self,ob,zone):
        self.executable(ob)
        return Bookmark(self.source,self.config,_fingerprint(ob,self.selected(zone)))

    def check_targets(self,ob,zone,source_face_ids,*,anchor,steps=1):
        """Validate a small projection neighborhood in addition to its zone label."""
        self.executable(ob)
        allowed=set(self.selected(zone))
        require(type(anchor) is int and anchor in allowed,"anchor outside approved zone")
        require(type(steps) is int and 0<=steps<=16,"invalid neighborhood")
        targets=tuple(source_face_ids)
        require(targets and all(type(i) is int and i in allowed for i in targets),"projection outside approved zone")
        require(abs(ob.matrix_world.to_3x3().determinant())>1e-12,"singular transform")
        normal_matrix=ob.matrix_world.to_3x3().inverted().transposed()
        normal=lambda i:(normal_matrix@ob.data.polygons[i].normal).normalized()
        ref=normal(anchor)
        require(all(ref.dot(normal(i))>0 for i in targets),"projection faces away from anchor")
        reached={anchor};front={anchor}
        for _ in range(steps):
            front={j for i in front for j in self.neighbors[i] if j in allowed and j not in reached}
            reached.update(front)
            if not front:break
        require(set(targets)<=reached,"projection outside local neighborhood")
        return targets

def plan(ob,partition=None,protect=None,angle=42.0,cancel=None):
    """Explicit face IDs take priority over hints. Never weld coincident vertices."""
    require(isfinite(angle) and 0<angle<180,"invalid angle")
    fields=tuple(x for x in (partition,protect) if x)
    require(not any(k in DERIVED for k in fields),"reserved input name")
    digest=mesh_digest(ob,fields)
    m=ob.data
    n=len(m.polygons)
    require(n>0 and not any(m.attributes.get(k) for k in DERIVED),"empty or already annotated mesh")
    ids=read_field(m.attributes.get(partition),"FACE","INT") if partition else None
    protected=read_field(m.attributes.get(protect),"FACE","BOOLEAN") if protect else (False,)*n
    if ids:
        require(min(ids)>=0,"incomplete partition, use nonnegative labels")
    parts,charts=Union(n),Union(n)
    incidence=defaultdict(list)
    def check():
        if cancel is not None and cancel():raise InterruptedError("cancelled before write")
    check()
    for f in m.polygons:
        if f.index%4096==0:check()
        for li in f.loop_indices:incidence[m.loops[li].edge_index].append(f.index)
    edges=[];flags=set();threshold=cos(radians(angle))
    neighbors=[[] for _ in range(n)]
    for e in m.edges:
        if e.index%4096==0:check()
        incident=tuple(incidence.get(e.index,()))
        reasons=[]
        if len(incident)!=2:
            reasons.append({0:"loose",1:"boundary"}.get(len(incident),"multi_face"))
            if len(incident)>2:flags.add("nonmanifold edge requires review")
        else:
            i,j=incident
            parts.join(i,j)
            neighbors[i].append(j);neighbors[j].append(i)
            a,b=m.polygons[i],m.polygons[j]
            if protected[i]!=protected[j]:reasons.append("protection")
            if ids and ids[i]!=ids[j]:reasons.append("partition")
            if e.use_edge_sharp:reasons.append("sharp")
            if a.material_index!=b.material_index:reasons.append("material")
            if a.normal.dot(b.normal)<threshold:reasons.append("angle")
            if e.use_seam:reasons.append("uv_seam")
            if not any(r in reasons for r in ("partition","protection")) and (ids or not any(r in reasons for r in ("material","sharp","angle"))):
                charts.join(i,j)
                if ids and any(r in reasons for r in ("material","sharp","angle")):
                    flags.add("partition crosses feature, review before remeshing")
        if reasons:edges.append((e.index,tuple(reasons),incident))
    check()
    points=set()
    for v in m.vertices:
        if v.index%4096==0:check()
        coord=tuple(v.co)
        require(all(map(isfinite,coord)),"non-finite coordinate")
        if coord in points:flags.add("coincident positions, inspect seams without welding")
        points.add(coord)
    used=set()
    for e in m.edges:used.update(e.vertices)
    if len(used)!=len(m.vertices):flags.add("isolated vertices require review")
    if any("loose" in reasons for _,reasons,_ in edges):flags.add("loose edges require review")
    components=parts.labels();zones=charts.labels()
    if ids:
        mapping=defaultdict(set)
        for i,z in enumerate(zones):mapping[ids[i]].add(z)
        if any(len(v)>1 for v in mapping.values()):flags.add("same label split at disconnection or protection")
    return Plan(ob.name,digest,fields,components,zones,protected,tuple(tuple(a) for a in neighbors),
                tuple(edges),tuple(sorted(flags)),(partition,protect,angle))
