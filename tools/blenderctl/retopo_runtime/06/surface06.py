# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only material channel inventory and Surface Workflow signal checks."""
from collections import Counter
from hashlib import sha256


class Failure(Exception):
    def __init__(self, message, code="VALIDATION_FAILED"):
        super().__init__(str(message))
        self.code = code


def require(condition, message, code="VALIDATION_FAILED"):
    if not condition:
        raise Failure(message, code)


def _source(pin):
    links = pin.links
    require(len(links) == 1 and links[0].is_valid and not links[0].is_muted
            and not links[0].from_socket.is_unavailable, "INVALID_LINK " + pin.name)
    return links[0].from_socket


def _shader(material):
    tree = material.node_tree
    require(tree and not tree.animation_data and not material.animation_data,
            "STATIC_MATERIAL_REQUIRED " + material.name)
    output = tree.get_output_node("CYCLES")
    require(output and not output.mute, "CYCLES_OUTPUT_REQUIRED " + material.name)
    require(not any(pin.is_linked for pin in output.inputs if pin.name != "Surface"),
            "SURFACE_ONLY_REQUIRED " + material.name)
    source = _source(output.inputs["Surface"])
    require(source.node.type == "BSDF_PRINCIPLED" and not source.node.mute,
            "DIRECT_PRINCIPLED_REQUIRED " + material.name)
    alpha = source.node.inputs["Alpha"]
    require(not alpha.is_linked and alpha.default_value == 1.0,
            "OPAQUE_UNLINKED_ALPHA_REQUIRED " + material.name)
    return source.node


def _value(pin):
    value = pin.default_value
    return value if isinstance(value, (int, float, str)) else list(value)


def _check_sources(material, mesh):
    """Follow consumed sockets through groups before Cycles can substitute fallback values."""
    visited = set()

    def uv(name=""):
        if name:
            require(mesh.uv_layers.get(name), "MISSING_TILE_UV " + name)
        else:
            require(any(layer.active_render for layer in mesh.uv_layers),
                    "MISSING_TILE_RENDER_UV " + mesh.name)

    def follow(pin, groups):
        for link in pin.links:
            if not link.is_muted:
                require(link.is_valid, "INVALID_LINK " + pin.name)
                visit(link.from_socket, groups)

    def visit(socket, groups):
        if (socket, groups) in visited:
            return
        visited.add((socket, groups))
        node = socket.node
        if node.type == "GROUP":
            require(node.node_tree, "MISSING_TILE_GROUP " + node.name)
            output = next((n for n in node.node_tree.nodes if n.type == "GROUP_OUTPUT"
                           and n.is_active_output), None)
            require(output, "MISSING_TILE_GROUP_OUTPUT " + node.name)
            pins, groups = output.inputs, groups + (node,)
        elif node.type == "GROUP_INPUT":
            require(groups, "INVALID_TILE_GROUP_INPUT")
            pins, groups = groups[-1].inputs, groups[:-1]
        else:
            pins = None
        if pins is not None:
            match = next((pin for pin in pins if pin.identifier == socket.identifier), None)
            require(match, "UNRESOLVED_GROUP_SOCKET " + socket.identifier)
            follow(match, groups)
            return
        if node.type in {"TEX_COORD", "UVMAP"}:
            require(not node.from_instancer, "TILE_INSTANCER_COORDINATES " + node.name)
        if node.type == "TEX_COORD":
            require(node.object is None, "TILE_EXTERNAL_COORDINATE_OBJECT " + node.name)
            if socket == node.outputs["UV"]:
                uv()
        elif (node.type == "UVMAP" or (node.type == "TANGENT" and node.direction_type == "UV_MAP")
              or (node.type == "NORMAL_MAP" and node.space == "TANGENT")):
            uv(node.uv_map)
        elif node.type == "TEX_IMAGE":
            require(node.image and min(node.image.size) > 0, "MISSING_TILE_IMAGE " + node.name)
            if not any(not link.is_muted for link in node.inputs["Vector"].links):
                uv()
        elif node.type == "ATTRIBUTE":
            require(node.attribute_type == "GEOMETRY" and mesh.attributes.get(node.attribute_name),
                    "MISSING_OR_UNSUPPORTED_TILE_ATTRIBUTE " + node.attribute_name)
        elif node.type == "VERTEX_COLOR":
            colors = mesh.color_attributes
            if node.layer_name:
                require(colors.get(node.layer_name), "MISSING_TILE_VERTEX_COLOR " + node.layer_name)
            else:
                require(0 <= colors.render_color_index < len(colors), "MISSING_TILE_RENDER_COLOR")
        for pin in node.inputs:
            follow(pin, groups)

    tree = material.node_tree
    visit(_source(tree.get_output_node("CYCLES").inputs["Surface"]), ())


def _channel(pin, render_uv, images):
    if not pin.is_linked:
        return dict(constant=_value(pin))
    trail, seen = [], set()

    def walk(port, path):
        src = _source(port)
        node = src.node
        require(not node.mute and src not in seen, 'Muting or cycle in source network')
        route = path + [f'{node.type}.{src.identifier}']
        if node.type == 'TEX_IMAGE':
            im = node.image
            if im.name not in images:
                images[im.name] = dict(size=list(im.size), colorspace=im.colorspace_settings.name,
                    packed=bool(im.packed_file), dirty=im.is_dirty,
                    packed_sha256=sha256(im.packed_file.data).hexdigest() if im.packed_file else None)
            vec = node.inputs['Vector']
            uv = render_uv
            if vec.is_linked:
                link = _source(vec)
                if link.node.type == 'UVMAP':
                    uv = link.node.uv_map or render_uv
                elif link.node.type != 'TEX_COORD' or link.name != 'UV':
                    uv = None
            trail.append(dict(image=im.name, uv=uv, path=route))
            return
        if node.type == 'NORMAL_MAP':
            route.append(dict(space=node.space, convention=node.convention,
                              uv=node.uv_map or render_uv, strength=node.inputs['Strength'].default_value
                              if not node.inputs['Strength'].is_linked else 'linked'))
        if node.type == 'SEPARATE_COLOR':
            route.append(dict(mode=node.mode, component=list(node.outputs).index(src)))
        seen.add(src)
        linked = [p for p in node.inputs if p.is_linked and p.enabled]
        if not linked:
            trail.append(dict(path=route))
        for p in linked:
            walk(p, route + [p.identifier])
        seen.remove(src)

    walk(pin, [])
    return dict(sources=trail)


def inspect(obj):
    """Report used face slots + live channel routes. 'ok' is eligibility, not visual QA."""
    require(obj.type == 'MESH', 'MESH_REQUIRED')
    mesh = obj.data
    faces = Counter(p.material_index for p in mesh.polygons)
    uv = next((u.name for u in mesh.uv_layers if u.active_render), None)
    result = dict(object=obj.name, faces=len(mesh.polygons), render_uv=uv, slots=[],
                  mesh_users=mesh.users, images={}, issues=[] if faces else ['EMPTY_MESH'])
    for i, n in sorted(faces.items()):
        mat = obj.material_slots[i].material if i < len(obj.material_slots) else None
        row = dict(slot=i, material=mat.name if mat else None, faces=n, channels={}, issues=[])
        result['slots'].append(row)
        try:
            require(mat, 'MISSING_MATERIAL')
            row['material_users'] = mat.users
            shader = _shader(mat)
            _check_sources(mat, mesh)
            for key, name in (('base_color','Base Color'), ('roughness','Roughness'),
                              ('metallic','Metallic'), ('normal','Normal')):
                row['channels'][key] = _channel(shader.inputs[name], uv, result['images'])
            row['other_linked_inputs'] = [p.name for p in shader.inputs if p.is_linked and
                p.name not in ('Base Color','Roughness','Metallic','Normal')]
        except (ValueError, RuntimeError, Failure) as exc:
            row['issues'].append(str(exc))
            result['issues'].append(f'slot {i}: {exc}')
    result['ok'] = not result['issues']
    return result
