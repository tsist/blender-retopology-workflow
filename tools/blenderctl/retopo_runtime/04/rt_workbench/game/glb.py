"""One standalone GLB per level, for untextured single-shell mechanical parts.

Input positions use Blender axes and millimetres. The mesh indices must be the
actual loop triangles of the level, in order. No retessellation or subdivision.
The reader verifies this specific export profile, not arbitrary third-party GLB.
"""
import hashlib
import json
import struct

import numpy as np


def _check(test, message):
    if not test:
        raise ValueError(message)


def _json(data):
    try:
        return json.dumps(data, allow_nan=False, sort_keys=True,
                          separators=(',', ':')).encode('ascii')
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError('expected finite JSON metadata') from exc


def _source(p, t):
    p, t = np.asarray(p), np.asarray(t)
    _check(p.ndim == 2 and p.shape[1] == 3 and p.dtype.kind in 'iuf' and
           len(p) >= 4 and np.isfinite(p).all(), 'invalid vertex positions')
    _check(t.ndim == 2 and t.shape[1] == 3 and t.dtype.kind in 'iu' and
           len(t) >= 4 and t.min() >= 0 and t.max() < len(p), 'invalid triangle indices')
    p, t = np.ascontiguousarray(p, '<f8'), np.ascontiguousarray(t, '<u4')
    _check(len(np.unique(t)) == len(p), 'unused source positions')
    _check(np.abs(p).max() <= np.finfo('f').max, 'coordinates out of range')
    return p, t


def _digest(p, t):
    state = hashlib.sha256(struct.pack('<QQ', len(p), len(t)))
    state.update(p.tobytes())
    state.update(t.tobytes())
    return state.hexdigest()


def _normal(xyz):
    a, b, c = xyz.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    length = np.linalg.norm(n, axis=1)
    _check(np.isfinite(length).all() and length.min() > 0, 'collapsed GLB triangle')
    return n / length[:, None]


def _split(p, t):
    # Keep exactly one draw vertex per (source index, flat direction).
    # Roundoff in the *input* cross products can split a shared planar face.
    # Rounding is only for the lookup; normals themselves remain unit vectors.
    normals = _normal(p[t])[:, [0, 2, 1]] * [1, 1, -1]
    key = np.column_stack((t.ravel(), np.repeat(normals.round(8), 3, axis=0)))
    _, first, indices = np.unique(key, axis=0, return_inverse=True, return_index=True)
    order = t.ravel()[first]
    pos = (p[order][:, [0, 2, 1]] * [.001, .001, -.001]).astype('<f4')
    norm = normals[first // 3].astype('<f4')
    # glTF reserves the all-ones index for primitive restart.
    index = indices.reshape(-1).astype('<u2' if len(first) <= 65535 else '<u4')
    return pos, norm, index


def _layout(pos, index, digest, meta):
    vbytes = pos.nbytes
    return {
        'asset': {'version': '2.0', 'generator': 'RT Workbench'},
        'extras': {'meta': meta, 'source_triangles_sha256': digest,
                   'space': 'mm Z-up to m Y-up (X,Z,-Y)'},
        'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [
            {'mode': 4, 'indices': 2, 'attributes': {'POSITION': 0, 'NORMAL': 1}}]}],
        'buffers': [{'byteLength': 2*vbytes+index.nbytes}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': vbytes, 'target': 34962},
            {'buffer': 0, 'byteOffset': vbytes, 'byteLength': vbytes, 'target': 34962},
            {'buffer': 0, 'byteOffset': 2*vbytes, 'byteLength': index.nbytes, 'target': 34963}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'type': 'VEC3', 'count': len(pos),
             'min': pos.min(0).tolist(), 'max': pos.max(0).tolist()},
            {'bufferView': 1, 'componentType': 5126, 'type': 'VEC3', 'count': len(pos)},
            {'bufferView': 2, 'componentType': 5123 if index.itemsize == 2 else 5125,
             'type': 'SCALAR', 'count': len(index)}]}


def encode(p, t, meta):
    """Serialize unmarked geometry as glTF 2.0 binary, with a single indexed primitive."""
    p, t = _source(p, t)
    pos, norm, index = _split(p, t)
    doc = _json(_layout(pos, index, _digest(p, t), meta))
    doc += b' ' * (-len(doc) % 4)
    blob = pos.tobytes() + norm.tobytes() + index.tobytes()
    blob += b'\0' * (-len(blob) % 4)
    size = 28 + len(doc) + len(blob)
    _check(size < 2**32, 'GLB exceeds 32-bit size')
    return (struct.pack('<4sIII4s', b'glTF', 2, size, len(doc), b'JSON') + doc +
            struct.pack('<I4s', len(blob), b'BIN\0') + blob)


def _read(raw):
    _check(isinstance(raw, (bytes, bytearray)) and len(raw) >= 28, 'GLB too short')
    magic, version, size = struct.unpack_from('<4sII', raw)
    _check((magic, version, size) == (b'glTF', 2, len(raw)), 'invalid GLB header')
    chunks = []
    start = 12
    for kind in (b'JSON', b'BIN\0'):
        _check(start + 8 <= size, 'missing GLB chunk')
        n, label = struct.unpack_from('<I4s', raw, start)
        start += 8
        _check(n > 0 and n % 4 == 0 and label == kind and start + n <= size,
               'invalid GLB chunk or alignment')
        chunks.append(raw[start:start+n])
        start += n
    _check(start == size, 'unexpected GLB chunk')
    try:
        doc = json.loads(chunks[0].decode('utf8'))
    except (ValueError, RecursionError) as err:
        raise ValueError('invalid GLB JSON') from err
    canonical = _json(doc)
    _check(canonical + b' ' * (-len(canonical) % 4) == chunks[0],
           'noncanonical or duplicate GLB fields')
    return doc, chunks[1]


def _topology(p, t):
    # Test the positional weld after stripping runtime-only normal splits.
    # Directed edge uniqueness and a single closed fan at each vertex also
    # reject duplicate faces, disconnected contacts and inconsistent winding.
    fans = [{} for _ in p]
    for row in t.tolist():
        for i, v in enumerate(row):
            _check(row[i-1] not in fans[v], 'duplicate draw face or directed edge')
            fans[v][row[i-1]] = row[(i+1) % 3]
    for fan in fans:
        _check(len(fan) >= 3, 'unused or low-valence vertex')
        start = k = next(iter(fan))
        seen = set()
        while k in fan and k not in seen:
            seen.add(k)
            k = fan[k]
        _check(k == start and len(seen) == len(fan), 'open seam or pinched vertex')
    reached, queue = {0}, [0]
    for v in queue:
        fresh = fans[v].keys() - reached
        reached.update(fresh)
        queue.extend(fresh)
    _check(len(reached) == len(p), 'disconnected GLB mesh')
    a, b, c = (p[t]-p.mean(0)).transpose(1, 0, 2)
    vol = float(np.sum(a*np.cross(b, c))/6)
    _check(vol > 0., 'inward winding')
    return vol


def inspect(raw, p, t, meta):
    """Parse GLB bytes and bind every actual rendered corner to its input triangle."""
    doc, blob = _read(raw)
    p, t = _source(p, t)
    xp, xn, xi = _split(p, t)
    digest = _digest(p, t)
    # Permit only one scene/node/draw with identity transform. Forbid extra
    # payloads, extensions, buffer aliases, changed metadata and stale units.
    _check(_json(doc) == _json(_layout(xp, xi, digest, meta)),
           'unexpected GLB scene, transform, attributes, accessors or identity')
    size = doc['buffers'][0]['byteLength']
    _check(len(blob) == size + (-size % 4) and not any(blob[size:]), 'invalid BIN padding')

    def accessor(k):
        spec = doc['accessors'][k]
        view = doc['bufferViews'][spec['bufferView']]
        dtype = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[spec['componentType']]
        n = {'VEC3': 3, 'SCALAR': 1}[spec['type']]
        offset, width = view['byteOffset'], view['byteLength']
        _check(offset % 4 == 0 and offset+width <= size and
               spec['count']*n*np.dtype(dtype).itemsize == width, 'invalid accessor span')
        return np.frombuffer(blob, dtype, spec['count']*n, offset).reshape(-1, n)

    prim = doc['meshes'][0]['primitives'][0]
    pos, normal = [accessor(prim['attributes'][k]) for k in ('POSITION', 'NORMAL')]
    index = accessor(prim['indices']).reshape(-1, 3)
    _check(index.max() < len(pos) and len(np.unique(index)) == len(pos), 'invalid GLB index')
    _check(pos.tobytes() == xp.tobytes() and normal.tobytes() == xn.tobytes()
           and index.tobytes() == xi.tobytes(), 'GLB geometry, normal or index changed')
    _check(np.max(np.abs(np.linalg.norm(normal, axis=1)-1)) < 2e-6, 'nonunit GLB normals')
    xyz = pos[:, [0, 2, 1]].astype(float) * [1000, -1000, 1000]
    welded, ids = np.unique(xyz, axis=0, return_inverse=True)
    tri = ids.ravel()[index]
    _check(len(welded) == len(p), 'GLB float precision merged distinct positions')
    volume = _topology(welded, tri)
    error = float(np.linalg.norm(welded[tri] - p[t], axis=2).max())
    dots = (_normal(pos[index].astype(float))[:, None, :] * normal[index]).sum(-1)
    _check(dots.min() > .999, 'GLB winding or normal deviates after quantization')
    edges = index.size // 2
    return dict(V=len(welded), T=len(index), E=edges, chi=len(welded)-edges+len(index),
                runtime_V=len(pos), normal_splits=len(pos)-len(welded),
                volume_mm3=volume, extent_mm=np.ptp(welded, axis=0).tolist(),
                min_mm=welded.min(0).tolist(), max_mm=welded.max(0).tolist(),
                max_error_mm=error, min_normal_dot=float(dots.min()),
                draws=1, shells=1, open_edges=0, material_slots=0, uv_layers=0,
                unit='m', up='Y', index_bits=8*index.dtype.itemsize,
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                geometry=digest, meta=doc['extras']['meta'])
