# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Python 3.13 and BLENDER_EXE set, or pass --blender PATH."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def fixture(output):
    import bpy

    assert bpy.app.background and not bpy.app.online_access
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.use_auto_save_temporary_files = False

    def material(name):
        mat = bpy.data.materials.new(name)
        if mat.node_tree is None:
            mat.use_nodes = True
        return mat

    flat = material("Flat")
    linked = material("Packed")
    tree = linked.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new("Swatch", width=32, height=32)
    tex.image.pixels[0:4] = [0.25, 0.5, 0.75, 1.0]
    tex.image.update()
    tex.image.pack()
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    uv_map = tree.nodes.new("ShaderNodeUVMap")
    uv_map.uv_map = "Layout"
    tree.links.new(uv_map.outputs["UV"], tex.inputs["Vector"])

    triangle = [(0.125, 0.125), (0.875, 0.125), (0.125, 0.875)]

    def sample(name, uv=triangle, mat=flat):
        mesh = bpy.data.meshes.new(name)
        count = 2 if uv and len(uv) == 6 else 1
        points = [(x + 2 * i, y, 0) for i in range(count) for x, y in [(0, 0), (1, 0), (0, 1)]]
        mesh.from_pydata(points, [], [(i, i+1, i+2) for i in range(0, len(points), 3)])
        if uv is not None:
            layer = mesh.uv_layers.new(name="Layout")
            for corner, co in zip(layer.uv, uv, strict=True):
                corner.vector = co
            layer.active_render = True
        if mat is not None:
            mesh.materials.append(mat)
        mesh.update()
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))

    sample("Valid", mat=linked)
    sample("NoUV", uv=None)
    sample("NoMaterial", mat=None)
    sample("NoMap", uv=None, mat=linked)
    sample("Overlap", uv=triangle * 2)
    sample("Outside", uv=[(1.25, 0.25), *triangle[1:]])
    sample("Collapsed", uv=[(0.5, 0.5)] * 3)
    assert not output.exists()
    assert bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True) == {"FINISHED"}


def smoke(blender, tmp):
    flags = [blender, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
             "-t", "2", "--python-exit-code", "1", "-P"]
    worker = Path(__file__).resolve().parents[1] / "tools/blenderctl/retopo_runtime/06/diagnose.py"
    src = tmp / "appearance.blend"

    def run(script, *args, error=None):
        p = subprocess.run([*flags, script, "--", *args], cwd=tmp, timeout=120,
                           env=dict(os.environ, TEMP=str(tmp), TMP=str(tmp), PYTHONDONTWRITEBYTECODE="1"),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8", errors="replace")
        lines = [line[5:] for line in p.stdout.splitlines() if line.startswith("RT06 ")]
        if error:
            assert p.returncode != 0 and not lines and error in p.stdout, p.stdout[-1600:]
        else:
            assert p.returncode == 0, p.stdout[-1600:]
            if script == worker:
                assert len(lines) == 1
                return json.loads(lines[0])

    run(Path(__file__).resolve(), "--fixture", src)
    key = hashlib.sha256(src.read_bytes()).hexdigest()

    def inspect(name):
        data = run(worker, src, key, name)
        assert data["object"] == name and data["sha256"] == key
        return data["material"], data["uv"]

    mat, uv = inspect("Valid")
    assert mat["ok"] and uv["ok"] and uv["complete"] and uv["resolution"] == [32, 32]
    assert uv["islands"] == 1 and uv["triangles"] == 1
    assert mat["images"]["Swatch"]["packed"] and mat["images"]["Swatch"]["packed_sha256"]
    channels = mat["slots"][0]["channels"]
    assert set(channels) == {"base_color", "metallic", "roughness", "normal"}
    assert channels["base_color"]["sources"][0]["uv"] == "Layout"
    mat, uv = inspect("NoUV")
    assert mat["ok"] and not uv["ok"] and uv["reason"] == "No active render UV"
    mat, uv = inspect("NoMaterial")
    assert not mat["ok"] and uv["ok"] and "MISSING_MATERIAL" in mat["slots"][0]["issues"]
    mat, uv = inspect("NoMap")
    assert not mat["ok"] and not uv["ok"] and "MISSING_TILE_UV" in mat["issues"][0]
    for name, field in (("Overlap", "overlaps"), ("Outside", "outside"), ("Collapsed", "degenerate")):
        mat, uv = inspect(name)
        assert mat["ok"] and not uv["ok"] and uv[field] == 1 and uv["examples"], uv
    run(worker, src, key, "Absent", error="Named mesh not found")
    run(worker, src, "0" * 64, "Valid", error="Input revision changed")
    assert hashlib.sha256(src.read_bytes()).hexdigest() == key
    print("Appearance preflight passed for seven meshes and two rejected requests.")


if __name__ == "__main__":
    if sys.argv[-2:-1] == ["--fixture"] and "--" in sys.argv:
        fixture(Path(sys.argv[-1]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--blender", type=Path, default=os.environ.get("BLENDER_EXE"))
        args = parser.parse_args()
        if not args.blender:
            parser.error("Set BLENDER_EXE or supply --blender PATH")
        if not __debug__:
            parser.error("Run without -O to enable assertions")
        with tempfile.TemporaryDirectory(prefix="appearance-") as tmp:
            smoke(args.blender.resolve(strict=True), Path(tmp))
