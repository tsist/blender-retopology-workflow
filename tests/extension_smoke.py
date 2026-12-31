# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate, install, exercise and uninstall the extension in a temporary profile.

Run this file with regular Python. It invokes Blender's official extension commands.
Use only trusted packages and trusted synthetic fixtures.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PACKAGE = "retopology_workflow"


def inside_blender(fixtures):
    import addon_utils
    import bpy

    ctx = bpy.context
    assert bpy.app.background and not bpy.app.online_access and "--factory-startup" in sys.argv
    expected = Path(os.environ["BLENDER_USER_EXTENSIONS"]).resolve()
    assert Path(bpy.utils.user_resource("EXTENSIONS")).resolve() == expected
    assert expected.parent == Path.cwd().resolve()
    addon = "bl_ext.user_default." + PACKAGE
    names = ("quality", "candidates", "retopology", "lathe", "appearance_guard", "wrap_surface", "reflow",
             "repatch", "transitions", "charts", "fidelity", "surface_fit")
    existing = {name: sys.modules.get(name) for name in names}
    paths = sys.path[:]
    for _ in range(2):
        module = addon_utils.enable(addon, default_set=False)
        assert module and Path(module.__file__).resolve().parent == expected / "user_default" / PACKAGE
        assert bpy.types.VIEW3D_PT_rt04_workbench.bl_category == bpy.types.RTPERSON_PT_panel.bl_category
        assert hasattr(bpy.types.Scene, "rt04_ui") and hasattr(bpy.types.Scene, "rt_person")
        assert paths == sys.path and existing == {name: sys.modules.get(name) for name in names}
        addon_utils.disable(addon, default_set=False)
        assert not hasattr(bpy.types.Scene, "rt04_ui") and not hasattr(bpy.types.Scene, "rt_person")
        assert not hasattr(bpy.types, "VIEW3D_PT_rt04_workbench") and not hasattr(bpy.types, "RTPERSON_PT_panel")

    assert addon_utils.enable(addon, default_set=False)

    def load(name):
        bpy.ops.wm.open_mainfile(filepath=str(fixtures / (name + ".blend")), load_ui=False, use_scripts=False)
        ctx.view_layer.update()

    def points(obj):
        return [tuple(v.co) for v in obj.data.vertices]

    def ring(action, **options):
        assert bpy.ops.rt04.action(action=action, **options) == {"FINISHED"}

    load("Sleeve")
    original = ctx.scene.objects["Sleeve"]
    source = points(original)
    ring("start", object=original.name)
    assert ctx.active_object.data != original.data
    ring("ring", segments=48, diameter_mm=2.0)
    cage = ctx.active_object
    assert cage.visible_get() and cage.hide_render and not original.hide_render
    assert len(cage.data.polygons) == 384 and all(p.loop_total == 4 for p in cage.data.polygons)
    assert len(cage.data.vertices) == 384 and source == points(original)
    ring("back")
    assert points(ctx.active_object) == source
    ring("generate", policy="guided")
    assert source == points(original) and len(ctx.active_object.data.polygons) == 256

    # First 64 triangles of the synthetic sleeve span the outer wall. Keep
    # the other 448 triangles untouched. Exercise both entry paths for UI.
    import bmesh
    load("Sleeve")
    original = ctx.scene.objects["Sleeve"]
    ring("start", object=original.name)
    trial = ctx.active_object
    ui = ctx.scene.rt04_ui
    ui.density, ui.rows = "rows", 3
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.select_all(action="DESELECT")
    bm = bmesh.from_edit_mesh(trial.data)
    bm.faces.ensure_lookup_table()
    for idx in range(64):
        bm.faces[idx].select_set(True)
    bmesh.update_edit_mesh(trial.data, loop_triangles=False, destructive=False)
    count = len(bpy.data.meshes)
    ring("patch_preview")
    assert ctx.mode == "EDIT_MESH" and len(bpy.data.meshes) == count
    assert {f.index for f in bmesh.from_edit_mesh(trial.data).faces if f.select} == set(range(64))
    ui.rows = 4
    assert bpy.ops.rt04.action(action="patch_apply") == {"CANCELLED"}
    assert ctx.mode == "EDIT_MESH" and ctx.active_object == trial
    ui.rows = 3
    ring("patch_preview")
    bm = bmesh.from_edit_mesh(trial.data)
    bm.faces.ensure_lookup_table()
    bm.faces[63].select_set(False)
    bmesh.update_edit_mesh(trial.data, loop_triangles=False, destructive=False)
    assert bpy.ops.rt04.action(action="patch_apply") == {"CANCELLED"}
    assert ctx.mode == "EDIT_MESH" and len(bpy.data.meshes) == count
    bm.faces[63].select_set(True)
    bmesh.update_edit_mesh(trial.data, loop_triangles=False, destructive=False)
    ring("patch_preview")
    ring("patch_apply", choice=0)
    assert ctx.mode == "OBJECT" and ctx.active_object != trial
    assert len(ctx.active_object.data.polygons) == 448 + 96
    assert sum(f.loop_total == 4 for f in ctx.active_object.data.polygons) == 96
    ring("back")
    assert ctx.active_object == trial and points(trial) == source
    bpy.ops.object.mode_set(mode="EDIT")
    ring("mark", kind="bad", mode="replace")
    bpy.ops.object.mode_set(mode="OBJECT")
    ui.density, ui.size_mm = "size_mm", 3.7
    ring("patch_preview")
    assert ctx.active_object == trial
    ring("patch_apply", choice=0)
    assert len(ctx.active_object.data.polygons) == 448 + 96
    assert points(original) == source and paths == sys.path

    import math
    for mode in ("rim", "rim_fit", "faceted"):
        load("Sleeve")
        n=24
        coords=[(r*math.cos(k*math.tau/n+turn),r*math.sin(k*math.tau/n+turn),z)
                for r,z,turn in ((.02,0,0),(.018,.002,.04 if mode=="faceted" else 0),(.012,.002,0))
                for k in range(n)]
        fs=[(i+k,i+(k+1)%n,i+n+(k+1)%n,i+n+k) for i in (0,n) for k in range(n)]
        mesh=bpy.data.meshes.new("Static rim")
        mesh.from_pydata(coords,[],fs)
        mesh.update()
        item=bpy.data.objects.new("Static rim",mesh)
        ctx.scene.collection.objects.link(item)
        ctx.view_layer.update()
        ring("start",object=item.name)
        ui=ctx.scene.rt04_ui
        ui.patch_mode=mode
        ui.density="auto"
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bm=bmesh.from_edit_mesh(ctx.active_object.data)
        bpy.ops.mesh.select_all(action="DESELECT")
        for f in bm.faces:
            if mode in ("rim","rim_fit") or f.index<n:
                f.select_set(True)
        bmesh.update_edit_mesh(ctx.active_object.data,loop_triangles=False,destructive=False)
        ring("patch_preview")
        ui.patch_mode="auto"
        assert bpy.ops.rt04.action(action="patch_apply")=={"CANCELLED"}
        ui.patch_mode=mode
        ring("patch_preview")
        ring("patch_apply",choice=0)
        assert len(ctx.active_object.data.polygons)==n*(7 if mode!="faceted" else 12)
        if mode=="rim_fit":
            result=ctx.active_object
            assert [m.type for m in result.modifiers]==["SUBSURF","NODES"]
            actual=result.evaluated_get(ctx.evaluated_depsgraph_get())
            assert len(actual.data.polygons)==4*len(item.data.loops)
        ring("back")
        assert len(ctx.active_object.data.polygons)==n*2

    load("Calibration")
    base, target = (ctx.scene.objects[name] for name in ("Character", "Surface"))
    settings = ctx.scene.rt_person
    settings.draft, settings.target, settings.method = base, target, "FIT"
    before = points(base)
    locks = {v.index for v in base.data.vertices
             if any(g.group == base.vertex_groups["lower"].index and g.weight > 0 for g in v.groups)}

    def person(action, **options):
        assert bpy.ops.rt_person.action(action=action, **options) == {"FINISHED"}

    person("ALL")
    settings.group = "lower"
    person("GROUP", fixed=True)
    settings.radius, settings.steps = .012, 8
    person("CHECK")
    person("PREVIEW")
    trial = settings.trial
    assert settings.locked_n == len(locks) == 73 and settings.stage == "PREVIEW"
    assert trial.data != base.data and trial.visible_get() and not trial.hide_render
    changed = {i for i, (a, b) in enumerate(zip(before, points(trial), strict=True)) if a != b}
    assert not changed.intersection(locks) and len(changed) == 193
    for old, new in zip(base.data.shape_keys.key_blocks, trial.data.shape_keys.key_blocks, strict=True):
        assert all(old.data[i].co == new.data[i].co for i in locks)
    person("ORIGINAL")
    assert not trial.visible_get() and base.visible_get()
    person("CANDIDATE")
    person("ACCEPT")
    assert settings.stage == "ACCEPTED" and trial.visible_get() and not target.visible_get()
    person("REVERT")
    assert settings.stage == "IDLE" and not trial.visible_get() and base.visible_get() and target.visible_get()
    assert before == points(base)
    addon_utils.disable(addon, default_set=False)
    assert existing == {name: sys.modules.get(name) for name in names}
    print("EXTENSION_OK " + json.dumps(dict(blender=bpy.app.version_string, build=bpy.app.build_hash.decode(),
          panels=2, repeated_enable=True, rim_and_facets=True, ring_quads=384, guided_quads=256, patch_quads=96,
          stale_patch_rejected=True, selection_change_rejected=True, patch_undo=True, locked=len(locks),
          moved=len(changed), reverted=True, imports_isolated=True)))


def smoke(blender, archive, fixtures, temp_parent):
    sources = [fixtures / name for name in ("Sleeve.blend", "Calibration.blend")]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
    with tempfile.TemporaryDirectory(dir=temp_parent, prefix="extension-") as directory:
        root = Path(directory).resolve()
        env = dict(os.environ, TEMP=str(root), TMP=str(root), TMPDIR=str(root), PYTHONDONTWRITEBYTECODE="1")
        for name in ("CONFIG", "SCRIPTS", "RESOURCES", "EXTENSIONS"):
            path = root / name
            path.mkdir()
            env["BLENDER_USER_" + name] = str(path)
        (root / "EXTENSIONS/blender_org").mkdir()
        installed = root / "EXTENSIONS/user_default" / PACKAGE

        def run(*args):
            cp = subprocess.run([blender, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
                                 "--python-exit-code", "1", *args], cwd=root, env=env, timeout=120,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
            if cp.returncode or "FATAL_ERROR" in cp.stdout or "Traceback (most recent call last)" in cp.stdout:
                raise RuntimeError(cp.stdout[-3000:])
            return cp.stdout

        command = ("--command", "extension")
        run(*command, "validate", archive)
        run(*command, "install-file", "--repo", "user_default", "--enable", "--no-prefs", archive)
        assert (installed / "blender_manifest.toml").is_file()
        try:
            output = run("-P", Path(__file__).resolve(), "--", fixtures)
            lines = [line for line in output.splitlines() if line.startswith("EXTENSION_OK ")]
            if len(lines) != 1:
                raise RuntimeError(output[-3000:])
            result = json.loads(lines[0].removeprefix("EXTENSION_OK "))
        finally:
            run(*command, "remove", "--no-prefs", "user_default." + PACKAGE)
        assert not installed.exists() and hashes == [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
        result.update(validated=True, installed=True, removed=True, fixtures_unchanged=True,
                      sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this test with assertions enabled")
    if "bpy" in sys.modules and "--" in sys.argv:
        inside_blender(Path(sys.argv[-1]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--blender", type=Path, required=True)
        p.add_argument("--zip", type=Path, required=True)
        p.add_argument("--fixtures", type=Path, required=True, help="Directory with Sleeve.blend and Calibration.blend")
        p.add_argument("--temp-parent", type=Path, help="Existing scratch directory for the temporary profile")
        args = p.parse_args()
        smoke(args.blender.resolve(strict=True), args.zip.resolve(strict=True),
              args.fixtures.resolve(strict=True), args.temp_parent)
