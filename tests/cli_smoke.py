# SPDX-License-Identifier: GPL-3.0-or-later
"""Run after blenderctl.ps1 examples. All writes are confined to a new work subfolder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "tools/blenderctl/retopo_runtime"
SKILL = ROOT / "skills/blender-retopology"
SLEEVE = KIT / "Sleeve.blend"
CALIBRATION = KIT / "Calibration.blend"
BENCH, PERSON, APPEARANCE = "retopo", "retopo-person", "retopo-appearance"
STALE = "0" * 64


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(out):
    """Check the saved meshes directly and make a manual edit to a separate copy."""
    import bpy

    assert bpy.app.background and not bpy.app.online_access and "--disable-autoexec" in sys.argv
    assert out.parent == ROOT / "work" and out == Path.cwd().resolve()
    ctx = bpy.context
    ctx.preferences.filepaths.save_version = 0

    def load(path):
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
        ctx.view_layer.update()
        return ctx.scene.objects

    def geometry(obj):
        m = obj.data
        return ([tuple(v.co) for v in m.vertices], [tuple(e.vertices) for e in m.edges],
                [tuple(p.vertices) for p in m.polygons])

    source = geometry(load(SLEEVE)["Sleeve"])
    for name, quads in (("ring", 384), ("guided", 263), ("patch", 128), ("repair", 1), ("review", 0)):
        scene = load(out / (name + ".blend"))
        candidate = ctx.active_object
        assert candidate.visible_get() and candidate.hide_render and not scene["Sleeve"].hide_render
        assert geometry(scene["Sleeve"]) == source and candidate.data.users == 1
        assert sum(p.loop_total == 4 for p in candidate.data.polygons) == quads
        if name == "patch":
            points, _, faces = geometry(candidate)
            assert points[:len(source[0])] == source[0]
            assert len(points) == len(source[0]) + 3 * 32
            assert {f for f in faces if len(f) == 3} == set(source[2][64:])
            levels = sorted({round(p[2] * 1000, 4) for p in points[len(source[0]):]})
            assert levels == [-3.25, -0.5, 2.25]
    assert geometry(candidate) == source
    candidate.data.vertices[137].co.z += .0001
    candidate.data.update()
    moved = out / "manual.blend"
    assert not moved.exists()
    assert bpy.ops.wm.save_as_mainfile(filepath=str(moved), copy=True, compress=True) == {"FINISHED"}

    scene = load(CALIBRATION)
    reference, draft, character = (geometry(scene[n]) for n in ("Surface", "Draft", "Character"))
    obj = scene["Character"]
    lower = obj.vertex_groups["lower"].index
    locked = {v.index for v in obj.data.vertices if any(g.group == lower and g.weight > 0 for g in v.groups)}
    keys = [[v.co.copy() for v in k.data] for k in obj.data.shape_keys.key_blocks]
    assert len(locked) == 73 and len(keys) >= 2
    for name in ("fit", "refit", "loft"):
        scene = load(out / (name + ".blend"))
        obj = ctx.active_object
        assert obj.visible_get() and obj.visible_camera and not obj.hide_render
        assert geometry(scene["Surface"]) == reference and scene["Surface"].hide_render
        points, edges, faces = geometry(obj)
        if name == "loft":
            assert len(points) == 120 and len(faces) == 96 and all(len(f) == 4 for f in faces)
            assert len(obj.vertex_groups) == 5
            continue
        base = character if name == "fit" else draft
        assert (edges, faces) == base[1:]
        changed = {i for i, (a, b) in enumerate(zip(points, base[0], strict=True)) if a != b}
        if name == "refit":
            assert changed and changed <= set(range(4, 13)) and geometry(scene["Draft"]) == draft
            continue
        assert len(changed) == 193 and not changed.intersection(locked)
        for before, after in zip(keys, obj.data.shape_keys.key_blocks, strict=True):
            for i, point in enumerate(after.data):
                delta = point.co - before[i]
                assert (delta - (obj.data.vertices[i].co - keys[0][i])).length < 1e-7
                assert i not in locked or point.co == before[i]
    # A separate material fixture exercises the positive channel path, too.
    bpy.ops.mesh.primitive_plane_add(size=1, calc_uvs=True)
    plane = ctx.active_object
    plane.name = "Sample"
    mat = bpy.data.materials.new("Swatch")
    mat.use_nodes = True
    plane.data.materials.append(mat)
    nodes = mat.node_tree.nodes
    image_node = nodes.new("ShaderNodeTexImage")
    swatch = bpy.data.images.new("Swatch", width=32, height=32)
    swatch.pixels[:] = [.4, .2, .1, 1.0] * (32 * 32)
    swatch.pack()
    assert swatch.packed_file
    image_node.image = swatch
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    mat.node_tree.links.new(image_node.outputs["Color"], shader.inputs["Base Color"])
    sample = out / "sample.blend"
    assert not sample.exists()
    assert bpy.ops.wm.save_as_mainfile(filepath=str(sample), copy=True, compress=True) == {"FINISHED"}
    print("CLI_PROBE_OK")


def exercise(binary, out):
    env = dict(os.environ, TMP=str(out), TEMP=str(out), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    for part in ("CONFIG", "EXTENSIONS", "SCRIPTS", "RESOURCES", "DATAFILES"):
        env["BLENDER_USER_" + part] = str(out / part.lower())
    cli = ["pwsh", "-NoProfile", "-File", ROOT / "blenderctl.ps1", "--blender", binary,
           "--compact", "--jobs-dir", out / "jobs"]
    completed = set()
    rejected = []

    def execute(args, code=0):
        cp = subprocess.run(args, cwd=out, env=env, timeout=240, capture_output=True,
                            encoding="utf-8", errors="replace")
        assert cp.returncode == code, (args, cp.returncode, cp.stdout[-1500:], cp.stderr[-800:])
        return cp.stdout

    def call(*args, fail=False):
        result = json.loads(execute([*cli, *args], 2 if fail else 0))
        assert result["ok"] is (not fail), result
        if fail:
            assert result["error"]["code"] == "INVALID_REQUEST" and result["error"]["message"]
            return result["error"]["message"]
        return result["data"]

    def inspect(domain, path, *names):
        key = digest(path)
        args = (key, *names) if domain == APPEARANCE else names
        data = call(domain, "inspect", path, *args)
        assert data["sha256" if domain == APPEARANCE else "input_sha256"] == key == digest(path)
        completed.add(domain + ".inspect")
        return data

    def run(name, src, doc, *, domain=BENCH, fail=False, expected=None, target=None):
        req = out / (name + ".json")
        req.write_text(json.dumps(doc), encoding="utf-8")
        dst = target or out / (name + ".blend")
        before = digest(src)
        existing = digest(dst) if dst.exists() else None
        data = call(domain, "run", src, "--expected-sha256", expected or before,
                    "--request", req, "--output", dst, fail=fail)
        assert digest(src) == before and not list(out.glob(".rt-*.blend"))
        if fail:
            assert (digest(dst) if dst.exists() else None) == existing
            rejected.append(name)
            return
        assert not existing and data["reopened"] and data["input_sha256"] == before
        assert Path(data["output"]) == dst and data["sha256"] == digest(dst)
        if domain == BENCH:
            s = data["state"]
            assert s == inspect(domain, dst)["state"] and not s["stale"] and not s["source_changed"]
            assert s["view"]["active"] == s["candidate"] and s["view"]["candidate"] and not s["view"]["source"]
            assert len(data["events"]) == len(doc["actions"])
            completed.update(domain + "." + step["action"] for step in doc["actions"])
        else:
            mesh = data["mesh"]
            assert data["action"] == doc["action"] and mesh["visible"] and mesh["renders"]
            assert mesh == inspect(domain, dst, mesh["name"])["mesh"]
            completed.add(domain + "." + doc["action"])
        return data

    initial = inspect(BENCH, SLEEVE)["state"]
    assert initial["revision"] == 0 and initial["mesh_count"] >= 1
    assert any(m["name"] == "Sleeve" and m["faces"] == 512 for m in initial["meshes"])
    examples = SKILL / "assets/examples"
    requests = {k: json.loads((examples / (k + ".json")).read_text("utf-8-sig"))
                for k in ("ring", "guided", "conflict", "repair", "review")}
    ring = run("ring", SLEEVE, requests["ring"])["state"]
    assert (ring["segments"], ring["faces"]) == (48, 384)
    guided = run("guided", SLEEVE, requests["guided"])["state"]
    assert guided["faces"] == 265 and guided["last"]["split"] == 8
    assert guided["counts"]["protect"] == 2 and guided["counts"]["guide"] == guided["counts"]["locked"] == 1
    repair = run("repair", SLEEVE, requests["repair"])["state"]
    assert repair["last"]["pairs"] == 1 and repair["last"]["unchanged"] == 510
    review = run("review", out / "repair.blend", requests["review"])
    assert [(e["visible"], e["display"]) for e in review["events"][:2]] == [("source", "wire"), ("candidate", "overlay")]
    assert review["events"][-1] == review["state"] and review["state"]["selection"]["faces"]["first"] == [0, 1]
    run("conflict", SLEEVE, requests["conflict"], fail=True)
    run("stale_file", SLEEVE, requests["ring"], expected=STALE, fail=True)
    run("existing", SLEEVE, requests["ring"], target=out / "ring.blend", fail=True)

    # The isolated preview process must never stage an editable file. Applying its
    # exact recipe in another process must work despite temporary workbench IDs.
    description = call(BENCH, "describe", "--action", "patch_preview")
    assert "0.01" in description["patch"]["rim_fit"]
    assert "rim_fit" in call(BENCH, "describe", "--action", "patch_apply")["actions"][0]["description"]
    doc = description["template"]
    req = out / "preview.json"
    req.write_text(json.dumps(doc), encoding="utf-8")
    before = digest(SLEEVE)
    files = set(out.rglob("*.blend"))
    preview_args = (BENCH, "preview", SLEEVE, "--request", req, "--expected-sha256")
    call(*preview_args, STALE, fail=True)
    over = dict(doc["actions"][-1], mode="rim_fit", max_error_mm=.010001)
    req.write_text(json.dumps({"actions": [doc["actions"][0], over]}), encoding="utf-8")
    assert "0.01 mm" in call(*preview_args, before, fail=True)
    req.write_text(json.dumps(doc), encoding="utf-8")
    result = call(*preview_args, before)
    assert not result["persisted"] and "output" not in result
    preview = result["preview"]
    assert abs(sum(x*x for x in preview["suggested_view"]) - 1) < 1.e-5
    assert preview == result["events"][-1]["result"] == call(*preview_args, before)["preview"]
    assert digest(SLEEVE) == before and set(out.rglob("*.blend")) == files
    completed.add("retopo.patch_preview")
    run("preview_not_run", SLEEVE, doc, fail=True)
    start, step = doc["actions"]
    apply = dict(step, action="patch_apply", token=preview["token"], choice=preview["options"][0]["id"])
    run("changed_recipe", SLEEVE, {"actions": [start, dict(apply, size_mm=1.25)]}, fail=True)
    run("stale_patch", SLEEVE, {"actions": [start, dict(apply, token=STALE)]}, fail=True)
    patch = run("patch", SLEEVE, {"actions": [start, apply]})["state"]
    assert patch["faces"] == 512 - 64 + 4 * 32

    inventory = inspect(PERSON, CALIBRATION)
    assert {m["name"] for m in inventory["meshes"]} == {"Surface", "Draft", "Character"}
    # Keep the actual examples in the published skill under test.
    lines = (SKILL / "references/character.md").read_text("utf-8").splitlines()
    cases = {}
    for line in lines:
        if line.lstrip("'").startswith('{"action":'):
            doc, _ = json.JSONDecoder().raw_decode(line.lstrip("'"))
            cases[doc["action"]] = doc
    for name in ("fit", "refit", "loft"):
        run(name, CALIBRATION, cases[name], domain=PERSON)
    run("stale_person", CALIBRATION, cases["fit"], domain=PERSON, fail=True, expected=STALE)
    run("bad_slot", CALIBRATION, dict(cases["fit"], material_map={"0": 7}), domain=PERSON, fail=True)
    run("same_path", out / "fit.blend", cases["fit"], domain=PERSON, fail=True, target=out / "fit.blend")

    probe_output = execute([binary, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
                            "--python-exit-code", "1", "-P", Path(__file__).resolve(), "--", out])
    assert "CLI_PROBE_OK" in probe_output.splitlines()
    manual = out / "manual.blend"
    state = inspect(BENCH, manual)["state"]
    assert state["stale"] and not state["source_changed"] and state["token"] == review["state"]["token"]
    run("stale_state", manual, {"actions": [dict(action="adopt", expected=STALE)]}, fail=True)
    run("unaccepted", manual, {"actions": [dict(action="repair", expected=state["token"])]}, fail=True)
    adopted = run("adopt", manual, {"actions": [dict(action="adopt", expected=state["token"])]})["state"]
    assert not adopted["last"]["reset"] and adopted["marks"]["bad"] == [0, 1]
    # Workbench stamps include the object's name, which changes on adoption.
    before = inspect(PERSON, manual, state["candidate"])["mesh"]
    after = inspect(PERSON, out / "adopt.blend", adopted["candidate"])["mesh"]
    assert before["coords"] == after["coords"] and before["topo"] == after["topo"]

    empty = inspect(APPEARANCE, SLEEVE, "Sleeve")
    assert not empty["material"]["ok"] and not empty["uv"]["ok"] and not empty["layers"]
    sphere = inspect(APPEARANCE, CALIBRATION, "Character")
    assert sphere["shape_keys"] and sphere["material"]["render_uv"] in sphere["layers"]
    assert sphere["uv"]["faces"] == sphere["material"]["faces"] == 288
    sample = inspect(APPEARANCE, out / "sample.blend", "Sample")
    assert sample["material"]["ok"] and sample["uv"]["complete"] and sample["uv"]["ok"]
    assert sample["material"]["images"]["Swatch"]["packed_sha256"]
    assert set(sample["material"]["slots"][0]["channels"]) == {"base_color", "normal", "roughness", "metallic"}
    call(APPEARANCE, "inspect", CALIBRATION, STALE, "Character", fail=True)
    rejected.append("stale_appearance")
    expected = {BENCH + "." + op for op in "start show select mark ring generate back repair adopt inspect".split()}
    expected.update({"retopo.patch_preview", "retopo.patch_apply"})
    expected.update(PERSON + "." + op for op in ("inspect", "fit", "refit", "loft"))
    assert completed == expected | {APPEARANCE + ".inspect"}
    return dict(actions=sorted(completed), rejected=rejected, direct_mesh_checks=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True)
    binary = parser.parse_args().blender.resolve(strict=True)
    if not all(f.is_file() for f in (SLEEVE, CALIBRATION)):
        parser.error("Run blenderctl.ps1 examples first")
    sources = {p: digest(p) for p in (SLEEVE, CALIBRATION)}
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    assert work.resolve() == work
    try:
        with tempfile.TemporaryDirectory(prefix="cli smoke ", dir=work) as folder:
            result = exercise(binary, Path(folder))
    finally:
        assert all(digest(p) == key for p, key in sources.items()), "Example input changed"
    print(json.dumps(dict(result, fixtures_unchanged=True), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable test assertions")
    if "--" in sys.argv:
        probe(Path(sys.argv[-1]).resolve())
    else:
        main()
