# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the public queue on a disposable, untextured icosphere."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {"auto": {"target_triangles": 1200}, "patch": {"max_quads": 32}, "guided": {}}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixture(output):
    import bpy

    assert bpy.app.background and not bpy.app.online_access
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.use_auto_save_temporary_files = False
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, calc_uvs=False)
    obj = bpy.context.object
    obj.name = "Sphere"
    assert len(obj.data.vertices) == 2562 and len(obj.data.polygons) == 5120
    assert not obj.data.materials and not obj.data.uv_layers
    assert not output.exists()
    assert bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True) == {"FINISHED"}


def prepare(blender, tmp, env):
    src = tmp / "sphere.blend"
    subprocess.run([blender, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
                    "-t", "2", "--python-exit-code", "1", "-P", Path(__file__).resolve(),
                    "--", "--fixture", src], cwd=tmp, env=env, check=True, timeout=90)
    key = sha(src)
    items = [dict(id=route, route=route, object="Sphere", options=opt,
                  source=src.relative_to(ROOT).as_posix(), sha256=key)
             for route, opt in OPTIONS.items()]
    manifest = tmp / "parts.json"
    manifest.write_text(json.dumps(dict(items=items, timeout_s=120)), encoding="utf8")
    return src, key, manifest


def verify(route, part, base, tmp):
    assert part["status"] == "done" and part["stage"] == "verified" and part["percent"] == 100
    assert part["attempt"] == 1 and part["output"] == route + ".blend"
    path = base / part["output"]
    assert path.is_file() and path.stat().st_size > 0
    job = Path(part["work"]).resolve(strict=True)
    assert job.is_relative_to(tmp)

    def result(phase):
        doc = json.loads((job / (phase + ".json")).read_text("utf8"))
        assert doc["ok"], doc
        return doc["result"]

    build, check = result("build"), result("verify")
    assert build["route"] == route and build["source"] == "Sphere"
    if route == "auto":
        stats = build["result"]
        assert stats["source"]["triangles"] == 5120 and stats["proxy"]["faces"] <= 1200
        assert 0 < stats["output"]["quads"] == build["faces"] < 5120
        assert check["topology_preserved"] and check["non_adjacent_pairs"] == 0
        assert check["original_to_candidate"]["centres"] == 5120
        assert check["candidate_to_original"]["centres"] == build["faces"]
        for direction in ("original_to_candidate", "candidate_to_original"):
            assert 0 <= check[direction]["max"] < 0.02
    elif route == "patch":
        assert check["same_tessellation"] and check["max_displacement"] == 0
        assert check["vertices_checked"] == 2562 and check["original_triangles_checked"] == 5120
        assert 8 <= check["merged_pairs"] == 5120 - build["faces"] <= 32
    else:
        assert check["source_unchanged"] and check["preserved_vertices"] == 2562
        assert 0 < check["quads"] == 5120 - build["faces"]
    print(f"{route}: verified {build['faces']} faces")
    return sha(path)


def smoke(blender, tmp):
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), PYTHONDONTWRITEBYTECODE="1",
               BLENDER_USER_CONFIG=str(tmp), BLENDER_USER_EXTENSIONS=str(tmp), BLENDER_USER_SCRIPTS=str(tmp))
    src, key, manifest = prepare(blender, tmp, env)

    def queue(*args, code=0, root=ROOT, jobs=tmp / "jobs"):
        cmd = ["pwsh", "-NoProfile", "-File", root / "blenderctl.ps1", "--blender", blender,
               "--compact", "--jobs-dir", jobs, "retopo-queue", *args]
        p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, encoding="utf8",
                           errors="replace", timeout=780)
        assert p.returncode == code, (p.returncode, p.stdout[-1800:], p.stderr[-1000:])
        doc = json.loads(p.stdout)
        if code == 2:
            assert not doc["ok"] and doc["error"]["code"] == "INVALID_REQUEST"
            return doc["error"]["message"]
        assert doc["ok"] and doc["command"] == "retopo-queue." + args[0], doc
        return doc["data"]

    initial = queue("init", manifest, "--queue", "full")
    base = Path(initial["root"]).resolve(strict=True)
    assert initial["items"] == len(OPTIONS) and base.is_relative_to(tmp)
    pending = queue("status", "full")
    assert not pending["running"] and not pending["complete"]
    assert all(part["status"] == "pending" for part in pending["parts"].values())
    report = queue("run", "full")
    assert report["complete"] and not report["cancelled"]
    before = {r: verify(r, report["parts"][r], base, tmp) for r in OPTIONS}
    resumed = queue("run", "full")
    assert resumed["complete"] and resumed["parts"] == report["parts"]
    assert before == {r: sha(base / (r + ".blend")) for r in OPTIONS}
    assert not queue("cancel", "full")["requested"]

    # Cancel an active run, then resume using the same inputs and solver.
    run_dir = Path(queue("init", manifest, "--queue", "stop")["root"])
    cmd = ["pwsh", "-NoProfile", "-File", ROOT / "blenderctl.ps1", "--blender", blender,
           "--compact", "--jobs-dir", tmp / "jobs", "retopo-queue", "run", "stop"]
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf8") as child:
        deadline = time.monotonic() + 30
        db = sqlite3.connect(run_dir / "state.sqlite")
        try:
            while not db.execute("SELECT owner FROM meta").fetchone()[0]:
                assert child.poll() is None and time.monotonic() < deadline, "Queue did not start"
                time.sleep(0.05)
            assert queue("cancel", "stop")["requested"]
        finally:
            db.close()
        stdout, stderr = child.communicate(timeout=60)
        assert child.returncode == 3 and json.loads(stdout)["data"]["cancelled"], (stdout, stderr)
    assert not queue("status", "stop")["complete"]
    assert queue("run", "stop")["complete"]

    # Simulate an external edit to a disposable result. Neither resume nor retry
    # may restore the old file or claim the edited version passed verification.
    edited = base / "guided.blend"
    with edited.open("ab") as stream:
        stream.write(b"external edit")
    changed = sha(edited)
    for report in (queue("status", "full"), queue("run", "full", "--retry", code=3)):
        assert not report["complete"] and report["parts"]["guided"]["status"] == "conflict"
        assert all(report["parts"][r]["status"] == "done" for r in ("auto", "patch"))
    assert sha(edited) == changed != before["guided"] and sha(src) == key

    # Use a separate source-only checkout. Leave installed libraries untouched.
    bare = tmp / "bare"
    shutil.copytree(ROOT / "tools", bare / "tools",
                    ignore=shutil.ignore_patterns("*.dll", "native.json", "__pycache__"))
    shutil.copyfile(ROOT / "blenderctl.ps1", bare / "blenderctl.ps1")
    local = bare / "work"
    local.mkdir()
    shutil.copyfile(src, local / src.name)
    single = local / "single.json"
    context = dict(root=bare, jobs=local / "jobs")
    def plan(routes):
        items = [dict(id=r, object="Sphere", route=r, options=OPTIONS[r],
                      source="work/sphere.blend", sha256=key) for r in routes]
        single.write_text(json.dumps({"items": items}), encoding="utf8")

    plan(["auto"])
    assert "build_native.ps1" in queue("init", single, "--queue", "bare", code=2, **context)
    plan(["guided", "patch"])
    init = queue("init", single, "--queue", "bare", **context)
    report = queue("run", "bare", **context)
    assert report["complete"] and sha(local / src.name) == key
    for route in ("guided", "patch"):
        verify(route, report["parts"][route], Path(init["root"]), local)
    print("Queue passed with both native libraries and in a separate source-only tree.")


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
        work = ROOT / "work"
        work.mkdir(exist_ok=True)
        assert work.resolve() == work
        with tempfile.TemporaryDirectory(dir=work, prefix="queue-") as folder:
            smoke(args.blender.resolve(strict=True), Path(folder))
