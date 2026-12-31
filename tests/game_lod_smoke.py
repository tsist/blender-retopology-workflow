# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline Windows integration test. A box tests plumbing, not LOD reduction or fit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools/blenderctl"
WORK = ROOT / "runtime/audit/test-lod-smoke"
LEVELS = ["LOD0", "LOD1", "LOD2"]


def box(path):
    """Write a closed 20 x 12 x 4 mm box, with outward winding."""
    points = [(x, y, z) for z in (0, 4) for x, y in ((0, 0), (20, 0), (20, 12), (0, 12))]
    with path.open("xb") as stream:
        stream.write(struct.pack("<80sI", b"box", 12))
        for a, b, c, d in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                           (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            for face in ((a, b, c), (a, c, d)):
                coords = [v for i in face for v in points[i]]
                stream.write(struct.pack("<12fH", 0, 0, 0, *coords, 0))


def check_draw(folder, label, revision, height):
    raw = (folder / (label + ".glb")).read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", raw)
    assert (magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON")
    doc = json.loads(raw[20:20 + length])
    meta = doc["extras"]["meta"]
    assert (meta["revision"], meta["level"], meta["unit"]) == (revision, label, "m")
    primitive, = doc["meshes"][0]["primitives"]
    assert primitive["mode"] == 4 and doc["accessors"][primitive["indices"]]["count"] == 36
    pos = doc["accessors"][primitive["attributes"]["POSITION"]]
    view = doc["bufferViews"][pos["bufferView"]]
    assert (pos["type"], pos["componentType"], pos["count"]) == ("VEC3", 5126, 24)
    assert struct.unpack_from("<I4s", raw, 20 + length) == (len(raw) - 28 - length, b"BIN\0")
    start = 28 + length + view.get("byteOffset", 0) + pos.get("byteOffset", 0)
    corners = set(struct.iter_unpack("<3f", raw[start:start + pos["count"] * 12]))
    # The exported coordinates are metres with Y up. Check all eight corners.
    expected = {(x, y, z) for x in (0, 20) for y in (0, height) for z in (-12, 0)}
    assert {tuple(round(v * 1000, 5) for v in p) for p in corners} == expected


def probe(out):
    """Reopen each version in Blender, move the upper face, reopen and undo."""
    import bpy
    assert bpy.app.background and not bpy.app.online_access and "--disable-autoexec" in sys.argv
    assert out.parent == WORK and out == Path.cwd().resolve()
    sys.path.insert(0, str(TOOLS / "retopo_runtime/04"))
    from rt_workbench.v7 import sync as v7
    from rt_workbench.v7r import sync as v7r

    ctx = bpy.context
    for key, sync, other, missing in (("v7", v7, v7r, "V7R"), ("v7r", v7r, v7, "V7")):
        revisions = set()
        for step, height in enumerate((4, 4.125, 4)):
            folder = out / (key + str(step))
            bpy.ops.wm.open_mainfile(filepath=str(folder / "Levels.blend"), load_ui=False, use_scripts=False)
            ctx.preferences.filepaths.save_version = 0
            info = sync.validate(ctx, folder)
            assert info["serial"] == step and info["version"] == sync.VERSION
            revision = sync.current(ctx)
            assert revision == info["revision"] and revision not in revisions
            revisions.add(revision)
            for label in LEVELS:
                check_draw(folder, label, revision, height)
            if not step:
                try:
                    other.read_state()
                except ValueError as exc:
                    assert str(exc) == f"no {missing} root"
                else:
                    raise AssertionError("Incompatible project accepted")
                mesh = ctx.active_object.data
                for vertex in mesh.vertices:
                    if vertex.co.z == 4:
                        vertex.co.z += .125
                mesh.update()
                sync.commit(ctx, None, out / (key + "1"))
            elif step == 1:
                sync.undo(ctx, out / (key + "2"))
    print("LOD probe passed", flush=True)


def exercise(binary, out):
    env = dict(os.environ, BLENDER_EXE=str(binary), TEMP=str(out), TMP=str(out), PYTHONDONTWRITEBYTECODE="1")
    source = out / "box.stl"
    box(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    def launch(*args):
        return subprocess.run(args, env=env, cwd=out, capture_output=True, timeout=180,
                              creationflags=subprocess.CREATE_NO_WINDOW)

    for key in ("v7", "v7r"):
        command = ("pwsh", "-NoProfile", "-File", TOOLS / f"retopo_{key}.ps1", "-Jobs", out / "jobs")
        host = launch(*command, "-CheckHost")
        assert host.returncode == 0 and json.loads(host.stdout)["ok"], host
        dest = out / (key + "0")
        build = (*command, "-Source", source, "-Unit", "mm", "-ExpectedSpanMm", "20", "-Output", dest)
        bad = launch(*build, "-ExpectedSha256", "0" * 64)
        assert bad.returncode and json.loads(bad.stdout)["accepted"] is False and not dest.exists(), bad
        assert json.loads(bad.stdout)["message"] == "原始文件版本不符"
        run = launch(*build, "-ExpectedSha256", digest)
        assert run.returncode == 0, run
        report = json.loads(run.stdout)
        assert report["ok"] and report["reopened"] and report["accepted"] is False
        assert not report["partial"] and not report["failures"] and report["master"]["Q"] == 6
        assert [row["label"] for row in report["levels"]] == LEVELS
        assert report["input_sha256"] == digest == hashlib.sha256(source.read_bytes()).hexdigest()

    test = launch(binary, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
                  "--python-exit-code", "1", "-P", Path(__file__).resolve(), "--", out)
    assert test.returncode == 0 and b"LOD probe passed" in test.stdout, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blender", type=Path, required=True)
    args = parser.parse_args()
    assert WORK.resolve() == WORK
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="box ", dir=WORK) as folder:
        exercise(args.blender.resolve(strict=True), Path(folder))
    print("V7 and V7R box smoke passed (no production acceptance)")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable test assertions")
    if "--" in sys.argv:
        probe(Path(sys.argv[-1]).resolve())
    else:
        main()
