# SPDX-License-Identifier: GPL-3.0-or-later
"""Package a clean Git checkout and the two locally built Windows libraries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_extension

ROOT = build_extension.ROOT
VERSION = build_extension.MANIFEST["version"]
NATIVE = "tools/blenderctl/retopo_runtime/05/"
SKILL = "skills/blender-retopology/"
TOP = {".gitattributes", ".gitignore", "LICENSE", "NOTICE.md", "README.md", "README.en.md",
       "CHANGELOG.md", "blenderctl.ps1"}
FOLDERS = {"extension", "scripts", "docs", "native", "tests", "tools", "skills"}
TYPES = {".md", ".toml", ".ps1", ".py", ".cpp", ".cmd", ".yaml", ".json", ".png"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sources():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit or restore tracked changes before packaging")
    names = git("ls-files", "-z").decode("utf-8").strip("\0").split("\0")
    if not TOP <= set(names) or SKILL + "SKILL.md" not in names:
        raise ValueError("Expected the complete source tree")
    data = {}
    for name in names:
        p = ROOT / name
        if name not in TOP and (name.split("/")[0] not in FOLDERS or p.suffix not in TYPES):
            raise ValueError(f"Unexpected path {name}")
        if p.resolve() != p or not p.is_file():
            raise ValueError(f"Expected regular file {name}")
        data[name] = p.read_bytes()
    return data


def libraries():
    manifest = NATIVE + "native.json"
    data = {manifest: (ROOT / manifest).read_bytes()}
    hashes = json.loads(data[manifest])
    if set(hashes) != {"stats.dll", "reducer_local.dll"}:
        raise ValueError("Unexpected library manifest")
    for name, digest in hashes.items():
        path = ROOT / NATIVE / name
        blob = path.read_bytes()
        if path.resolve() != path or sha(blob) != digest or not blob.startswith(b"MZ"):
            raise ValueError(f"Invalid local build for {name}")
        data[NATIVE + name] = blob
    return data


def archive(path, members):
    with ZipFile(path, "x") as out:
        for name, payload in sorted(members.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as check:
        if check.testzip() or members != {name: check.read(name) for name in check.namelist()}:
            raise ValueError(f"Invalid archive {path}")


def release(out):
    src = sources()
    native = libraries()
    skill = {name.removeprefix("skills/"): content for name, content in src.items() if name.startswith(SKILL)}
    for name in ("LICENSE", "NOTICE.md"):
        skill["blender-retopology/" + name] = src[name]
    full = {"blender-retopology-workflow/" + name: blob for name, blob in (src | native).items()}
    out.mkdir(parents=True, exist_ok=False)
    addon = out / f"retopology_workflow-{VERSION}.zip"
    standalone = out / f"blender-retopology-skill-{VERSION}.zip"
    portable = out / f"blender-retopology-workflow-{VERSION}-windows-x64.zip"
    build_extension.build(addon)
    archive(standalone, skill)
    archive(portable, full)
    lines = "".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted((addon, standalone, portable)))
    (out / "SHA256SUMS.txt").write_text(lines, encoding="ascii", newline="\n")
    print(lines, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / ("v" + VERSION),
                        help="New directory outside tracked source files")
    release(parser.parse_args().output)
