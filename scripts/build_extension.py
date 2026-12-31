# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the two Blender sidebar panels from the same sources as the CLI."""

import argparse
import hashlib
from pathlib import Path
import re
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "tools/blenderctl/retopo_runtime"
EXTENSION = ROOT / "extension"
MANIFEST = tomllib.loads((EXTENSION / "blender_manifest.toml").read_text("utf-8"))
FILES = (
    "01/retopology/__init__.py", "01/retopology/regions.py",
    "02/candidates/__init__.py", "02/quality/__init__.py", "03/lathe/__init__.py",
    "04/rt_workbench/contract.py", "04/rt_workbench/core.py",
    "04/rt_workbench/geometry.py", "04/rt_workbench/panel.py",
    "04/rt_workbench/repatch.py", "04/rt_workbench/transitions.py", "04/rt_workbench/charts.py",
    "04/rt_workbench/fidelity.py", "04/rt_workbench/surface_fit.py",
    "appearance_guard.py", "person_panel.py", "wrap_surface.py", "reflow.py",
)


def replace_block(text, start, end, replacement):
    """Fail on ambiguous source changes instead of packaging a partial adapter."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Check the extension adapter for {start}")
    return text[:text.index(start)] + replacement + text[text.index(end, text.index(start)):]


def package_source(source):
    # Standalone workers use a private process. An installed extension must use
    # relative imports and leave other add-ons' search paths and names alone.
    code = (RUNTIME / source).read_text("utf-8")
    if source.endswith("/geometry.py"):
        code = replace_block(code, "root=Path(__file__)", "from retopology import ", "")
        code = code.replace("import sys, json\nfrom pathlib import Path\n", "import json\n")
    elif source == "person_panel.py":
        code = replace_block(code, "def register(bridge_dir=None):", "    registered = []",
                             "def register():\n")
        code = code.replace("from pathlib import Path\nfrom types import ModuleType\n",
                            "from . import wrap_surface as _wrap, reflow as _reflow\n")
        code = code.replace("from appearance_guard import ", "from .appearance_guard import ")
    if source.endswith(("/geometry.py", "/repatch.py")) or source.startswith("02/candidates/"):
        code = re.sub(r"(?m)^from (retopology|quality|lathe|candidates)\b", r"from ..\1", code)
    if "sys.path" in code or "exec(compile(" in code:
        raise ValueError(f"Unexpected process-level import setup in {source}")
    compile(code, source, "exec")
    return code.encode("utf-8")


def members():
    for name in ("blender_manifest.toml", "__init__.py"):
        yield name, (EXTENSION / name).read_text("utf-8").encode("utf-8")
    for name in ("LICENSE", "NOTICE.md"):
        yield name, (ROOT / name).read_text("utf-8").encode("utf-8")
    yield "rt_workbench/__init__.py", b'from .contract import VERSION\n'
    for source in FILES:
        yield source.split("/", 1)[-1], package_source(source)


def build(path):
    contents = list(members())
    if len({name for name, _ in contents}) != len(contents):
        raise ValueError("Overlapping extension paths")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x") as archive:
        for name, data in sorted(contents):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as archive:
        if archive.testzip() is not None or dict(contents) != {n: archive.read(n) for n in archive.namelist()}:
            raise ValueError(f"ZIP verification failed for {path}")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New ZIP path", default=(
        ROOT / "dist" / f"{MANIFEST['id']}-{MANIFEST['version']}.zip"))
    build(parser.parse_args().output)
