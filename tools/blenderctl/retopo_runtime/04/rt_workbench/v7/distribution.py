"""Bind projects to the public distribution instead of old internal launchers."""
import hashlib
from pathlib import Path

REQUIRED = (
    "protocol.py",
    "registry.json",
    "launcher.py",
    "retopo_cli.py",
    "retopo_lod_worker.py",
    "retopo_runtime/01/retopology/__init__.py",
    "retopo_runtime/01/retopology/regions.py",
    "retopo_runtime/02/candidates/__init__.py",
    "retopo_runtime/02/quality/__init__.py",
    "retopo_runtime/03/lathe/__init__.py",
    "retopo_runtime/04/rt_workbench/__init__.py",
    "retopo_runtime/04/rt_workbench/contract.py",
    "retopo_runtime/04/rt_workbench/core.py",
    "retopo_runtime/04/rt_workbench/geometry.py",
    "retopo_runtime/04/worker.py",
    "retopo_runtime/04/rt_workbench/repatch.py",
    "retopo_runtime/04/rt_workbench/transitions.py",
    "retopo_runtime/04/rt_workbench/charts.py",
    "retopo_runtime/04/rt_workbench/fidelity.py",
    "retopo_runtime/04/rt_workbench/surface_fit.py",
)
MODULES = {
    "game": "__init__ charts condition design envelope glb host intake layers pair planar rails reduce",
    "regrid": "__init__ allocate bands construct distance domains evidence features intersect layout native paving profiles regions rim ruled saddle session source",
    "v2": "__init__ chords input stations",
    "v3": "__init__ atlas caps float_guard junction rulings stacks sweep tiers walls",
    "v4": "__init__ circuit cycles design extrusion frame level_bore levels pockets port_domains port_fit portals rad_fit rad_guard rad_strip radial rewrite",
    "v5": "__init__ arc5 cage cage_patch features reduce5 reduce5_bid reserve",
    "v6": "__init__ axial axis_events axis_hinges cage chart_energy chart_narrow chart_stars chart_strips gameplay motion plane_cut plane_graph planes precision rails runtime_envelope span taper unknown",
}


def code():
    root = Path(__file__).resolve().parents[4]
    files = [root / name for name in REQUIRED]
    workbench = Path(__file__).resolve().parents[1]
    for package, names in MODULES.items():
        files.extend(workbench / package / (name + ".py") for name in names.split())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}
