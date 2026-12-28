"""Find the retopology runtime when this skill is installed separately."""
import os
from pathlib import Path


def repository_root():
    configured = os.environ.get("RETOPO_ROOT")
    root = Path(configured).expanduser() if configured else Path(__file__).resolve().parent / "../../.."
    root = root.resolve()
    if not ((root / "blenderctl.ps1").is_file() and
            (root / "tools/blenderctl/retopo_runtime").is_dir()):
        raise RuntimeError("Set RETOPO_ROOT to the blender-retopology-workflow repository root")
    return root


ROOT = repository_root()
KIT = ROOT / "tools/blenderctl/retopo_runtime"
