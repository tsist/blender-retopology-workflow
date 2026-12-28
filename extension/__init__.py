# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point for both panels. The build script supplies the sibling packages."""

import bpy

from . import person_panel
from .rt_workbench import panel


def register():
    scene = bpy.types.Scene
    if (hasattr(scene, "rt04_ui") or hasattr(scene, "rt_person")
            or hasattr(bpy.types, "VIEW3D_PT_rt04_workbench") or hasattr(bpy.types, "RTPERSON_PT_panel")):
        raise RuntimeError("Another retopology session is active. Disable it before enabling this extension.")
    panel.register()
    try:
        person_panel.register()
    except Exception:
        panel.unregister()
        raise


def unregister():
    try:
        person_panel.unregister()
    finally:
        panel.unregister()
