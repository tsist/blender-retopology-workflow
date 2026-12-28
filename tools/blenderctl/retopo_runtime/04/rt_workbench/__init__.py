"""Retopology research workbench. Load from 04, using adjacent 01..03 modules."""
from .contract import VERSION

bl_info={'name':'重拓扑工作台','author':'tsist','version':(0,4,0),
         'blender':(5,3,0),'location':'3D View > Sidebar > 重拓扑','category':'Mesh'}

def register():
    from . import panel
    panel.register()

def unregister():
    from . import panel
    panel.unregister()
