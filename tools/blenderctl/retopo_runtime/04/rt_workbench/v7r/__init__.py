"""Explicit registration in an isolated host."""
def register():
    import bpy
    from . import ui,sync
    registered=[]
    try:
        for item in ui.classes:
            if not item.is_registered:
                bpy.utils.register_class(item)
                registered.append(item)
        if sync.watch not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(sync.watch)
    except Exception:
        for item in reversed(registered):bpy.utils.unregister_class(item)
        raise

def unregister():
    import bpy
    from . import ui,sync
    if sync.watch in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(sync.watch)
    for item in reversed(ui.classes):
        if item.is_registered:bpy.utils.unregister_class(item)
