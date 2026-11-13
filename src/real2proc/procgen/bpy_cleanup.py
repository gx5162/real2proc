"""Remove Blender datablocks left behind by Infinigen builds and exports."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def cleanup_new_datablocks(keep=()):
    """Remove the objects (except ``keep``), then orphaned meshes / images, created
    inside the block.

    Infinigen's exporters split the asset into per-part objects and bake textures, and
    some factories (e.g. doors) leave helper objects behind; repeated builds otherwise
    accumulate data and slow down.
    """
    import bpy

    objects, meshes, images = set(bpy.data.objects), set(bpy.data.meshes), set(bpy.data.images)
    try:
        yield
    finally:
        keep_ids = {id(o) for o in keep}
        for o in [o for o in bpy.data.objects if o not in objects]:
            if id(o) not in keep_ids:
                bpy.data.objects.remove(o, do_unlink=True)
        for m in [m for m in bpy.data.meshes if m not in meshes and m.users == 0]:
            bpy.data.meshes.remove(m)
        for i in [i for i in bpy.data.images if i not in images and i.users == 0]:
            bpy.data.images.remove(i)
