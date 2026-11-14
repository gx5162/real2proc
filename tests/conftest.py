import sys

import pytest


@pytest.fixture(autouse=True)
def _clean_blender():
    """Remove the objects a test leaves in Blender, then orphaned data (materials, node
    groups, meshes). Native builds leave helper objects and materials behind; left to
    accumulate, every later build in the session gets slower (5x by the end of a full
    run)."""
    bpy = sys.modules.get("bpy")
    before = set(bpy.data.objects) if bpy else None
    yield
    bpy = sys.modules.get("bpy")
    if bpy is None:
        return
    for o in [o for o in bpy.data.objects if before is None or o not in before]:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
