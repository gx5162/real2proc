"""Infinigen static asset factories adapted for real2proc generators.

- ``BedFactory``: frame + mattress without bedding. Infinigen's version drapes a sheet
  with a cloth simulation: slow, and the shape is not a function of parameters.
"""

from __future__ import annotations

from infinigen.assets.objects.seating import bed, bedframe
from infinigen.core.util import blender as butil


class BedFactory(bed.BedFactory):
    """Bed frame + mattress (coiled / wrapped), the mattress parented to the frame."""

    def __init__(self, factory_seed, coarse=False):
        # skip bed.BedFactory.__init__: its draws (sheet type, folded, cover) pick bedding
        bedframe.BedFrameFactory.__init__(self, factory_seed, coarse)

    def create_asset(self, i, **params):
        frame = bedframe.BedFrameFactory.create_asset(self, i=i, **params)
        mattress = self.make_mattress(i)
        mattress.parent = frame
        butil.select_none()
        return frame
