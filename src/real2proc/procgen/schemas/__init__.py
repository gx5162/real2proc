"""Per-generator parameter schemas."""

from real2proc.procgen.schemas.cabinet import CABINET
from real2proc.procgen.schemas.drawer import DRAWER

SCHEMAS = {s.name: s for s in (CABINET, DRAWER)}
