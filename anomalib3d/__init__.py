"""anomalib3d: physics-informed, part-level 3D anomaly generation over sand3d.

Layers:
  records   -- AnomalyRecord / SampleManifest (generation-time labels)
  operators -- physics-informed anomaly operators (remove/misalign/detach/...)
  physics   -- MuJoCo settle + multi-layer physics report (v0.2)
"""
from .records import AnomalyRecord, SampleManifest, CATEGORIES, PHYSICAL_INTENTS

__version__ = "0.1.0"
__all__ = [
    "AnomalyRecord", "SampleManifest", "CATEGORIES", "PHYSICAL_INTENTS",
]
