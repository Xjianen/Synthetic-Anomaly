"""Anomaly records: generation-time labels for part-level 3D anomalies.

Every operator call returns an AnomalyRecord. Together the records form the
sample's label set -- no post-hoc geometric analysis needed.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


CATEGORIES = {
    "structural": ["fracture", "detach", "remove", "deform", "misalign"],
    "surface": ["scratch", "dent", "rust", "stain"],
    "articulation": ["overtravel", "axis_skew", "jam"],
    "material": ["color_shift", "texture_anomaly"],
    "physical_state": ["float", "tilt", "collapse"],
    "combined": ["multi"],
}

PHYSICAL_INTENTS = ("settle", "preserve", "repair")


@dataclass
class AnomalyRecord:
    """One anomaly injected into one sample. This IS the ground-truth label."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    # --- identity ---
    sample_id: str = ""                 # source sample name
    part_name: str = ""                 # sand3d part/group name (label anchor!)
    category: str = ""                  # e.g. "structural.remove"
    operator: str = ""                  # which operator produced this
    severity: float = 0.5               # 0..1 requested severity
    extent: str = "partial"             # point|line|local_surface|partial|whole_part|multi_part

    # --- physical intent ---
    physical_intent: str = "settle"     # settle|preserve|repair

    # --- operator args, kept for reproducibility ---
    operator_args: dict = field(default_factory=dict)

    # --- measured physics (filled by the physics stage, not the LLM) ---
    measured: dict = field(default_factory=dict)
    # typical keys: com_shift, penetration_mm, float_height_mm,
    #               tilt_deg, joint_overtravel_deg, kinetic_energy_final

    # --- status ---
    status: str = "pending"             # pending|applied|settled|passed|failed
    notes: str = ""

    def validate(self) -> list[str]:
        errs = []
        if not self.part_name:
            errs.append("part_name is required (it is the label anchor)")
        if "." not in self.category or self.category.split(".")[0] not in CATEGORIES:
            errs.append(f"bad category '{self.category}', expected '<family>.<type>'")
        if self.physical_intent not in PHYSICAL_INTENTS:
            errs.append(f"bad physical_intent '{self.physical_intent}'")
        if not (0.0 <= self.severity <= 1.0):
            errs.append("severity must be in [0,1]")
        return errs

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "AnomalyRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class SampleManifest:
    """Manifest for one generated anomaly sample (meshes + labels + physics)."""

    sample_id: str = ""
    source_program: str = ""            # path to the .py sand3d program
    edited_program: str = ""            # path to the edited .py program
    records: list = field(default_factory=list)   # list[AnomalyRecord]
    physics_report: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)  # glb/urdf/usda/render paths

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "sample_id": self.sample_id,
                "source_program": self.source_program,
                "edited_program": self.edited_program,
                "records": [asdict(r) if hasattr(r, "__dataclass_fields__") else r
                            for r in self.records],
                "physics_report": self.physics_report,
                "artifacts": self.artifacts,
            }, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "SampleManifest":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        m = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})  # type: ignore[attr-defined]
        m.records = [AnomalyRecord.from_dict(r) for r in d.get("records", [])]
        return m
