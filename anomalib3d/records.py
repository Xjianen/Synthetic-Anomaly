"""Anomaly records: generation-time labels for part-level 3D anomalies.

Every operator call returns an AnomalyRecord. SINGLE-ANOMALY RULE: one
sample carries exactly one record (one part x one L1 subtype x one
parameter set) -- enforced by SampleManifest.

Taxonomy: see docs/anomaly_taxonomy.md (GB/T 15757 x MPAS x physics).
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


# L1 damage modes. Codes anchor to GB/T 15757-2002 (eqv ISO 8785:1998)
# section numbers where applicable; structural/articulation are ours.
CATEGORIES = {
    # surface imperfections (GB/T 15757 section 4)
    "surface.recession": ["groove.4.1.1", "scratch.4.1.2", "crack.4.1.3",
                          "pore.4.1.4", "blowhole.4.1.5", "shrinkage.4.1.6",
                          "fissure.4.1.7", "wane.4.1.8",
                          "buckle_concave.4.1.9", "dent.4.1.10"],
    "surface.raising": ["wart.4.2.1", "blister.4.2.2", "buckle_convex.4.2.3",
                        "scale.4.2.4", "inclusion.4.2.5", "burr.4.2.6",
                        "flash.4.2.7", "deposits.4.2.8"],
    "surface.combined": ["crater.4.3.1", "lap.4.3.2", "scoring.4.3.3",
                         "chip_rest.4.3.4"],
    "surface.area": ["skidding.4.4.1", "erosion.4.4.2", "corrosion.4.4.3",
                     "pitting.4.4.4", "crazing.4.4.5", "spot.4.4.6",
                     "discoloration.4.4.7", "streak.4.4.8", "flaking.4.4.9"],
    # whole-part damage (ours)
    "structural": ["fracture", "remove", "misalign", "deform"],
    # joint-level damage (ours)
    "articulation": ["overtravel", "axis_skew", "jam"],
    # physics-measured states (labels only; produced by settle outcomes)
    "physical_state": ["float", "tilt", "collapse"],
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

    # --- v0.4 design-space profile (R2/R7): shape/anchor/extent/ ---
    # --- aspect/depth/seed as actually applied (post-clamp)      ---
    defect_profile: dict = field(default_factory=dict)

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
        # v0.4: defect_profile, when present, must carry the canonical
        # keys with in-range values (schema-level guard for the four
        # design axes; physics-level G6 checks the MEASURED ratio)
        if self.defect_profile:
            p = self.defect_profile
            for k in ("shape", "anchor", "extent", "aspect", "depth", "seed"):
                if k not in p:
                    errs.append(f"defect_profile missing key '{k}'")
                    break
            try:
                ex = float(p.get("extent", -1))
                if not (0.0 <= ex <= 1.0):
                    errs.append("defect_profile.extent must be in [0,1]")
            except (TypeError, ValueError):
                errs.append("defect_profile.extent must be numeric")
        return errs

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "AnomalyRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class SampleManifest:
    """Manifest for one generated anomaly sample (meshes + labels + physics).

    SINGLE-ANOMALY RULE: exactly one AnomalyRecord per sample. save() and
    validate() enforce it -- multi-anomaly outputs are rejected at the
    schema layer so the LLM loop can never silently produce them.
    """

    sample_id: str = ""
    source_program: str = ""            # path to the .py sand3d program
    edited_program: str = ""            # path to the edited .py program
    records: list = field(default_factory=list)   # list[AnomalyRecord], len==1
    physics_report: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)  # glb/urdf/usda/render paths

    MAX_RECORDS = 1

    def validate(self) -> list[str]:
        errs = []
        n = len(self.records)
        if n == 0:
            errs.append("single-anomaly rule: no record (expected exactly 1)")
        elif n > self.MAX_RECORDS:
            errs.append(f"single-anomaly rule violated: {n} records "
                        f"(max {self.MAX_RECORDS}); split into separate samples")
        return errs

    def save(self, path: str) -> None:
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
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
