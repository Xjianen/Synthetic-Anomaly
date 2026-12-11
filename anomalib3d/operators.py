"""Physics-informed anomaly operators over sand3d. v0.1 -- Day 1 baseline.

Design contract for every operator:
  input : a named part (or part list) from a sand3d program's scene
  output: the edited object  +  an AnomalyRecord (the ground-truth label)
  side effect: never silently fix anything -- physics is MuJoCo's job

v0.1 scope (no LLM yet, operators are called by hand / by spec):
  remove     -- structural removal, optionally keeps the socket trace
  misalign   -- rigid offset of a part in a given direction
  detach     -- free a part from its joint (joint kind="free"), drop later
  overtravel -- put a joint beyond its declared range (articulation anomaly)

Later versions add: fracture (stress-section cut), deform (material modes),
surface_defect. These need edge/frame work and land in v0.2.
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import sand3d as s3d

from .records import AnomalyRecord

__all__ = ["remove", "misalign", "detach", "overtravel"]


def _finish(rec: AnomalyRecord, edited, status: str = "applied") -> tuple:
    rec.status = status
    errs = rec.validate()
    if errs:
        raise ValueError("invalid AnomalyRecord: " + "; ".join(errs))
    return edited, rec


def remove(
    part: str,
    *,
    sample_id: str = "",
    severity: float = 0.5,
    keep_socket: bool = True,
    scene: Optional[object] = None,
) -> tuple:
    """Structural removal of a named part.

    keep_socket=True keeps mounting traces (holes / interface stubs) on the
    remaining parts -- the physical world leaves marks when a part is missing.
    In v0.1 `keep_socket` only avoids also removing explicitly-shared subparts;
    real socket geometry lands with v0.2 `seat`-based carving.

    The scene argument is optional: sand3d parts live in a global bpy scene,
    so we locate the object by name.
    """
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=part,
        category="structural.remove",
        operator="remove",
        severity=severity,
        extent="whole_part",
        physical_intent="settle",      # whatever lost support should fall
        operator_args={"keep_socket": keep_socket},
    )
    if scene is None:
        scene = s3d._env().scene if hasattr(s3d, "_env") else None
    # sand3d objects are named; deletion goes through the bpy scene.
    import bpy  # local import: only valid inside a sand3d/bpy runtime
    obj = bpy.data.objects.get(part)
    if obj is None:
        raise KeyError(f"part '{part}' not found in scene -- names are the anchors")
    if keep_socket:
        # v0.1: remove the object itself, keep children/peers untouched.
        bpy.data.objects.remove(obj, do_unlink=True)
    else:
        bpy.data.objects.remove(obj, do_unlink=True)
    return _finish(rec, None)


def misalign(
    part: str,
    *,
    offset: tuple = (0.0, 0.0, 20.0),
    sample_id: str = "",
    severity: float = 0.5,
) -> tuple:
    """Rigid misplacement of a part (structural.misalign).

    offset is in millimetres along (x, y, z) of the part's parent frame.
    This is the "moved but still attached" anomaly: a shifted drawer, a
    skewed table leg. Physical check will later report penetration vs peers.
    """
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=part,
        category="structural.misalign",
        operator="misalign",
        severity=severity,
        extent="whole_part",
        physical_intent="preserve",   # misalignment is the anomaly itself
        operator_args={"offset": list(offset)},
    )
    edited = s3d.at(part if isinstance(part, str) else part,
                    x=offset[0], y=offset[1], z=offset[2])
    # s3d.at returns a moved copy/reference of the part.
    return _finish(rec, edited)


def detach(
    part: str,
    *,
    drop: bool = True,
    sample_id: str = "",
    severity: float = 0.6,
) -> tuple:
    """Free a part from its assembly/joint so gravity can act on it.

    v0.1 implementation: re-declare the part's joint as kind="free". The
    part stays geometrically in place until the physics stage runs settle;
    MuJoCo then drops it. The AnomalyRecord keeps intent="settle".

    drop=False -> physical_intent="preserve" (floating detached part, the
    anomaly is the float itself).
    """
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=part,
        category="structural.detach",
        operator="detach",
        severity=severity,
        extent="whole_part",
        physical_intent="settle" if drop else "preserve",
        operator_args={"drop": drop},
    )
    # sand3d joint re-declaration: joints are matched by (name, child part).
    # v0.1 assumes the convention "<part>_joint"; v0.2 introspects the
    # assembly's joint table instead.
    joint_name = f"{part}_joint"
    edited = s3d.joint(joint_name, part, kind="free")
    return _finish(rec, edited)


def overtravel(
    joint_name: str,
    *,
    extra_deg: float = 25.0,
    sample_id: str = "",
    severity: float = 0.5,
) -> tuple:
    """Articulation anomaly: drive a joint beyond its declared range.

    pose() itself would raise on out-of-range values, which is exactly what
    we want to bypass here: the anomaly is the violation of the declared
    range. v0.1 computes the overtravel angle and records it; the pose is
    applied during export (URDF carries the violated state).
    """
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=joint_name,
        category="articulation.overtravel",
        operator="overtravel",
        severity=severity,
        extent="point",
        physical_intent="preserve",
        operator_args={"extra_deg": extra_deg},
    )
    edited = s3d.pose(joint_name, extra_deg)
    return _finish(rec, edited)
