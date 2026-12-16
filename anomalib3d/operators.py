"""Physics-informed anomaly operators over sand3d. v0.2.

Design contract for every operator:
  input : a named part from a sand3d program's scene (+ typed parameters)
  output: (edited object, AnomalyRecord)  -- the record IS the label
  SINGLE-ANOMALY RULE: one operator call per sample; composition inside
  a call is fine (crater = dent + bump), two calls is two samples.

v0.2 surface operators implement GB/T 15757 surface imperfection types
using MPAS-style primitives (0D point / 1D path / 2D plane region /
3D field) mapped onto sand3d edits:
  dent      GB/T 4.1.10 窝陷    0D/2D   s3d.dent(points, r, depth)
  scratch   GB/T 4.1.2  擦痕    1D      V-profile tool cut along a path
  bump      GB/T 4.2.1  树瘤    0D      displace(amount, size, fade)
  corrode   GB/T 4.4.3  腐蚀    3D      displace(noise) field
  fracture  structural 断裂     2D      split at a section, freed piece settles
  remove / misalign / overtravel kept from v0.1 (record + rebuild params)

sand3d 1.7 signatures used (verified against docs/api.md):
  dent(ob, points, r, depth, *, coords="local")
  displace(ob, amount, size, noise='perlin', octaves=1, seed=0,
           direction='normal', fade=None, *, faces=None, coords='local', step=None)
  cut(ob, *tools);  split(ob, frame, keep='above')
  local(ob, x, y, z, rx=0, ry=0, rz=0) -> Frame
  extrude(name, profile, h=None, ..., on=None)
  transform(ob, x=0, y=0, z=0, ...);  pose(ob, value, joint=None)
"""
from __future__ import annotations

from typing import Optional, Sequence

import sand3d as s3d

from .records import AnomalyRecord

__all__ = ["remove", "misalign", "overtravel", "fracture", "cut",
           "dent", "scratch", "bump", "corrode"]


def _rec(part, category, operator, severity, intent, args,
         extent="local_surface"):
    return AnomalyRecord(
        part_name=part, category=category, operator=operator,
        severity=severity, extent=extent, physical_intent=intent,
        operator_args=args,
    )


def _finish(rec: AnomalyRecord, edited, status: str = "applied") -> tuple:
    rec.status = status
    errs = rec.validate()
    if errs:
        raise ValueError("invalid AnomalyRecord: " + "; ".join(errs))
    return edited, rec


# ---------------------------------------------------------------- structural

def remove(part: str, *, severity: float = 0.5, keep_socket: bool = True) -> tuple:
    """structural.remove: omit the named part at rebuild time.

    The actual geometry edit is a REBUILD PARAMETER (chair(without={part}))
    applied by the caller/compilation step; the operator returns the record
    and a params dict the orchestrator merges into the program call.
    """
    rec = _rec(part, "structural.remove", "remove", severity, "settle",
               {"keep_socket": keep_socket}, extent="whole_part")
    params = {"without": [part]}
    rec.operator_args["rebuild_params"] = params
    return _finish(rec, params)


def misalign(part: str, offset=(0.0, 0.0, 20.0), *, severity: float = 0.5) -> tuple:
    """structural.misalign: rigid displacement of a part; preserve intent.

    Returns the record + rebuild params (shifts route, so the part keeps
    its name and its placement is a parent-level transform).
    """
    rec = _rec(part, "structural.misalign", "misalign", severity, "preserve",
               {"offset_mm": list(offset)}, extent="whole_part")
    params = {"shifts": {part: list(offset)}}
    rec.operator_args["rebuild_params"] = params
    return _finish(rec, params)


def overtravel(joint_name: str, extra_deg: float = 25.0, *,
               severity: float = 0.5) -> tuple:
    """articulation.overtravel: joint value beyond its declared range.

    Record-only in v0.2 (pose application happens at export in the
    orchestrator; pose() itself would raise out-of-range, which is the
    anomaly point -- the URDF carries the violated state).
    """
    rec = _rec(joint_name, "articulation.overtravel", "overtravel", severity,
               "preserve", {"extra_deg": extra_deg}, extent="point")
    return _finish(rec, {"pose_override": (joint_name, extra_deg)})


def fracture(part: str, frac: float = 0.35, at: str = "weak_section",
             style: str = "brittle", *, severity: float = 0.5) -> tuple:
    """structural.fracture: split the part at a section; freed fragment settles.

    frac (0.2..0.8, clamped): cut location along the part --
      vertical parts (legs/panels/doors): cut height as a fraction of
        part height from the BOTTOM; higher cut = more severe
        (0.25 mild, 0.5 moderate, 0.75 severe)
      horizontal boards (seat/tabletop/shelf/plinth): fraction of the
        width the stump KEEPS; less kept = more severe.
    at: 'weak_section' (kept for record compat; zoo rebuilds by frac) or
        an explicit (x, y, z).
    style: brittle (flat cut) | splinter (zigzag) | tear (rough) --
    v0.2 cuts flat; style affects the cut profile in v0.3.
    Extent whole_part: one damage event; stump + freed piece share the mask.

    Returns rebuild params in the ZOO convention: {"fractures": {part: frac}}
    (build_variant reads exactly this key).
    """
    if frac is None:
        frac = 0.35
    frac = min(max(float(frac), 0.2), 0.8)
    rec = _rec(part, "structural.fracture", "fracture", severity, "settle",
               {"frac": frac, "at": at, "style": style}, extent="whole_part")
    # v0.4 design-space bridge: fracture maps onto the cut profile axes
    # (shape/anchor/extent), so downstream G6/severity-band checks read
    # one uniform schema; the PHYSICS stays the old stump/piece semantics
    rec.defect_profile = {"shape": "rect", "anchor": "edge",
                          "extent": frac, "aspect": 1.0,
                          "depth": "through", "seed": 0,
                          "legacy_frac": True}
    params = {"fractures": {part: frac}}
    rec.operator_args["rebuild_params"] = params
    return _finish(rec, params)


def cut(part: str, profile: Optional[dict] = None, *, severity: float = 0.5,
        **profile_fields) -> tuple:
    """structural.cut (v0.4, R2): arbitrary region / shape / depth defect.

    profile (or spread kwargs): shape rect|disc|ring|strip|irregular,
    anchor corner|edge|center|random, extent 0.02..0.60, aspect,
    depth through|partial, seed. The geometry work happens at REBUILD
    time (samples.zoo consumes {"cuts": {part: profile}}) -- the
    operator validates the profile, stamps it into the record, and
    returns the rebuild params. Damage area ratio is MEASURED by the
    physics layer (plan_cut conservation accounting) and read by G6.

    Old callers are untouched: cut is purely additive.
    """
    p = dict(profile or {})
    p.update(profile_fields)               # allow ops.cut(part, shape=...)
    # validate WITHOUT importing zoo here (operators must stay
    # import-light); zoo/loop does the real plan_cut at build time
    from samples._cuts import normalize_profile
    eff = normalize_profile(p)
    rec = _rec(part, "structural.cut", "cut", severity, "settle",
               dict(eff), extent="partial")
    rec.defect_profile = dict(eff)
    params = {"cuts": {part: dict(eff)}}
    rec.operator_args["rebuild_params"] = params
    return _finish(rec, params)


# ------------------------------------------------------------------ surface

def dent(part, at=(0.0, 0.0), r: float = 30.0, depth: float = 8.0,
         *, world: bool = False, severity: float = 0.5) -> tuple:
    """surface.recession.dent.4.1.10 (窝陷): press a hollow at a point.

    at: (x, y) in the part's local frame; r: hollow radius (mm);
    depth: press depth (mm) -> GB/T SIMd; keep SIM fields for the label.
    """
    pts = [(at[0], at[1], 0.0)]
    edited = s3d.dent(part, pts, r, depth,
                      coords="parent" if world else "local")
    name = getattr(part, "name", None) or str(part)
    rec = _rec(name, "surface.recession.dent.4.1.10", "dent", severity,
               "preserve",
               {"at": list(at), "r": r, "depth_mm": depth,
                "SIMd_mm": depth, "SIM_rad_mm": r},
               extent="local_surface")
    return _finish(rec, edited)


def scratch(part, path, width: float = 2.0, depth: float = 1.5,
            *, severity: float = 0.5) -> tuple:
    """surface.recession.scratch.4.1.2 (擦痕): thin groove along a 1D path.

    path: [(x, y), ...] on the part's face (local frame). v0.2 builds a
    thin V-profile tool per segment and cuts it out (1D MPAS primitive).
    depth -> GB/T SIMd; path length -> SIMa approximation.
    """
    name = getattr(part, "name", None) or str(part)
    tool_profile = s3d.poly([(0, 0), (width / 2, -depth), (width, 0)])
    tools = []
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        seg_len = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1.0)
        import math
        angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
        tools.append(s3d.extrude(
            f"scratch_tool_{name}", tool_profile, h=2,
            on=s3d.local(part, x=(x0 + x1) / 2, y=(y0 + y1) / 2, z=0,
                         rz=angle)))
    edited = s3d.cut(part, *tools)
    approx_len = sum(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                     for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]))
    rec = _rec(name, "surface.recession.scratch.4.1.2", "scratch", severity,
               "preserve",
               {"path": [list(p) for p in path], "width_mm": width,
                "SIMd_mm": depth, "SIMa_mm": round(approx_len, 1)},
               extent="line")
    return _finish(rec, edited)


def bump(part, at=(0.0, 0.0), r: float = 25.0, height: float = 6.0,
         *, seed: int = 7, severity: float = 0.5) -> tuple:
    """surface.raising.wart.4.2.1 (树瘤): localized raised lump.

    displace(amount=height, size=2r, fade) in the region around `at`.
    height -> GB/T SIMh.
    """
    name = getattr(part, "name", None) or str(part)
    edited = s3d.displace(part, amount=height, size=r * 2, seed=seed,
                          fade=(0, r * 2))
    rec = _rec(name, "surface.raising.wart.4.2.1", "bump", severity,
               "preserve",
               {"at": list(at), "r": r, "SIMh_mm": height, "seed": seed},
               extent="local_surface")
    return _finish(rec, edited)


def corrode(part, strength: float = 0.5, *, seed: int = 0,
            severity: float = None) -> tuple:
    """surface.area.corrosion.4.4.3 (腐蚀): 3D noise-field damage.

    3D MPAS primitive: perlin displace across the part, amplitude by
    strength; severity defaults to strength. Rusty material in v0.3.
    """
    name = getattr(part, "name", None) or str(part)
    sev = severity if severity is not None else strength
    amount = 4.0 * strength                  # mm max displacement
    edited = s3d.displace(part, amount=amount, size=12.0, octaves=3,
                          seed=seed)
    rec = _rec(name, "surface.area.corrosion.4.4.3", "corrode", sev,
               "preserve",
               {"strength": strength, "amount_mm": amount, "seed": seed,
                "SIMd_mm": amount},
               extent="partial")
    return _finish(rec, edited)
