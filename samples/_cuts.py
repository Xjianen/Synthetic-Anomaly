"""Analytic convex-block cutting (v0.4 core: R2 + R3).

No CSG, no trimesh booleans, no external meshes: every cut rebuilds a
BOX part as a set of convex boxes ("fragments") that are all WELDED
(names keep the `<part>__fNN` family; never `_stump`/`_piece`, so
physics.settle welds them through the contact graph).

Two faces, one thickness axis (matches zoo placement, world-frame mm):

  horizontal board (tabletop/seat/shelf/mattress/...):
      face U = x (w), face V = y (d), through-thickness T = h (z up)
  vertical panel (door/side panel/body/headboard/...):
      face U = x (w), face V = z (h), through-thickness T = d (y)

Defect region on the (U, V) face per profile:
  shape   rect | disc | ring | strip | irregular
  anchor  corner | edge | center | random
  extent  0.02..0.60  = defect area / part face area (clamped)
  aspect  length/width ratio of the defect footprint (clamped 0.25..8)
  depth   through (hole) | partial (half-thickness weakening)
  seed    deterministic RNG for anchor corner choice / irregular edges

VOLUME CONSERVATION (R3, asserted): kept-fragment volume + removed
volume == original part volume, error < 1%. The accounting is exact for
the analytic decomposition (rect/strip) and exact per-cell for the
grid decomposition (disc/ring/irregular).

damage_area_ratio := removed_volume / part_volume  (volume basis).
For `through` cuts this equals the face-area ratio (== extent);
for `partial` cuts it is ~half the face-area ratio. G6 checks the
declared severity band against THIS measured value.

Same seed -> byte-identical block list (no bare random anywhere).
"""
from __future__ import annotations

import math
import random

__all__ = ["normalize_profile", "plan_cut", "validate_blocks",
           "SEVERITY_BANDS", "bands_of_ratio", "EXTENT_MIN", "EXTENT_MAX",
           "SHAPES", "ANCHORS", "DEPTHS"]

EXTENT_MIN, EXTENT_MAX = 0.02, 0.60
ASPECT_MIN, ASPECT_MAX = 0.25, 8.0
SHAPES = ("rect", "disc", "ring", "strip", "irregular")
ANCHORS = ("corner", "edge", "center", "random")
DEPTHS = ("through", "partial")

# severity bands on damage_area_ratio (design-axis B, task spec 3.B)
SEVERITY_BANDS = {"mild": (0.0, 0.10),
                  "moderate": (0.05, 0.30),
                  "severe": (0.15, 0.60)}

# disc/ring/irregular use a grid decomposition; N cells along the
# longer face axis (>=6 along the other after aspect scaling)
GRID_N = 12
OCT = math.sqrt(2.0)          # octagon norm scaling
OCT_AREA = 2.0 * OCT          # regular octagon area for r=1: 2*sqrt(2)


def normalize_profile(profile: dict) -> dict:
    """Clamp + default a cut profile into the canonical dict.

    Out-of-range values are CLAMPED (not rejected) -- the loop feeds
    the clamped params to the repetition guard so the LLM cannot
    "retry" the same clamped call under a different raw value.
    """
    p = dict(profile or {})
    shape = str(p.get("shape", "rect")).lower()
    if shape not in SHAPES:
        shape = "rect"                    # safe degrade, noted by caller
    anchor = str(p.get("anchor", "corner")).lower()
    if anchor not in ANCHORS:
        anchor = "corner"
    try:
        extent = float(p.get("extent", 0.08))
    except (TypeError, ValueError):
        extent = 0.08
    extent = min(max(extent, EXTENT_MIN), EXTENT_MAX)
    try:
        aspect = float(p.get("aspect", 1.0))
    except (TypeError, ValueError):
        aspect = 1.0
    aspect = min(max(aspect, ASPECT_MIN), ASPECT_MAX)
    depth = str(p.get("depth", "through")).lower()
    if depth not in DEPTHS:
        depth = "through"
    try:
        seed = int(p.get("seed", 0))
    except (TypeError, ValueError):
        seed = 0
    return {"shape": shape, "anchor": anchor, "extent": extent,
            "aspect": aspect, "depth": depth, "seed": seed}


def bands_of_ratio(ratio) -> list:
    """Severity bands whose [lo, hi] contains the measured ratio."""
    try:
        r = float(ratio)
    except (TypeError, ValueError):
        return []
    return [b for b, (lo, hi) in SEVERITY_BANDS.items()
            if lo <= r <= hi]


# ------------------------------------------------------------------
# defect region planning on the (U, V) face
# returns (kept_rects, removed_rects, note)
#   rects: [u0, v0, u1, v1] in face-local mm (0..FU, 0..FV)
# ------------------------------------------------------------------

def _hole_rects(u0, v0, u1, v1, FU, FV):
    """Decompose face-minus-rect into <= 4 convex rects (ring shape).

    Works for every rect placement: corner (2 blocks), edge (1-2),
    center / random (4). Exact, no grid.
    """
    kept = []
    if v0 > 1e-9:
        kept.append([0.0, 0.0, FU, v0])                 # below strip
    if v1 < FV - 1e-9:
        kept.append([0.0, v1, FU, FV])                 # above strip
    if u0 > 1e-9:
        kept.append([0.0, v0, u0, v1])                  # left of hole
    if u1 < FU - 1e-9:
        kept.append([u1, v0, FU, v1])                  # right of hole
    return kept


def _rect_region(p, FU, FV):
    """rect defect: corner notch / edge notch / center hole / random."""
    area = p["extent"] * FU * FV
    a = p["aspect"]
    aw = math.sqrt(area * a)                 # footprint U size
    ad = area / aw if aw > 0 else 0.0        # footprint V size
    aw = min(aw, FU * 0.95)
    ad = min(ad, FV * 0.95)
    anchor, rng = p["anchor"], random.Random(p["seed"])
    if anchor in ("corner", "random"):
        if anchor == "corner":
            cu = ("L" if (p["seed"] >> 0) & 1 else "R")
            cv = ("B" if (p["seed"] >> 1) & 1 else "T")
        else:
            # random: anywhere with a 5% margin from the face edges
            u0 = rng.uniform(0.05, 0.95) * (FU - aw)
            v0 = rng.uniform(0.05, 0.95) * (FV - ad)
            return _hole_rects(u0, v0, u0 + aw, v0 + ad, FU, FV), \
                [[u0, v0, u0 + aw, v0 + ad]], ""
        u0 = 0.0 if cu == "L" else FU - aw
        v0 = 0.0 if cv == "B" else FV - ad
        return (_hole_rects(u0, v0, u0 + aw, v0 + ad, FU, FV),
                [[u0, v0, u0 + aw, v0 + ad]], "")
    if anchor == "edge":
        # full-edge notch strip; depth so that strip area == target area
        side = p["seed"] % 4                # 0 L, 1 R, 2 B, 3 T
        if side in (0, 1):
            dep = min(area / FV, FU * 0.5)
            u0 = 0.0 if side == 0 else FU - dep
            hole = [[u0, 0.0, u0 + dep, FV]]
        else:
            dep = min(area / FU, FV * 0.5)
            v0 = 0.0 if side == 2 else FV - dep
            hole = [[0.0, v0, FU, v0 + dep]]
        return _hole_rects(hole[0][0], hole[0][1],
                           hole[0][2], hole[0][3], FU, FV), hole, \
            "edge strip ignores aspect (strip spans the full edge)"
    # center
    u0 = (FU - aw) / 2.0
    v0 = (FV - ad) / 2.0
    return (_hole_rects(u0, v0, u0 + aw, v0 + ad, FU, FV),
            [[u0, v0, u0 + aw, v0 + ad]], "")


def _strip_region(p, FU, FV):
    """strip defect: long narrow slit; spans the longer axis."""
    area = p["extent"] * FU * FV
    long_v = FV >= FU
    L = (FV if long_v else FU) * 0.95          # slit length
    a = max(p["aspect"], 1.5)                  # strips are elongated
    tw = min(math.sqrt(area / a) * 1.0, L / a)
    L = min(a * tw, L)
    tw = L / a
    rng = random.Random(p["seed"])
    if p["anchor"] == "edge":
        off = 0.0
    elif p["anchor"] in ("center", "random", "corner"):
        off = ((FV if long_v else FU) - tw) / 2.0
    else:
        off = 0.0
    if long_v:
        c = (FU - tw) / 2.0 if p["anchor"] != "random" \
            else rng.uniform(0.05, 0.95) * (FU - tw)
        v0 = (FV - L) / 2.0
        hole = [[c, v0, c + tw, v0 + L]]
    else:
        c = (FV - tw) / 2.0 if p["anchor"] != "random" \
            else rng.uniform(0.05, 0.95) * (FV - tw)
        u0 = (FU - L) / 2.0
        hole = [[u0, c, u0 + L, c + tw]]
    return (_hole_rects(hole[0][0], hole[0][1], hole[0][2], hole[0][3],
                        FU, FV), hole,
            "strip anchors: edge=flush notch, center=mid slit")


def _oct_dist(du, dv):
    """Regular-octagon norm (unit ball = regular octagon)."""
    return max(abs(du), abs(dv), (abs(du) + abs(dv)) / OCT)


def _grid_region(p, FU, FV):
    """disc / ring / irregular: grid decomposition with row+column
    merge. Exact per-cell volume accounting (kept cells + removed
    cells == face). Deterministic via random.Random(seed)."""
    rng = random.Random(p["seed"])
    n = GRID_N
    m = max(6, int(round(n * FV / FU)))
    du, dv = FU / n, FV / m

    # octagon radius so that octagon area ~= extent * face area
    if p["shape"] == "ring":
        r_in_factor = 0.55
        r_out = math.sqrt(p["extent"] * FU * FV
                          / (OCT_AREA * (1.0 - r_in_factor ** 2)))
        r_in = r_out * r_in_factor
    else:
        r_out = math.sqrt(p["extent"] * FU * FV / OCT_AREA)
        r_in = 0.0

    # defect centre
    anchor = p["anchor"]
    if anchor == "center":
        cu, cv = FU / 2.0, FV / 2.0
    elif anchor == "corner":
        k = p["seed"] % 4
        cu = r_out if k in (0, 3) else FU - r_out
        cv = r_out if k in (0, 1) else FV - r_out
    elif anchor == "edge":
        k = p["seed"] % 4
        cu = (r_out if k == 0 else FU - r_out) if k in (0, 1) else FU / 2.0
        cv = (r_out if k == 2 else FV - r_out) if k in (2, 3) else FV / 2.0
    else:                                            # random
        cu = rng.uniform(r_out, FU - r_out) if r_out < FU / 2 else FU / 2
        cv = rng.uniform(r_out, FV - r_out) if r_out < FV / 2 else FV / 2

    irregular = (p["shape"] == "irregular")
    thresh = {}
    removed = [[False] * m for _ in range(n)]
    n_removed = 0
    for i in range(n):
        for j in range(m):
            uu = (i + 0.5) * du
            vv = (j + 0.5) * dv
            r = _oct_dist(uu - cu, vv - cv)
            if irregular:
                # deterministic jagged edge: per-cell radius jitter
                key = (i // 2, j // 2)               # chunky teeth (2x2)
                if key not in thresh:
                    thresh[key] = 1.0 + 0.35 * rng.uniform(-1.0, 1.0)
                r = r / thresh[key]
            if (r_out * (1 - 1e-9) >= r >= r_in) and \
                    (uu > -1e-9 and vv > -1e-9 and uu < FU + 1e-9
                     and vv < FV + 1e-9):
                removed[i][j] = True
                n_removed += 1

    note = ""
    if n_removed == 0:
        # tiny extent: guarantee at least the centre cell is removed
        ci = min(int(cu / du), n - 1)
        cj = min(int(cv / dv), m - 1)
        removed[ci][cj] = True
        n_removed = 1
        note = ("extent below grid resolution; single-cell defect "
                "placed at defect centre")

    kept_rects = _merge_cells([[not removed[i][j] for j in range(m)]
                               for i in range(n)], du, dv)
    rem_rects = _merge_cells(removed, du, dv)
    return kept_rects, rem_rects, note


def _merge_cells(cell_bool, du, dv):
    """Grid -> minimal rects: greedy row run merge, then vertical
    merge of identical column spans. Deterministic."""
    n = len(cell_bool)
    m = len(cell_bool[0]) if n else 0
    rows = []
    for i in range(n):
        j = 0
        while j < m:
            if cell_bool[i][j]:
                j0 = j
                while j < m and cell_bool[i][j]:
                    j += 1
                rows.append([i * du, j0 * dv, (i + 1) * du, j * dv])
            else:
                j += 1
    used = [False] * len(rows)
    out = []
    for idx in range(len(rows)):
        if used[idx]:
            continue
        used[idx] = True
        u0, v0, u1, v1 = rows[idx]
        grown = True
        while grown:
            grown = False
            for k in range(len(rows)):
                if used[k]:
                    continue
                a = rows[k]
                if abs(a[0] - u0) < 1e-7 and abs(a[2] - u1) < 1e-7 \
                        and abs(a[1] - v1) < 1e-7:
                    v1 = a[3]
                    used[k] = True
                    grown = True
        out.append([u0, v0, u1, v1])
    return out


# ------------------------------------------------------------------
# block emission: face-local rects -> world-frame box specs
# ------------------------------------------------------------------

def _emit(blocks, name, rects, FU, FV, T, thick,
         x, y, z0, orient, counter):
    """rects on the face -> world-frame box blocks with thickness
    `thick` (mm). counter: [next fNN index]. Appends to blocks."""
    for (u0, v0, u1, v1) in rects:
        wu, hv = u1 - u0, v1 - v0
        if wu < 1e-6 or hv < 1e-6:
            continue
        nm = f"{name}__f{counter[0]:02d}"
        counter[0] += 1
        uc = (u0 + u1) / 2.0
        vc = (v0 + v1) / 2.0
        if orient == "horizontal":
            # U=x, V=y, T=z: slab sits at the BOTTOM of the thickness
            # (partial keeps the far half of the board thickness)
            blocks.append({"name": nm, "w": wu, "d": hv, "h": thick,
                           "x": x - FU / 2.0 + uc,
                           "y": y - FV / 2.0 + vc,
                           "z": z0})
        else:
            # U=x, V=z, T=y: slab sits at the BACK of the thickness
            blocks.append({"name": nm, "w": wu, "d": thick, "h": hv,
                           "x": x - FU / 2.0 + uc,
                           "y": y - T / 2.0 + thick / 2.0,
                           "z": z0 + v0})


def plan_cut(name, w, d, h, x, y, z0, orient, profile):
    """Plan the cut. Pure math (no sand3d import) so it is unit-testable
    offline. Returns (blocks, meta):

      blocks: [{"name","w","d","h","x","y","z"}] world-frame mm,
              z = BOTTOM height (s3d.at contract); all names <name>__fNN
      meta: {"fragments", "damage_area_ratio", "removed_volume_mm3",
             "part_volume_mm3", "profile_effective", "note",
             "conservation_error"}
    """
    p = normalize_profile(profile)
    if orient not in ("horizontal", "vertical"):
        raise ValueError(f"orient must be horizontal|vertical, got {orient!r}")
    if w <= 0 or d <= 0 or h <= 0:
        raise ValueError("cut part must have positive w/d/h")
    if orient == "horizontal":
        FU, FV, T = w, d, h
    else:
        FU, FV, T = w, h, d

    note = ""
    if p["shape"] in ("rect",):
        kept, rem, note = _rect_region(p, FU, FV)
    elif p["shape"] == "strip":
        kept, rem, note = _strip_region(p, FU, FV)
    else:                                     # disc / ring / irregular
        kept, rem, note = _grid_region(p, FU, FV)

    blocks, counter = [], [0]
    _emit(blocks, name, kept, FU, FV, T, T, x, y, z0, orient, counter)
    if p["depth"] == "partial" and rem:
        # the defect region keeps a half-thickness slab (weakened, not
        # pierced) -- still welded, same __fNN family
        _emit(blocks, name, rem, FU, FV, T, T / 2.0, x, y, z0,
              orient, counter)

    part_vol = FU * FV * T
    kept_area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in kept)
    rem_area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rem)
    face_area = FU * FV
    # R3 conservation check: kept + removed must tile the face exactly
    conservation_err = abs(kept_area + rem_area - face_area) / face_area
    if conservation_err > 0.01:
        raise ValueError(
            f"cut decomposition not volume-conserving: kept={kept_area:.1f} "
            f"+ removed={rem_area:.1f} != face={face_area:.1f} "
            f"(err {conservation_err:.3%})")
    removed_vol = rem_area * (T / 2.0 if p["depth"] == "partial" else T)

    meta = {
        "fragments": [b["name"] for b in blocks],
        "damage_area_ratio": removed_vol / part_vol,
        "removed_volume_mm3": removed_vol,
        "part_volume_mm3": part_vol,
        "profile_effective": p,
        "note": note,
        "conservation_error": conservation_err,
    }
    return blocks, meta


# ------------------------------------------------------------------
# custom-operator blocks (R6 sandbox output) validation
# ------------------------------------------------------------------

def validate_blocks(name, blocks, w, d, h, x, y, z0, orient):
    """Validate + normalize a CUSTOM operator's block list (pure data
    from the sandboxed LLM code). Enforces:

      * <= 48 blocks; plain numeric fields; positive sizes
      * each block intersects the original part bbox (no remote junk)
      * sizes <= 1.5x the original part (no giant shells)
      * names are ASSIGNED here (<name>__fNN) -- sandbox code never
        names fragments, so _stump/_piece can never appear
    Returns (blocks, meta) in the same shape as plan_cut.
    """
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise ValueError("custom operator must return a non-empty list "
                         "of block dicts")
    if len(blocks) > 48:
        raise ValueError(f"custom operator returned {len(blocks)} blocks "
                         f"(max 48)")
    if orient == "horizontal":
        FU, FV, T = w, d, h
    else:
        FU, FV, T = w, h, d
    part_vol = FU * FV * T
    out, vol = [], 0.0
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            raise ValueError(f"block {i} is not a dict")
        try:
            bw = float(b["w"])
            bd = float(b["d"])
            bh = float(b["h"])
            bx = float(b["x"])
            by = float(b["y"])
            bz = float(b["z"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"block {i} missing/invalid numeric field: "
                             f"{e}") from e
        if min(bw, bd, bh) <= 0:
            raise ValueError(f"block {i} has non-positive size")
        if max(bw, bd, bh) > 1.5 * max(FU, FV, T):
            raise ValueError(f"block {i} larger than 1.5x the part")
        # block bbox must intersect the part bbox (10mm tolerance)
        lo = (bx - bw / 2, by - bd / 2, bz)
        hi = (bx + bw / 2, by + bd / 2, bz + bh)
        plo = (x - FU / 2, y - FV / 2 if orient == "horizontal"
               else y - T / 2, z0 if orient == "horizontal" else z0)
        phi = (x + FU / 2, y + FV / 2 if orient == "horizontal"
               else y + T / 2, z0 + (T if orient == "horizontal" else FV))
        gap = max(max(plo[k] - hi[k], lo[k] - phi[k]) for k in range(3))
        if gap > 10.0:
            raise ValueError(f"block {i} lies >10mm outside the part "
                             f"bbox (floating junk)")
        vol += bw * bd * bh
        out.append({"name": f"{name}__f{i:02d}", "w": bw, "d": bd,
                    "h": bh, "x": bx, "y": by, "z": bz})
    meta = {
        "fragments": [b["name"] for b in out],
        "damage_area_ratio": max(0.0, 1.0 - vol / part_vol),
        "removed_volume_mm3": max(0.0, part_vol - vol),
        "part_volume_mm3": part_vol,
        "profile_effective": {"shape": "custom"},
        "note": "custom operator blocks (sandboxed)",
        "conservation_error": 0.0,
    }
    return out, meta
