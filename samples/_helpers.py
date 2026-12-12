"""Fracture helpers: rebuild a part as two fragments with the right
weld/free semantics per fragment.

A flat (brittle) fracture at fraction `frac` of the part's extent. No
s3d.split: rebuilding two explicit solids is deterministic, needs no
boolean solver semantics, and gives each fragment an exact name.

NAMING = PHYSICS (what physics.py does with each name):
  <name>        the fragment that stays WELDED in the assembly
                (physics: part of the single rigid body)
  <name>_stump  the base fragment, cut loose -> FREE body in MuJoCo
  <name>_piece  a cut-loose chunk of a board -> FREE body in MuJoCo
  (physics.py frees every body whose name ends in _stump or _piece)

VERTICAL parts (legs, side panels, doors, body walls): the part is
attached to the rest of the object at its TOP (seat joint, shelf welds,
hinges). Real fracture keeps that joint: the UPPER fragment stays
attached (welded, keeps the clean name), the LOWER fragment is the
loose stump. Consequence: the object's corner loses ground support and
DROPS by (1-frac)*... no -- by frac*h... see below; the drop distance
is measurable as tilt/CoM shift. frac = cut height as a fraction of h
from the BOTTOM:

    cut low  (frac ~0.25, mild)  -> tiny stump falls out; the welded
                                    fragment still nearly reaches the
                                    floor: corner drops little
    cut high (frac ~0.75, severe)-> only a stub remains attached:
                                    corner drops almost the full height

HORIZONTAL boards (seats, tabletops, shelves, plinths): the board rests
on / is joined to supports along its length. The stump side (lower-X)
keeps the name and the welds; the higher-X chunk becomes <name>_piece
and falls. frac = the fraction of the width the stump KEEPS:

    frac ~0.75 (mild)   -> small corner chunk falls
    frac ~0.25 (severe) -> most of the board falls

Labels: the manifest records the CLEAN part name; the GLB contains the
fragment pair (e.g. left_back_leg + left_back_leg_stump). The part-level
damage mask = union of the fragments. Generation code should log both
names in operator_args.fragments.

All coordinates are world-frame mm, ground at z=0. sand3d primitives
have their origin at the BOTTOM centre, so a part spanning z0..z0+h is
placed with at(..., z=z0).
"""
import sand3d as s3d

STUMP_SUFFIX = "_stump"
PIECE_SUFFIX = "_piece"


def _clamp(frac: float) -> float:
    return min(max(frac, 0.2), 0.8)


def vertical_fracture_cyl(name, d, h, frac, x, y, z0):
    """Vertical cylinder (a leg) spanning z0..z0+h, cut at z0+frac*h.

    Returns (stump, upper):
      stump  z0 .. z_cut      -> FREE body  (name_stump)
      upper  z_cut .. z0+h    -> WELDED     (keeps `name`)
    """
    frac = _clamp(frac)
    z_cut = z0 + frac * h
    stump = s3d.at(s3d.cylinder(name + STUMP_SUFFIX, d=d, h=frac * h),
                   x=x, y=y, z=z0)
    upper = s3d.at(s3d.cylinder(name, d=d, h=h - frac * h),
                   x=x, y=y, z=z_cut)
    return stump, upper


def vertical_fracture_box(name, w, d, h, frac, x, y, z0):
    """Vertical box (panel/wall/door) spanning z0..z0+h, cut at z0+frac*h.

    Same semantics as vertical_fracture_cyl: upper keeps the name and
    the top joint; base fragment is cut loose.
    """
    frac = _clamp(frac)
    z_cut = z0 + frac * h
    stump = s3d.at(s3d.box(name + STUMP_SUFFIX, w=w, d=d, h=frac * h),
                   x=x, y=y, z=z0)
    upper = s3d.at(s3d.box(name, w=w, d=d, h=h - frac * h),
                   x=x, y=y, z=z_cut)
    return stump, upper


def horizontal_fracture_box(name, w, d, h, frac, z, y=0, x0=None):
    """Horizontal board (w x d footprint, thickness h) with its bottom
    at height z, cut by a vertical plane at fraction `frac` along X.

    x0=None means centred (spans -w/2..w/2). Returns (stump, piece):
    stump keeps the lower-X side AND the clean name (stays welded --
    it usually still has a leg under it); the higher-X side becomes
    <name>_piece, a FREE body that falls.
    """
    frac = _clamp(frac)
    x0 = -(w / 2) if x0 is None else x0
    x_cut = x0 + frac * w
    stump = s3d.at(s3d.box(name, w=max(frac * w, 1), d=d, h=h),
                   x=(x0 + x_cut) / 2, y=y, z=z)
    piece = s3d.at(s3d.box(name + PIECE_SUFFIX, w=max(w - frac * w, 1),
                           d=d, h=h),
                   x=(x_cut + x0 + w) / 2, y=y, z=z)
    return stump, piece
