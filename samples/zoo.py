"""Multi-category parameterized sample zoo (M2 stage 1: structural).

Ten furniture categories (v0.4: 5 -> 10), all built from named parts in
WORLD-frame mm (ground at z=0), sharing one placement convention so the
physics layer needs no per-category code:

  build(category, without=set(), shifts={}, fractures={}, cuts={})
    without   {part_name}            -> structural.remove
    fractures {name: frac}           -> structural.fracture (legacy
                                        stump/piece semantics)
    cuts      {name: profile dict}    -> v0.4 arbitrary region/shape
                                        defect: part rebuilt as welded
                                        convex blocks <part>__fNN
                                        (samples/_cuts.plan_cut)

Categories and parts (label vocabularies):
  chair   : seat, back_panel, left/right_front/back_leg
  table   : tabletop, left/right_front/back_leg
  stool   : seat, left/right_front/back_leg
  shelf   : side_panel_left/right, shelf_bottom/middle/top, back_board
  wardrobe: body_left/right, door_left/right, plinth
  bed     : frame_left/right (side rails), footboard, headboard,
            mattress
  desk    : desktop, left/right_panel_leg, back_panel
  cabinet : carcass_left/right, door_left/right, top_plate
  bench   : bench_top, left/right_leg
  nightstand: top, body_left/right, drawer_front, plinth
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sand3d as s3d

from samples._helpers import (vertical_fracture_cyl,  # noqa: F401
                              vertical_fracture_box,
                              horizontal_fracture_box)
from samples._cuts import plan_cut

CATALOG = ("chair", "table", "stool", "shelf", "wardrobe",
           "bed", "desk", "cabinet", "bench", "nightstand")

# ORIENT: which parts are horizontal boards (U=x, V=y, thickness=z)
# vs vertical panels (U=x, V=z, thickness=y). _cuts.plan_cut uses
# this to map defect profiles onto the right face.
ORIENT = {
    "chair": {"seat": "horizontal", "back_panel": "vertical"},
    "table": {"tabletop": "horizontal"},
    "stool": {"seat": "horizontal"},
    "shelf": {"shelf_bottom": "horizontal", "shelf_middle": "horizontal",
              "shelf_top": "horizontal", "back_board": "vertical",
              "side_panel_left": "vertical", "side_panel_right": "vertical"},
    "wardrobe": {"body_left": "vertical", "body_right": "vertical",
                 "door_left": "vertical", "door_right": "vertical",
                 "plinth": "horizontal"},
    "bed": {"mattress": "horizontal", "headboard": "vertical",
            "footboard": "vertical", "frame_left": "horizontal",
            "frame_right": "horizontal"},
    "desk": {"desktop": "horizontal", "back_panel": "vertical",
             "left_panel_leg": "vertical", "right_panel_leg": "vertical"},
    "cabinet": {"top_plate": "horizontal", "carcass_left": "vertical",
                "carcass_right": "vertical", "door_left": "vertical",
                "door_right": "vertical"},
    "bench": {"bench_top": "horizontal"},
    "nightstand": {"top": "horizontal", "body_left": "vertical",
                   "body_right": "vertical", "drawer_front": "vertical",
                   "plinth": "horizontal"},
}


# ------------------------------------------------------------------ chair

def chair(without=frozenset(), shifts=None, fractures=None, cuts=None):
    W, D, SEAT_T, LEG_D, LEG_H = 400, 380, 30, 40, 430
    BACK_H, BACK_T, RAKE = 450, 30, 8
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in cuts:
            legs += _cut_cyl(nm, LEG_D, LEG_H, x, y, 0, cuts[nm])
        elif nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "seat" not in without:
        if "seat" in cuts:
            children += _cut_box("seat", W, D, SEAT_T, 0, 0, LEG_H,
                                 "horizontal", cuts["seat"])
        elif "seat" in fractures:
            children += list(horizontal_fracture_box(
                "seat", W, D, SEAT_T, fractures["seat"], LEG_H))
        else:
            z = LEG_H + (shifts["seat"][2] if "seat" in shifts else 0)
            children.append(s3d.at(s3d.box("seat", w=W, d=D, h=SEAT_T),
                                   x=0, y=0, z=z))
    if "back_panel" not in without:
        if "back_panel" in cuts:
            # panel placed by s3d.at BOTTOM-centre; the cut emitter
            # works in the same convention (z0 = panel bottom)
            children += _cut_box("back_panel", W, BACK_H, BACK_T,
                                 0, -D / 2 + BACK_T, LEG_H + SEAT_T,
                                 "vertical", cuts["back_panel"])
        else:
            dx = dy = dz = 0.0
            if "back_panel" in shifts:
                dx, dy, dz = shifts["back_panel"]
            # s3d.at() places the box by its BOTTOM centre (verified by GLB
            # probe): z = the height of the panel's BOTTOM edge. Pre-fix the
            # z included +BACK_H/2 (center math) which floated the panel
            # 225 mm above the seat.
            children.append(s3d.at(
                s3d.box("back_panel", w=W, h=BACK_H, d=BACK_T),
                x=dx, y=-D / 2 + BACK_T + dy,
                z=LEG_H + SEAT_T + dz,
                rx=-RAKE))
    return s3d.assembly("chair", *children)


# ------------------------------------------------------------------ table

def table(without=frozenset(), shifts=None, fractures=None, cuts=None):
    W, D, TOP_T, LEG_D, LEG_H = 900, 600, 35, 50, 720
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in cuts:
            legs += _cut_cyl(nm, LEG_D, LEG_H, x, y, 0, cuts[nm])
        elif nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "tabletop" not in without:
        if "tabletop" in cuts:
            children += _cut_box("tabletop", W, D, TOP_T, 0, 0, LEG_H,
                                 "horizontal", cuts["tabletop"])
        elif "tabletop" in fractures:
            children += list(horizontal_fracture_box(
                "tabletop", W, D, TOP_T, fractures["tabletop"], LEG_H))
        else:
            children.append(s3d.at(s3d.box("tabletop", w=W, d=D, h=TOP_T),
                                   x=0, y=0, z=LEG_H))
    return s3d.assembly("table", *children)


# ------------------------------------------------------------------ stool

def stool(without=frozenset(), shifts=None, fractures=None, cuts=None):
    W, D, SEAT_T, LEG_D, LEG_H = 320, 320, 30, 35, 450
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in cuts:
            legs += _cut_cyl(nm, LEG_D, LEG_H, x, y, 0, cuts[nm])
        elif nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "seat" not in without:
        if "seat" in cuts:
            children += _cut_box("seat", W, D, SEAT_T, 0, 0, LEG_H,
                                 "horizontal", cuts["seat"])
        elif "seat" in fractures:
            children += list(horizontal_fracture_box(
                "seat", W, D, SEAT_T, fractures["seat"], LEG_H))
        else:
            z = LEG_H + (shifts["seat"][2] if "seat" in shifts else 0)
            children.append(s3d.at(s3d.box("seat", w=W, d=D, h=SEAT_T),
                                   x=0, y=0, z=z))
    return s3d.assembly("stool", *children)


# ------------------------------------------------------------------ shelf

def shelf(without=frozenset(), shifts=None, fractures=None, cuts=None):
    W, D, PANEL_T = 800, 300, 20          # side panels: W tall, D deep
    SHELF_T, HEIGHT = 18, 900
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}
    shelf_ys = {"shelf_bottom": 150, "shelf_middle": 450, "shelf_top": 850}

    children = []
    for side, sx in (("side_panel_left", -1), ("side_panel_right", 1)):
        if side in without:
            continue
        x = sx * (W / 2 - PANEL_T / 2)
        if side in shifts:
            x += shifts[side][0]
        if side in cuts:
            children += _cut_box(side, PANEL_T, D, HEIGHT, x, 0, 0,
                                 "vertical", cuts[side])
        elif side in fractures:
            children += list(vertical_fracture_box(
                side, PANEL_T, D, HEIGHT, fractures[side], x, 0, 0))
        else:
            children.append(s3d.at(s3d.box(side, w=PANEL_T, d=D, h=HEIGHT),
                                   x=x, y=0, z=0))

    for nm, z in shelf_ys.items():
        if nm in without:
            continue
        if nm in cuts:
            children += _cut_box(nm, W - 2 * PANEL_T, D, SHELF_T, 0, 0, z,
                                 "horizontal", cuts[nm])
        elif nm in fractures:
            children += list(horizontal_fracture_box(
                nm, W - 2 * PANEL_T, D, SHELF_T, fractures[nm], z))
        else:
            children.append(s3d.at(s3d.box(nm, w=W - 2 * PANEL_T, d=D,
                                           h=SHELF_T), x=0, y=0, z=z))

    if "back_board" not in without:
        if "back_board" in cuts:
            children += _cut_box("back_board", W, HEIGHT, 5,
                                 0, -D / 2 + 2.5, 0,
                                 "vertical", cuts["back_board"])
        else:
            children.append(s3d.at(s3d.box("back_board", w=W, d=5, h=HEIGHT),
                                   x=0, y=-D / 2 + 2.5, z=0))
    return s3d.assembly("shelf", *children)


# --------------------------------------------------------------- wardrobe

def wardrobe(without=frozenset(), shifts=None, fractures=None, cuts=None):
    W, D, H, T = 1000, 550, 1800, 25
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, x in (("body_left", -W / 2 + T / 2), ("body_right", W / 2 - T / 2)):
        if nm in without:
            continue
        dx = shifts[nm][0] if nm in shifts else 0
        if nm in cuts:
            children += _cut_box(nm, T, D, H, x + dx, 0, 0,
                                 "vertical", cuts[nm])
        elif nm in fractures:
            children += list(vertical_fracture_box(
                nm, T, D, H, fractures[nm], x + dx, 0, 0))
        else:
            children.append(s3d.at(s3d.box(nm, w=T, d=D, h=H),
                                   x=x + dx, y=0, z=0))

    for nm, sx in (("door_left", -1), ("door_right", 1)):
        if nm in without:
            continue
        dw = W / 2 - T / 2
        x = sx * (dw / 2 + T / 2) + (shifts[nm][0] if nm in shifts else 0)
        if nm in cuts:
            children += _cut_box(nm, dw, 20, H - 50, x, D / 2 - 10, 25,
                                 "vertical", cuts[nm])
        elif nm in fractures:
            children += list(vertical_fracture_box(
                nm, dw, 20, H - 50, fractures[nm], x, D / 2 - 10, 25))
        else:
            children.append(s3d.at(s3d.box(nm, w=dw, d=20, h=H - 50),
                                   x=x, y=D / 2 - 10, z=25))
    if "plinth" not in without:
        if "plinth" in cuts:
            children += _cut_box("plinth", W, D - 30, 50, 0, 0, 0,
                                 "horizontal", cuts["plinth"])
        else:
            children.append(s3d.at(s3d.box("plinth", w=W, d=D - 30, h=50),
                                   x=0, y=0, z=0))
    return s3d.assembly("wardrobe", *children)


# --------------------------------------------------------------------- bed
# v0.4 new categories: bed/desk/cabinet/bench/nightstand. Same build
# convention (world-frame mm, ground z=0, s3d.at bottom-centre).

def bed(without=frozenset(), shifts=None, fractures=None, cuts=None):
    """Single bed: two side rails (frame_left/right), headboard,
    footboard, mattress on top of the rails. 1950 x 900 footprint."""
    L, Wm, RAIL_W, RAIL_H = 1950, 900, 90, 90      # rails: long, low
    PANEL_T, HB_H = 25, 800
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, sy in (("frame_left", -1), ("frame_right", 1)):
        if nm in without:
            continue
        y = sy * (Wm / 2 - RAIL_W / 2)
        if nm in cuts:
            children += _cut_box(nm, L, RAIL_W, RAIL_H, 0, y, 0,
                                 "horizontal", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=L, d=RAIL_W, h=RAIL_H),
                                   x=0, y=y, z=0))

    for nm, sx in (("headboard", -1), ("footboard", 1)):
        if nm in without:
            continue
        x = sx * (L / 2 - PANEL_T / 2)
        h = HB_H if nm == "headboard" else 320
        if nm in cuts:
            children += _cut_box(nm, PANEL_T, Wm, h, x, 0, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=PANEL_T, d=Wm, h=h),
                                   x=x, y=0, z=0))

    if "mattress" not in without:
        if "mattress" in cuts:
            children += _cut_box("mattress", L - 2 * PANEL_T, Wm, 180,
                                 0, 0, RAIL_H, "horizontal", cuts["mattress"])
        else:
            children.append(s3d.at(s3d.box("mattress",
                                           w=L - 2 * PANEL_T, d=Wm, h=180),
                                   x=0, y=0, z=RAIL_H))
    return s3d.assembly("bed", *children)


def desk(without=frozenset(), shifts=None, fractures=None, cuts=None):
    """Writing desk: desktop, two side panel-legs, back panel."""
    W, D, TOP_T, P_W = 1200, 550, 30, 30
    P_H, BACK_T, BACK_H = 720, 20, 300
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, sx in (("left_panel_leg", -1), ("right_panel_leg", 1)):
        if nm in without:
            continue
        x = sx * (W / 2 - P_W / 2)
        if nm in cuts:
            children += _cut_box(nm, P_W, D, P_H, x, 0, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=P_W, d=D, h=P_H),
                                   x=x, y=0, z=0))

    if "back_panel" not in without:
        if "back_panel" in cuts:
            children += _cut_box("back_panel", W - 2 * P_W, BACK_T, BACK_H,
                                 0, -D / 2 + BACK_T, P_H - BACK_H,
                                 "vertical", cuts["back_panel"])
        else:
            children.append(s3d.at(s3d.box("back_panel",
                                           w=W - 2 * P_W, d=BACK_T, h=BACK_H),
                                   x=0, y=-D / 2 + BACK_T, z=P_H - BACK_H))

    if "desktop" not in without:
        if "desktop" in cuts:
            children += _cut_box("desktop", W, D, TOP_T, 0, 0, P_H,
                                 "horizontal", cuts["desktop"])
        else:
            children.append(s3d.at(s3d.box("desktop", w=W, d=D, h=TOP_T),
                                   x=0, y=0, z=P_H))
    return s3d.assembly("desk", *children)


def cabinet(without=frozenset(), shifts=None, fractures=None, cuts=None):
    """Sideboard cabinet: two carcass sides, top plate, two doors."""
    W, D, H, T = 900, 420, 700, 20
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, sx in (("carcass_left", -1), ("carcass_right", 1)):
        if nm in without:
            continue
        x = sx * (W / 2 - T / 2)
        if nm in cuts:
            children += _cut_box(nm, T, D, H, x, 0, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=T, d=D, h=H),
                                   x=x, y=0, z=0))

    for nm, sx in (("door_left", -1), ("door_right", 1)):
        if nm in without:
            continue
        dw = W / 2 - T / 2
        x = sx * (dw / 2 + T / 2)
        if nm in cuts:
            children += _cut_box(nm, dw, 18, H - 20, x, D / 2 - 9, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=dw, d=18, h=H - 20),
                                   x=x, y=D / 2 - 9, z=0))

    if "top_plate" not in without:
        if "top_plate" in cuts:
            children += _cut_box("top_plate", W, D, T, 0, 0, H,
                                 "horizontal", cuts["top_plate"])
        else:
            children.append(s3d.at(s3d.box("top_plate", w=W, d=D, h=T),
                                   x=0, y=0, z=H))
    return s3d.assembly("cabinet", *children)


def bench(without=frozenset(), shifts=None, fractures=None, cuts=None):
    """Bench: long top slab on two board legs (sawhorse style)."""
    W, TOP_T = 1400, 40
    LEG_W, LEG_H = 60, 450
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, sx in (("left_leg", -1), ("right_leg", 1)):
        if nm in without:
            continue
        x = sx * (W / 2 - LEG_W - 40)
        if nm in cuts:
            children += _cut_box(nm, LEG_W, 300, LEG_H, x, 0, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=LEG_W, d=300, h=LEG_H),
                                   x=x, y=0, z=0))

    if "bench_top" not in without:
        if "bench_top" in cuts:
            children += _cut_box("bench_top", W, 300, TOP_T, 0, 0, LEG_H,
                                 "horizontal", cuts["bench_top"])
        else:
            children.append(s3d.at(s3d.box("bench_top", w=W, d=300,
                                           h=TOP_T),
                                   x=0, y=0, z=LEG_H))
    return s3d.assembly("bench", *children)


def nightstand(without=frozenset(), shifts=None, fractures=None, cuts=None):
    """Nightstand: two sides, top, drawer front, plinth."""
    W, D, H, T = 450, 380, 550, 18
    shifts, fractures = shifts or {}, fractures or {}
    cuts = cuts or {}

    children = []
    for nm, sx in (("body_left", -1), ("body_right", 1)):
        if nm in without:
            continue
        x = sx * (W / 2 - T / 2)
        if nm in cuts:
            children += _cut_box(nm, T, D, H, x, 0, 0,
                                 "vertical", cuts[nm])
        else:
            children.append(s3d.at(s3d.box(nm, w=T, d=D, h=H),
                                   x=x, y=0, z=0))

    if "drawer_front" not in without:
        if "drawer_front" in cuts:
            children += _cut_box("drawer_front", W - 2 * T, 16, 180,
                                 0, D / 2 - 8, H - 220,
                                 "vertical", cuts["drawer_front"])
        else:
            children.append(s3d.at(s3d.box("drawer_front",
                                           w=W - 2 * T, d=16, h=180),
                                   x=0, y=D / 2 - 8, z=H - 220))

    if "top" not in without:
        if "top" in cuts:
            children += _cut_box("top", W, D, T, 0, 0, H,
                                 "horizontal", cuts["top"])
        else:
            children.append(s3d.at(s3d.box("top", w=W, d=D, h=T),
                                   x=0, y=0, z=H))
    if "plinth" not in without:
        if "plinth" in cuts:
            children += _cut_box("plinth", W - 2 * T, D - 40, 40,
                                 0, 0, 0, "horizontal", cuts["plinth"])
        else:
            children.append(s3d.at(s3d.box("plinth", w=W - 2 * T, d=D - 40,
                                           h=40), x=0, y=0, z=0))
    return s3d.assembly("nightstand", *children)


# ------------------------------------------------------------- cut support

def _cut_box(name, w, d, h, x, y, z0, orient, profile):
    """Rebuild a box part as welded convex blocks per the cut profile.

    All blocks carry <name>__fNN names (never _stump/_piece), so
    physics.settle welds them into the main body through the contact
    graph; the defect is a material-loss region, not a free fragment.
    Raises on non-conserving decomposition (plan_cut asserts <1%).
    """
    blocks, meta = plan_cut(name, w, d, h, x, y, z0, orient, profile)
    if meta["conservation_error"] >= 0.01:
        raise ValueError(f"cut on {name} not volume-conserving")
    out = []
    for b in blocks:
        out.append(s3d.at(s3d.box(b["name"], w=b["w"], d=b["d"], h=b["h"]),
                           x=b["x"], y=b["y"], z=b["z"]))
    # stash the measured ratio for the loop/G6 (module-level side
    # channel read right after the build -- see CUT_META)
    CUT_META[name] = meta
    return out


def _cut_cyl(name, d, h, x, y, z0, profile):
    """Cylindrical part (a leg): approximate with the inscribed square
    column for cut planning, then emit box blocks (w=d=sqrt(2)/2*D).

    v0.4 keeps legs simple: they are small and rarely cut (region
    weight axis says legs are load-bearing -- cut ops on legs get
    rejected by G5 in most cases anyway). The inscribed-column
    approximation keeps the volume conservative and is honest in the
    record (note field).
    """
    s = d / 2.0 * 2 ** 0.5              # side of the inscribed square
    off = (d - s) / 2.0                 # centre is identical; boxes are
    blocks, meta = plan_cut(name, s, s, h, x, y, z0, "horizontal", profile)
    meta["note"] = (meta.get("note", "") +
                    " cylinder approximated by inscribed column").strip()
    out = []
    for b in blocks:
        out.append(s3d.at(s3d.box(b["name"], w=b["w"], d=b["d"], h=b["h"]),
                           x=b["x"], y=b["y"], z=b["z"]))
    CUT_META[name] = meta
    return out


# measured cut metadata of the LAST build (per part) -- the loop reads
# this right after build_variant to stamp damage_area_ratio into the
# record without re-planning. Cleared on each build_variant call via
# build_with_cuts().
CUT_META = {}


# ------------------------------------------------------------------
# PART_DIMS: geometric ground truth per (category, part), used by
# (a) the R6 sandbox ctx (custom ops need w/d/h/x/y/z/orient),
# (b) suggested_next repair candidates (load_bearing flag).
# MUST stay in sync with the builders above -- the server validation
# script cross-checks this table against the exported GLB bounds.
# load_bearing: True = the part directly carries the object's weight
# (legs, side/carcase panels, plinths); False = board/panel/door that
# can lose material without collapsing the object.
# ------------------------------------------------------------------
PART_DIMS = {
    "chair": {
        "seat":         dict(w=400, d=380, h=30, x=0, y=0, z=430,
                            orient="horizontal", load_bearing=True),
        "back_panel":   dict(w=400, d=30, h=450, x=0, y=-160, z=460,
                            orient="vertical", load_bearing=False),
        "left_front_leg":  dict(w=40, d=40, h=430, x=160, y=150, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_front_leg": dict(w=40, d=40, h=430, x=-160, y=150, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "left_back_leg":   dict(w=40, d=40, h=430, x=160, y=-150, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_back_leg":  dict(w=40, d=40, h=430, x=-160, y=-150, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
    },
    "table": {
        "tabletop":     dict(w=900, d=600, h=35, x=0, y=0, z=720,
                             orient="horizontal", load_bearing=False),
        "left_front_leg":  dict(w=50, d=50, h=720, x=400, y=250, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_front_leg": dict(w=50, d=50, h=720, x=-400, y=250, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "left_back_leg":   dict(w=50, d=50, h=720, x=400, y=-250, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_back_leg":  dict(w=50, d=50, h=720, x=-400, y=-250, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
    },
    "stool": {
        "seat":         dict(w=320, d=320, h=30, x=0, y=0, z=450,
                             orient="horizontal", load_bearing=True),
        "left_front_leg":  dict(w=35, d=35, h=450, x=125, y=125, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_front_leg": dict(w=35, d=35, h=450, x=-125, y=125, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "left_back_leg":   dict(w=35, d=35, h=450, x=125, y=-125, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
        "right_back_leg":  dict(w=35, d=35, h=450, x=-125, y=-125, z=0,
                                orient="horizontal", load_bearing=True,
                                cyl=True),
    },
    "shelf": {
        "side_panel_left":  dict(w=20, d=300, h=900, x=-390, y=0, z=0,
                                 orient="vertical", load_bearing=True),
        "side_panel_right": dict(w=20, d=300, h=900, x=390, y=0, z=0,
                                 orient="vertical", load_bearing=True),
        "shelf_bottom": dict(w=760, d=300, h=18, x=0, y=0, z=150,
                             orient="horizontal", load_bearing=False),
        "shelf_middle": dict(w=760, d=300, h=18, x=0, y=0, z=450,
                             orient="horizontal", load_bearing=False),
        "shelf_top":    dict(w=760, d=300, h=18, x=0, y=0, z=850,
                             orient="horizontal", load_bearing=False),
        "back_board":   dict(w=800, d=5, h=900, x=0, y=-147.5, z=0,
                             orient="vertical", load_bearing=False),
    },
    "wardrobe": {
        "body_left":  dict(w=25, d=550, h=1800, x=-487.5, y=0, z=0,
                           orient="vertical", load_bearing=True),
        "body_right": dict(w=25, d=550, h=1800, x=487.5, y=0, z=0,
                           orient="vertical", load_bearing=True),
        "door_left":  dict(w=475, d=20, h=1750, x=-126.25, y=265, z=25,
                           orient="vertical", load_bearing=False),
        "door_right": dict(w=475, d=20, h=1750, x=126.25, y=265, z=25,
                           orient="vertical", load_bearing=False),
        "plinth":     dict(w=1000, d=520, h=50, x=0, y=0, z=0,
                           orient="horizontal", load_bearing=True),
    },
    "bed": {
        "frame_left":  dict(w=1950, d=90, h=90, x=0, y=-405, z=0,
                            orient="horizontal", load_bearing=True),
        "frame_right": dict(w=1950, d=90, h=90, x=0, y=405, z=0,
                            orient="horizontal", load_bearing=True),
        "headboard": dict(w=25, d=900, h=800, x=-962.5, y=0, z=0,
                         orient="vertical", load_bearing=False),
        "footboard": dict(w=25, d=900, h=320, x=962.5, y=0, z=0,
                         orient="vertical", load_bearing=False),
        "mattress":  dict(w=1900, d=900, h=180, x=0, y=0, z=90,
                          orient="horizontal", load_bearing=False),
    },
    "desk": {
        "desktop": dict(w=1200, d=550, h=30, x=0, y=0, z=720,
                        orient="horizontal", load_bearing=False),
        "left_panel_leg":  dict(w=30, d=550, h=720, x=-585, y=0, z=0,
                                orient="vertical", load_bearing=True),
        "right_panel_leg": dict(w=30, d=550, h=720, x=585, y=0, z=0,
                                orient="vertical", load_bearing=True),
        "back_panel": dict(w=1140, d=20, h=300, x=0, y=-265, z=420,
                           orient="vertical", load_bearing=False),
    },
    "cabinet": {
        "carcass_left":  dict(w=20, d=420, h=700, x=-440, y=0, z=0,
                              orient="vertical", load_bearing=True),
        "carcass_right": dict(w=20, d=420, h=700, x=440, y=0, z=0,
                              orient="vertical", load_bearing=True),
        "door_left":  dict(w=440, d=18, h=680, x=-110, y=201, z=0,
                          orient="vertical", load_bearing=False),
        "door_right": dict(w=440, d=18, h=680, x=110, y=201, z=0,
                          orient="vertical", load_bearing=False),
        "top_plate": dict(w=900, d=420, h=20, x=0, y=0, z=700,
                          orient="horizontal", load_bearing=False),
    },
    "bench": {
        "bench_top": dict(w=1400, d=300, h=40, x=0, y=0, z=450,
                          orient="horizontal", load_bearing=False),
        "left_leg":  dict(w=60, d=300, h=450, x=-660, y=0, z=0,
                          orient="vertical", load_bearing=True),
        "right_leg": dict(w=60, d=300, h=450, x=660, y=0, z=0,
                          orient="vertical", load_bearing=True),
    },
    "nightstand": {
        "top": dict(w=450, d=380, h=18, x=0, y=0, z=550,
                    orient="horizontal", load_bearing=False),
        "body_left":  dict(w=18, d=380, h=550, x=-216, y=0, z=0,
                           orient="vertical", load_bearing=True),
        "body_right": dict(w=18, d=380, h=550, x=216, y=0, z=0,
                           orient="vertical", load_bearing=True),
        "drawer_front": dict(w=414, d=16, h=180, x=0, y=182, z=330,
                             orient="vertical", load_bearing=False),
        "plinth": dict(w=414, d=340, h=40, x=0, y=0, z=0,
                       orient="horizontal", load_bearing=True),
    },
}


def part_dims(category: str, part: str) -> dict:
    """Sandbox ctx + repair-hint source. Raises on unknown pairs."""
    try:
        return dict(PART_DIMS[category][part])
    except KeyError:
        raise ValueError(f"no PART_DIMS entry for {category}.{part}; "
                         f"known parts: {part_names(category)}") from None


def build_from_blocks(blocks) -> list:
    """Validated block specs -> s3d geometry (R6 custom ops).

    Blocks arrive pre-validated (names already <part>__fNN from
    _cuts.validate_blocks); this just emits boxes at world-frame mm.
    """
    out = []
    for b in blocks:
        out.append(s3d.at(s3d.box(b["name"], w=b["w"], d=b["d"], h=b["h"]),
                           x=b["x"], y=b["y"], z=b["z"]))
    return out


BUILDERS = {name: globals()[name] for name in CATALOG}


def part_names(category: str):
    vocab = {
        "chair": ("seat", "back_panel", "left_front_leg", "right_front_leg",
                  "left_back_leg", "right_back_leg"),
        "table": ("tabletop", "left_front_leg", "right_front_leg",
                  "left_back_leg", "right_back_leg"),
        "stool": ("seat", "left_front_leg", "right_front_leg",
                  "left_back_leg", "right_back_leg"),
        "shelf": ("side_panel_left", "side_panel_right", "shelf_bottom",
                  "shelf_middle", "shelf_top", "back_board"),
        "wardrobe": ("body_left", "body_right", "door_left", "door_right",
                     "plinth"),
        "bed": ("frame_left", "frame_right", "headboard", "footboard",
                "mattress"),
        "desk": ("desktop", "left_panel_leg", "right_panel_leg",
                 "back_panel"),
        "cabinet": ("carcass_left", "carcass_right", "door_left",
                    "door_right", "top_plate"),
        "bench": ("bench_top", "left_leg", "right_leg"),
        "nightstand": ("top", "body_left", "body_right", "drawer_front",
                       "plinth"),
    }
    return vocab[category]


def main():
    os.makedirs("output/zoo_preview", exist_ok=True)
    for cat in CATALOG:
        obj = BUILDERS[cat]()
        s3d.export(obj, f"output/zoo_preview/{cat}_normal.glb")
        print(f"{cat}: {len(part_names(cat))} parts -> "
              f"output/zoo_preview/{cat}_normal.glb")


if __name__ == "__main__":
    main()
