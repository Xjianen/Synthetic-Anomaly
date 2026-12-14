"""Multi-category parameterized sample zoo (M2 stage 1: structural).

Five furniture categories, all built from named parts in WORLD-frame mm
(ground at z=0), sharing one placement convention so the physics layer
needs no per-category code:

  build(category, without=set(), shifts={}, fractures={})
    without   {part_name}          -> structural.remove
    fractures {name: frac}         -> structural.fracture
      vertical parts (legs/tablets): cut at frac of height, stump keeps
        the name, freed piece named <name>_piece
      horizontal boards (seat/tabletop/shelf): cut by a vertical plane
        at frac of width

Categories and parts (label vocabularies):
  chair  : seat, back_panel, left/right_front/back_leg      (from demo02)
  table  : tabletop, left/right_front/back_leg
  stool  : seat, left/right_front/back_leg
  shelf  : side_panel_left/right, shelf_bottom/middle/top, back_board
  wardrobe: body_left/right, door_left/right, plinth
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sand3d as s3d

from samples._helpers import (vertical_fracture_cyl,  # noqa: F401
                              vertical_fracture_box,
                              horizontal_fracture_box)

CATALOG = ("chair", "table", "stool", "shelf", "wardrobe")


# ------------------------------------------------------------------ chair

def chair(without=frozenset(), shifts=None, fractures=None):
    W, D, SEAT_T, LEG_D, LEG_H = 400, 380, 30, 40, 430
    BACK_H, BACK_T, RAKE = 450, 30, 8
    shifts, fractures = shifts or {}, fractures or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "seat" not in without:
        if "seat" in fractures:
            children += list(horizontal_fracture_box(
                "seat", W, D, SEAT_T, fractures["seat"], LEG_H))
        else:
            z = LEG_H + (shifts["seat"][2] if "seat" in shifts else 0)
            children.append(s3d.at(s3d.box("seat", w=W, d=D, h=SEAT_T),
                                   x=0, y=0, z=z))

    if "back_panel" not in without:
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

def table(without=frozenset(), shifts=None, fractures=None):
    W, D, TOP_T, LEG_D, LEG_H = 900, 600, 35, 50, 720
    shifts, fractures = shifts or {}, fractures or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "tabletop" not in without:
        if "tabletop" in fractures:
            children += list(horizontal_fracture_box(
                "tabletop", W, D, TOP_T, fractures["tabletop"], LEG_H))
        else:
            children.append(s3d.at(s3d.box("tabletop", w=W, d=D, h=TOP_T),
                                   x=0, y=0, z=LEG_H))
    return s3d.assembly("table", *children)


# ------------------------------------------------------------------ stool

def stool(without=frozenset(), shifts=None, fractures=None):
    W, D, SEAT_T, LEG_D, LEG_H = 320, 320, 30, 35, 450
    shifts, fractures = shifts or {}, fractures or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = []
    for nm, sx, sy in (("left_front_leg", 1, 1), ("right_front_leg", -1, 1),
                       ("left_back_leg", 1, -1), ("right_back_leg", -1, -1)):
        if nm in without:
            continue
        x, y = sx * half_w, sy * half_d
        if nm in shifts:
            x += shifts[nm][0]; y += shifts[nm][1]
        if nm in fractures:
            legs += list(vertical_fracture_cyl(
                nm, LEG_D, LEG_H, fractures[nm], x, y, 0))
        else:
            legs.append(s3d.at(s3d.cylinder(nm, d=LEG_D, h=LEG_H),
                               x=x, y=y, z=0))
    children = list(legs)

    if "seat" not in without:
        if "seat" in fractures:
            children += list(horizontal_fracture_box(
                "seat", W, D, SEAT_T, fractures["seat"], LEG_H))
        else:
            z = LEG_H + (shifts["seat"][2] if "seat" in shifts else 0)
            children.append(s3d.at(s3d.box("seat", w=W, d=D, h=SEAT_T),
                                   x=0, y=0, z=z))
    return s3d.assembly("stool", *children)


# ------------------------------------------------------------------ shelf

def shelf(without=frozenset(), shifts=None, fractures=None):
    W, D, PANEL_T = 800, 300, 20          # side panels: W tall, D deep
    SHELF_T, HEIGHT = 18, 900
    shifts, fractures = shifts or {}, fractures or {}
    shelf_ys = {"shelf_bottom": 150, "shelf_middle": 450, "shelf_top": 850}

    children = []
    for side, sx in (("side_panel_left", -1), ("side_panel_right", 1)):
        if side in without:
            continue
        if side in fractures:
            children += list(vertical_fracture_box(
                side, PANEL_T, D, HEIGHT, fractures[side],
                sx * (W / 2 - PANEL_T / 2) +
                (shifts[side][0] if side in shifts else 0), 0, 0))
        else:
            x = sx * (W / 2 - PANEL_T / 2)
            if side in shifts:
                x += shifts[side][0]
            children.append(s3d.at(s3d.box(side, w=PANEL_T, d=D, h=HEIGHT),
                                   x=x, y=0, z=0))

    for nm, z in shelf_ys.items():
        if nm in without:
            continue
        if nm in fractures:
            children += list(horizontal_fracture_box(
                nm, W - 2 * PANEL_T, D, SHELF_T, fractures[nm], z))
        else:
            children.append(s3d.at(s3d.box(nm, w=W - 2 * PANEL_T, d=D,
                                           h=SHELF_T), x=0, y=0, z=z))

    if "back_board" not in without:
        children.append(s3d.at(s3d.box("back_board", w=W, d=5, h=HEIGHT),
                               x=0, y=-D / 2 + 2.5, z=0))
    return s3d.assembly("shelf", *children)


# --------------------------------------------------------------- wardrobe

def wardrobe(without=frozenset(), shifts=None, fractures=None):
    W, D, H, T = 1000, 550, 1800, 25
    shifts, fractures = shifts or {}, fractures or {}

    children = []
    for nm, x in (("body_left", -W / 2 + T / 2), ("body_right", W / 2 - T / 2)):
        if nm in without:
            continue
        if nm in fractures:
            children += list(vertical_fracture_box(
                nm, T, D, H, fractures[nm],
                x + (shifts[nm][0] if nm in shifts else 0), 0, 0))
        else:
            children.append(s3d.at(s3d.box(nm, w=T, d=D, h=H),
                                   x=x + (shifts[nm][0] if nm in shifts else 0),
                                   y=0, z=0))

    for nm, sx in (("door_left", -1), ("door_right", 1)):
        if nm in without:
            continue
        dw = W / 2 - T / 2
        if nm in fractures:
            children += list(vertical_fracture_box(
                nm, dw, 20, H - 50, fractures[nm],
                sx * dw / 2 + sx * (T / 2)
                + (shifts[nm][0] if nm in shifts else 0),
                D / 2 - 10, 25))
        else:
            children.append(s3d.at(s3d.box(nm, w=dw, d=20, h=H - 50),
                                   x=sx * (dw / 2 + T / 2) +
                                     (shifts[nm][0] if nm in shifts else 0),
                                   y=D / 2 - 10, z=25))
    if "plinth" not in without:
        children.append(s3d.at(s3d.box("plinth", w=W, d=D - 30, h=50),
                               x=0, y=0, z=0))
    return s3d.assembly("wardrobe", *children)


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
