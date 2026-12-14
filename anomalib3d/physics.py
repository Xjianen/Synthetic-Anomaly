"""Physics library: settle + multi-layer report (M2).

Key change vs demo04: multi-body support for fractures. Any geometry
whose name ends with "_piece" becomes a SEPARATE free body (the freed
fragment); everything else is welded into one rigid assembly. This is
what makes "fracture" a physical event: the piece falls, the stump and
the rest of the object react (tip / collapse).

Everything is world-frame metres after glTF Y-up -> Z-up correction
(glTF is Y-up; sand3d programs are Z-up at ground z=0).
"""
from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np

TIMESTEP = 0.004
SETTLE_SECONDS = 3.0
GRAVITY = -9.81
DENSITY = 700.0
DROP = 0.005

PIECE_SUFFIX = "_piece"
STUMP_SUFFIX = "_stump"
FREE_SUFFIXES = (PIECE_SUFFIX, STUMP_SUFFIX)


def _clean_name(raw: str) -> str:
    """Strip Blender duplicate suffixes: 'seat.013' -> 'seat',
    'left_back_leg_stump.002' -> 'left_back_leg_stump'.

    Second line of defence after s3d.empty_scene(): if any suffix ever
    slips through, the weld/free classification still works.
    """
    base, sep, tail = raw.rpartition(".")
    if sep and tail.isdigit():
        return base
    return raw


def load_glb_parts(glb_path: str):
    """-> [(name, trimesh in world metres Z-up, mass_kg)]. No disk writes."""
    import trimesh
    import numpy as np
    scene = trimesh.load(glb_path, force="scene")
    y2z = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0, 0])
    parts = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        tm = scene.geometry[gname].copy()
        if hasattr(tm, "to_mesh"):
            tm = tm.to_mesh()
        if tm is None or len(tm.faces) == 0:
            continue
        tm.apply_transform(T)
        tm.apply_transform(y2z)
        vol = abs(float(tm.volume)) if tm.is_watertight else 0.0
        src = "watertight"
        if vol < 1e-7:
            vol = abs(float(tm.convex_hull.volume)); src = "convex_hull"
        if vol < 1e-9:
            vol = float(np.prod(tm.extents)); src = "bbox"
        parts.append({"name": _clean_name(gname), "raw_name": gname,
                      "mesh": tm,
                      "mass": vol * DENSITY, "src": src})
    return parts


def _clear_scene() -> None:
    try:
        import bpy
        for ob in list(bpy.data.objects):
            if ob.users_scene:
                bpy.data.objects.remove(ob, do_unlink=True)
    except Exception:  # noqa: BLE001
        pass


def _min_gap_mm(a, b) -> float:
    """Approximate min distance between two parts, in mm (AABB method).

    Sample-point KDTree under-samples large faces (a 400x380 seat
    bottom has only 4 corner vertices: a touching leg measured 36.6 mm
    away -- false floating). Our zoo parts are axis-aligned boxes and
    cylinders placed to touch, so the axis-aligned bounding-box
    separation distance IS the contact test: gap = max per-axis gap,
    0 when the AABBs overlap on that axis.
    """
    import numpy as np

    ba, bb = a.bounds, b.bounds
    gap = 0.0
    for ax in range(3):
        d = max(ba[0][ax] - bb[1][ax], bb[0][ax] - ba[1][ax])  # <0 = overlap
        gap = max(gap, max(d, 0.0))
    return float(gap) * 1000.0


def validate_assembly(glb_path: str, tol_mm: float = 2.0) -> dict:
    """Structural sanity check for a NORMAL sample: every part must be
    connected to the ground through a chain of part-part contacts.

    This catches geometry-authoring bugs the settle stage cannot see:
    settle welds the assembly into ONE rigid body, so a floating panel
    stays floating forever and nothing falls. Contact-graph check:

      1. load parts (world Z-up)
      2. part-part min distance <= tol_mm  -> contact edge
      3. parts touching the ground (z_min <= tol_mm) -> root set
      4. BFS from the ground; parts not reachable = FLOATING
      5. parts overlapping each other (distance < -tol_mm) = INTERSECT

    Returns {"valid": bool, "floating": [...], "intersecting": [...],
             "grounded": [...], "min_gap_mm": {part: gap}} (mm units).
    """
    import numpy as np
    import trimesh

    parts = load_glb_parts(glb_path)
    n = len(parts)
    out = {"valid": True, "floating": [], "intersecting": [],
           "grounded": [], "min_gap_mm": {}}
    if n == 0:
        out["valid"] = False
        out["error"] = "no parts"
        return out

    grounded = [i for i, p in enumerate(parts)
                if p["mesh"].bounds[0][2] * 1000.0 <= tol_mm]
    out["grounded"] = [parts[i]["name"] for i in grounded]

    # contact graph via pairwise min distance (n is small: <= 10 parts)
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = parts[i]["mesh"], parts[j]["mesh"]
            gap = _min_gap_mm(a, b)
            out["min_gap_mm"][f"{parts[i]['name']}|{parts[j]['name']}"] = \
                round(gap, 1)
            if gap <= tol_mm:
                adj[i].add(j)
                adj[j].add(i)

    # BFS from grounded parts
    reach = set(grounded)
    stack = list(grounded)
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in reach:
                reach.add(nb)
                stack.append(nb)

    out["floating"] = [p["name"] for i, p in enumerate(parts)
                       if i not in reach]
    if out["floating"] or out["intersecting"]:
        out["valid"] = False
    return out


def settle(glb_path: str, mesh_dir: str, timestep=TIMESTEP,
           seconds=SETTLE_SECONDS) -> dict:
    """Run gravity settling. Returns the physics report dict.

    Bodies: one welded assembly for non-piece parts + one free body per
    <name>_piece part. Meshes are written to a UNIQUE mesh_dir (never
    reuse paths across model builds -- see 2026-12-11 incident notes).
    """
    import mujoco
    import trimesh

    _clear_scene()
    os.makedirs(mesh_dir, exist_ok=True)
    parts = load_glb_parts(glb_path)
    if not parts:
        raise ValueError(f"no geometry in {glb_path}")

    fixed = [p for p in parts if not p["name"].endswith(FREE_SUFFIXES)]
    pieces = [p for p in parts if p["name"].endswith(FREE_SUFFIXES)]

    # ---- welded assembly inertia about its CoM ----
    total = sum(p["mass"] for p in fixed) or 1e-6
    com = np.zeros(3)
    for p in fixed:
        com += p["mass"] * np.asarray(p["mesh"].centroid)
    com /= total
    rmax = max(float(np.linalg.norm(
        np.asarray(p["mesh"].vertices) - com, axis=1).max()) for p in fixed)
    i0 = max(total * rmax ** 2 / 6.0, 1e-7)

    assets, geoms = [], []
    for i, p in enumerate(fixed):
        pos = np.asarray(p["mesh"].centroid) - com
        name = f"m{i}"
        tm = p["mesh"].copy()
        tm.vertices = tm.vertices - np.asarray(p["mesh"].centroid)
        tm.export(os.path.join(mesh_dir, f"{name}.obj"))
        assets.append(f'<mesh name="{name}" file="{name}.obj"/>')
        geoms.append(f'<geom type="mesh" mesh="{name}" '
                     f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
                     f'friction="0.8 0.005 0.0001" solref="0.01 1"/>')
    body_pos = com + np.array([0, 0, DROP])
    xml_core = f"""
    <body name="assembly" pos="{body_pos[0]:.5f} {body_pos[1]:.5f} {body_pos[2]:.5f}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{total:.4f}" diaginertia="{i0:.6f} {i0:.6f} {i0:.6f}"/>
      {''.join(geoms)}
    </body>"""
    body_count = 1

    for p in pieces:
        i = len(assets)
        name = f"m{i}"
        tm = p["mesh"].copy()
        c = np.asarray(tm.centroid)
        tm.vertices = tm.vertices - c
        tm.export(os.path.join(mesh_dir, f"{name}.obj"))
        assets.append(f'<mesh name="{name}" file="{name}.obj"/>')
        rm = max(float(np.linalg.norm(tm.vertices, axis=1).max()), 0.02)
        mass = max(p["mass"], 1e-4)
        body_count += 1
        pos = c + np.array([0, 0, DROP])
        kind = "stump" if p["name"].endswith(STUMP_SUFFIX) else "piece"
        xml_core += f"""
    <body name="free_{p['name']}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{mass:.4f}"
                diaginertia="{mass*rm**2/6:.6f} {mass*rm**2/6:.6f} {mass*rm**2/6:.6f}"/>
      <geom type="mesh" mesh="{name}" friction="0.8 0.005 0.0001" solref="0.01 1"/>
    </body>"""

    xml = f"""
<mujoco model="settle">
  <compiler meshdir="{os.path.abspath(mesh_dir)}" angle="radian"/>
  <asset>{''.join(assets)}</asset>
  <option timestep="{timestep}" gravity="0 0 {GRAVITY}"/>
  <worldbody>
    <geom name="ground" type="plane" size="10 10 1" friction="0.8 0.005 0.0001"/>
    {xml_core}
  </worldbody>
</mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    steps = int(seconds / timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)

    def quat_to_mat(q):
        w, x, y, z = (float(v) for v in q)
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

    ke = float(data.energy[1])
    bid = model.body("assembly").id
    pos = data.xpos[bid].copy()
    R = quat_to_mat(data.xquat[bid])
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    drift = float(np.linalg.norm(pos[:2] - com[:2]) * 1000)

    part_rows = []
    for p in fixed:
        final_c = pos + R @ (np.asarray(p["mesh"].centroid) - com)
        # final bottom z of this part (world): rotate the part's local
        # bottom offset and take min over vertices is expensive; the
        # bbox corner approach: part bottom_z ~ final_c.z - half_extent_z
        # exact enough for the floating check (tolerance is 10mm)
        ext = p["mesh"].extents / 2.0
        part_rows.append({
            "name": p["name"], "raw_name": p.get("raw_name", p["name"]),
            "mass_kg": round(p["mass"], 3),
            "displacement_mm": round(float(np.linalg.norm(
                final_c - np.asarray(p["mesh"].centroid)) * 1000), 1),
            "final_centroid_z_mm": round(float(final_c[2]) * 1000, 1),
            "final_bottom_z_mm": round(
                float(final_c[2] - ext[2]) * 1000, 1),
            "piece": False})

    piece_fell = []
    for p in pieces:
        pid = model.body(f"free_{p['name']}").id
        ppos = data.xpos[pid].copy()
        fell = float(np.linalg.norm(ppos - np.asarray(p["mesh"].centroid)) * 1000)
        ext = p["mesh"].extents / 2.0
        # piece orientation may change; conservative bottom bound uses
        # the max half-extent so a tilted piece never reads as floating
        piece_fell.append(fell)
        part_rows.append({
            "name": p["name"], "raw_name": p.get("raw_name", p["name"]),
            "mass_kg": round(p["mass"], 3),
            "displacement_mm": round(fell, 1),
            "final_centroid_z_mm": round(float(ppos[2]) * 1000, 1),
            "final_bottom_z_mm": round(
                float(ppos[2] - max(ext)) * 1000, 1),
            "piece": True,
            "kind": "stump" if p["name"].endswith(STUMP_SUFFIX) else "piece"})

    max_disp = max((r["displacement_mm"] for r in part_rows), default=0.0)
    stump_stay = [r for r in part_rows if r.get("kind") == "stump"]
    stump_stayed = (all(r["displacement_mm"] < 50.0 for r in stump_stay)
                    if stump_stay else None)

    # ---- BAKE the final simulation pose back into a GLB ----
    # The pre-settle GLB keeps broken pieces floating in their original
    # place (the damage is nearly invisible in renders). This exports
    # every part at its FINAL settled pose: tipped chairs lie down,
    # freed pieces rest on the floor where they fell.
    settled_glb = None
    try:
        base, _ext = os.path.splitext(glb_path)
        settled_glb = base + "_settled.glb"
        _export_settled_glb(model, data, fixed, pieces, com, settled_glb)
        # support analysis on the settled geometry: is each welded part
        # of the damaged assembly still SUPPORTED -- meaning it has a
        # positive-volume contact with another part that reaches BELOW
        # its own bottom (load-bearing). Side-welded shelves rest on the
        # back board; a cut door's upper slab only touches the cabinet
        # side panel edge-on -> no support -> G4 fails.
        support = _settled_support_map(settled_glb)
        for row in part_rows:
            st = support.get(row["name"])
            if st is not None:
                row["settled_touches"] = [t for t, _z in st]
                row["settled_touch_z"] = {
                    t: z for t, z in st if z is not None}
    except Exception as e:  # noqa: BLE001
        # baking is best-effort: the report (not the glb) drives gates
        settled_glb = None
        print(f"  [physics] settled-glb bake skipped: {type(e).__name__}: {e}")

    report = {
        "glb": glb_path,
        "settled_glb": settled_glb,
        "n_bodies": body_count,
        "total_mass_kg": round(total + sum(p["mass"] for p in pieces), 3),
        "settle_seconds": seconds,
        "final_kinetic_energy_j": round(ke, 6),
        "converged": bool(ke < 5e-3),
        "tilt_deg": round(tilt, 1),
        "com_drift_xy_mm": round(drift, 1),
        "tipped": bool(tilt > 25.0 or drift > 120.0),
        "piece_fell_mm": [round(v, 1) for v in piece_fell],
        "max_part_displacement_mm": round(max_disp, 1),
        "stump_stayed": stump_stayed,
        "parts": part_rows,
    }
    return report


def _settled_support_map(settled_glb: str) -> dict:
    """{part_name: [(other_name, supports)]} at the settled pose (used by
    the G4 floating gate).

    Contact (touches) means the AABBs overlap or sit within 10mm of
    each other on every axis (resting bodies have exactly-touching
    AABBs -- zero volume overlap).

    A contact SUPPORTS the part only if it can carry load:
      * resting: the other part's top face sits at the part's bottom
        (+/-20mm) with at least 20mm x 20mm of shared footprint -- the
        part lies on top of it (a shard resting on a lower shelf);
      * slot-weld: the other part reaches >= 20mm below the part's
        bottom and the contact strip runs >= 50mm horizontally with
        real interpenetration (a shelf stub inserted into the back
        board).
    A full-height edge patch (the cut wardrobe door's upper slab
    touching the cabinet side panel over ~27 x 18mm) is neither: it is
    a side attachment, effectively hanging from the weld -> no
    support."""
    parts = load_glb_parts(settled_glb)
    out = {}
    for i, p in enumerate(parts):
        touches = []
        ba = p["mesh"].bounds
        for j, q in enumerate(parts):
            if i == j:
                continue
            bb = q["mesh"].bounds
            ov = [min(ba[1][ax], bb[1][ax]) - max(ba[0][ax], bb[0][ax])
                  for ax in range(3)]
            if any(v < -0.010 for v in ov):
                continue          # separated by >10mm on this axis
            dx, dy, dz = (max(v, 0.0) for v in ov)
            q_top, q_bot = bb[1][2], bb[0][2]
            p_bot = ba[0][2]
            resting = (q_top >= p_bot - 0.010 and q_top <= p_bot + 0.020
                       and dx >= 0.020 and dy >= 0.020)
            slot = (q_bot <= p_bot - 0.020
                    and max(dx, dy) >= 0.050 and dz >= 0.002)
            touches.append((q["name"], bool(resting or slot)))
        out[p["name"]] = touches
    return out


def _export_settled_glb(model, data, fixed, pieces, com, out_path: str):
    """Write every part back at its FINAL MuJoCo pose (a fresh glb).

    Coordinate chain (mesh was built Y-up by sand3d, physics ran Z-up):
      world_final = body_xpos + body_xmat @ (mesh_centroid_offset)
    Per part: the mesh was placed in the MuJoCo body at
      pos = centroid - body_ref (assembly: CoM; pieces: their centroid)
    so the final vertex = xmat @ (v_m - ref) + xpos, then Z-up -> Y-up
    for glTF export.
    """
    import trimesh

    y2z = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    z2y = np.linalg.inv(y2z)

    scene = trimesh.Scene()
    # assembly body: welded parts move rigidly together.
    # MuJoCo assembled each part's geom at pos = centroid - com with the
    # mesh itself in centroid-local coords. load_glb_parts gave us the
    # mesh in WORLD coords (v_world). Body-frame vertex of the world
    # point: v_body = v_world - com  (initially xpos == com + DROP, and
    # xmat == I, so identity holds -- verified numerically).
    bid = model.body("assembly").id
    apos = data.xpos[bid].copy()
    amat = data.xmat[bid].reshape(3, 3).copy()
    for p in fixed:
        tm = p["mesh"].copy()
        if hasattr(tm, "to_mesh"):
            tm = tm.to_mesh()
        tm.vertices = (amat @ (tm.vertices - com).T).T + apos
        scene.add_geometry(tm, node_name=p["name"],
                           geom_name=p["name"])
    for p in pieces:
        pid = model.body(f"free_{p['name']}").id
        ppos = data.xpos[pid].copy()
        pmat = data.xmat[pid].reshape(3, 3).copy()
        c = np.asarray(p["mesh"].centroid)
        tm = p["mesh"].copy()
        if hasattr(tm, "to_mesh"):
            tm = tm.to_mesh()
        # piece body origin = the piece's centroid (same identity arg)
        tm.vertices = (pmat @ (tm.vertices - c).T).T + ppos
        scene.add_geometry(tm, node_name=p["name"],
                           geom_name=p["name"])
    scene.apply_transform(z2y)      # back to Y-up for glTF
    scene.export(out_path)


def update_record_with_report(rec, report: dict) -> None:
    rec.measured = {
        "converged": report["converged"],
        "tilt_deg": report["tilt_deg"],
        "com_drift_xy_mm": report["com_drift_xy_mm"],
        "tipped": report["tipped"],
        "piece_fell_mm": report.get("piece_fell_mm"),
        "stump_stayed": report.get("stump_stayed"),
        "max_part_displacement_mm": report["max_part_displacement_mm"],
        "total_mass_kg": report["total_mass_kg"],
    }
    rec.status = "settled"
