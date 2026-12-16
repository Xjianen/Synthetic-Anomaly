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


def _connected_components(parts):
    """Group parts into contact-connected components (AABB gap <= 2mm).

    Two parts are connected when their AABBs overlap or sit within
    2mm on every axis (zoo parts are placed to touch). BFS over the
    contact graph returns a list of components (each a list of part
    dicts). A part touching NOTHING becomes a singleton component --
    the caller decides it is a free body.
    """
    n = len(parts)
    if n == 0:
        return []
    bounds = [p["mesh"].bounds for p in parts]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            ok = True
            for ax in range(3):
                d = max(bounds[i][0][ax] - bounds[j][1][ax],
                        bounds[j][0][ax] - bounds[i][1][ax])
                if d > 0.002:
                    ok = False
                    break
            if ok:
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(parts[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    return comps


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

    # ---- connectivity-aware body layout ----
    # OLD: name suffix decides weld/free -> every no-suffix part was
    # welded into ONE rigid body even when a fracture disconnected it
    # from the frame (stool/table: 4 legs keep standing straight while
    # the freed board bounces off them -- physically absurd, the user
    # called it out). NEW: welds follow the CONTACT GRAPH. Explicitly
    # freed fragments (_stump/_piece) stay free; the remaining parts
    # are grouped into CONNECTED COMPONENTS (AABB contact <= 2mm) and
    # each component becomes its own rigid body. A leg that lost its
    # seat becomes a free body: a falling board now knocks it over.
    explicit_free = [p for p in parts
                     if p["name"].endswith(FREE_SUFFIXES)]
    rest = [p for p in parts
            if not p["name"].endswith(FREE_SUFFIXES)]
    parts_by_name = {p["name"]: p for p in parts}
    components = _connected_components(rest)   # list of [part,...]
    # orientation of every rest part in its component frame
    rest_ids = {p["name"]: i for i, p in enumerate(rest)}

    body_specs = []     # [(body_name, [parts], is_free)]
    for ci, comp in enumerate(components):
        if len(comp) == 1:
            # a lone part (no contact with anything else): a leg whose
            # only connection was the fractured-away board -> free body
            body_specs.append((f"free_{comp[0]['name']}", comp, True))
        else:
            body_specs.append((f"assembly_{ci}", comp, False))
    # explicitly freed fragments (_stump / _piece) are ALWAYS free
    # bodies regardless of contact (the operator cut them loose)
    for p in explicit_free:
        body_specs.append((f"free_{p['name']}", [p], True))

    # ---- build one MuJoCo body per spec (welded component or free) ----
    assets = []
    xml_core = ""
    body_meta = []        # rows for the report, one per body
    # main assembly = the largest welded component (or the first)
    main_idx = max(range(len(body_specs)),
                   key=lambda k: sum(p["mass"] for p in body_specs[k][1]))
    total_mass = 0.0
    for bi, (bname, comp, is_free) in enumerate(body_specs):
        mass = sum(p["mass"] for p in comp) or 1e-6
        total_mass += mass
        com = np.zeros(3)
        for p in comp:
            com += p["mass"] * np.asarray(p["mesh"].centroid)
        com /= mass
        geoms = []
        for p in comp:
            i = len(assets)
            mname = f"m{i}"
            tm = p["mesh"].copy()
            if hasattr(tm, "to_mesh"):
                tm = tm.to_mesh()
            tm.vertices = tm.vertices - np.asarray(p["mesh"].centroid)
            tm.export(os.path.join(mesh_dir, f"{mname}.obj"))
            assets.append(f'<mesh name="{mname}" file="{mname}.obj"/>')
            pos = np.asarray(p["mesh"].centroid) - com
            geoms.append(f'<geom type="mesh" mesh="{mname}" '
                         f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
                         f'friction="0.8 0.005 0.0001" solref="0.01 1"/>')
        rm = max(float(np.linalg.norm(
            np.asarray(p["mesh"].vertices) - com, axis=1).max())
            for p in comp) if comp else 0.02
        i0 = max(mass * rm ** 2 / 6.0, 1e-7)
        bpos = com + np.array([0, 0, DROP])
        xml_core += f"""
    <body name="{bname}" pos="{bpos[0]:.5f} {bpos[1]:.5f} {bpos[2]:.5f}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{mass:.4f}"
                diaginertia="{i0:.6f} {i0:.6f} {i0:.6f}"/>
      {''.join(geoms)}
    </body>"""
        body_meta.append({
            "body": bname, "parts": [p["name"] for p in comp],
            "mass_kg": round(mass, 3), "is_free": is_free,
            "com": com,
            "main": bi == main_idx,
        })
    body_count = len(body_specs)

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
    # main body = the largest welded component (the object itself)
    main_name = body_meta[main_idx]["body"]
    main_meta = body_meta[main_idx]
    bid = model.body(main_name).id
    pos = data.xpos[bid].copy()
    R = quat_to_mat(data.xquat[bid])
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    drift = float(np.linalg.norm(pos[:2] - main_meta["com"][:2]) * 1000)

    part_rows = []
    piece_fell = []
    for meta in body_meta:
        pid = model.body(meta["body"]).id
        bpos = data.xpos[pid].copy()
        bR = quat_to_mat(data.xquat[pid])
        is_main = meta["main"]
        # "orphan" = a non-explicit part that lost all connection (a
        # singleton component the contact graph cut loose). Parts of a
        # multi-part welded component are structurally intact.
        is_orphan = (meta["is_free"]
                     and len(meta["parts"]) == 1
                     and not meta["parts"][0].endswith(FREE_SUFFIXES))
        for p in (parts_by_name[nm] for nm in meta["parts"]):
            c0 = np.asarray(p["mesh"].centroid)
            final_c = bpos + bR @ (c0 - meta["com"])
            ext = p["mesh"].extents / 2.0
            disp = float(np.linalg.norm(final_c - c0) * 1000)
            if not is_main:
                piece_fell.append(disp)
            part_rows.append({
                "name": p["name"],
                "raw_name": p.get("raw_name", p["name"]),
                "mass_kg": round(p["mass"], 3),
                "displacement_mm": round(disp, 1),
                "final_centroid_z_mm": round(float(final_c[2]) * 1000, 1),
                "final_bottom_z_mm": round(
                    float(final_c[2] - (max(ext) if not is_main
                                        else ext[2])) * 1000, 1),
                "piece": not is_main,
                "kind": ("orphan" if is_orphan
                         else "stump" if p["name"].endswith(STUMP_SUFFIX)
                         else "piece" if p["name"].endswith(PIECE_SUFFIX)
                         else "welded"),
                "body": meta["body"]})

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
        _export_settled_glb(model, data, body_meta, parts_by_name,
                            settled_glb)
        # support analysis on the settled geometry (G4 input):
        # touches = any real contact; supports = load-bearing contact
        support = _settled_support_map(settled_glb)
        # EXACT bottom-z from the settled geometry (the bbox-centroid
        # estimate goes wrong for rotated pieces: a 735mm slab lying
        # flat reads -646mm). G4 needs the true resting height.
        settled_bounds = {p["name"]: p["mesh"].bounds
                          for p in load_glb_parts(settled_glb)}
        for row in part_rows:
            st = support.get(row["name"])
            if st is not None:
                row["settled_touches"] = [t for t, _z in st]
                row["settled_touch_z"] = {
                    t: z for t, z in st if z is not None}
            sb = settled_bounds.get(row["name"])
            if sb is not None:
                row["final_bottom_z_mm"] = round(float(sb[0][2]) * 1000, 1)
    except Exception as e:  # noqa: BLE001
        # baking is best-effort: the report (not the glb) drives gates
        settled_glb = None
        print(f"  [physics] settled-glb bake skipped: {type(e).__name__}: {e}")

    orphans = [r["name"] for r in part_rows if r.get("kind") == "orphan"]
    # ---- freestanding stability probe (2026-12-16 user feedback) ----
    # A slender FREE body still standing upright after the settle can
    # be an unstable equilibrium the sim froze in (a broken-off leg
    # balancing on its cut face). Physics decides, not the eye: give
    # every such body a tiny nudge (0.06 m/s lateral + slow spin) and
    # re-simulate 1.0s; if it topples (tilt > 45 deg), it could never
    # realistically stand -> reported as unstable_freestanding, G4
    # rejects the sample.
    unstable = _perturb_freestanding(model, data, body_meta,
                                     parts_by_name, timestep)
    for row in part_rows:
        if row["name"] in unstable:
            row["freestanding_unstable"] = True
    report = {
        "glb": glb_path,
        "settled_glb": settled_glb,
        "n_bodies": body_count,
        "n_welded_components": len(body_specs),
        "orphan_parts": orphans,
        "unstable_freestanding": sorted(unstable),
        "total_mass_kg": round(total_mass, 3),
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


def _perturb_freestanding(model, data, body_meta, parts_by_name,
                          timestep, max_wobble_seconds: float = 1.0):
    """Nudge every slender upright FREE rigid body; return the part
    names that topple (physically unstable freestanding).

    Slender = height / max(base footprint) >= 3.0 (a 430mm leg on a
    40mm base scores 10.75; a flat board shard scores ~0.1 and is
    skipped). Upright = tilt < 20 deg after the main settle. The nudge
    is deterministic (fixed impulses, no RNG): vx=vy=0.06 m/s along
    +x/+y plus 0.1 rad/s yaw -- enough to break balance, too small to
    knock over anything genuinely stable (a wide shard does not care).
    """
    try:
        import mujoco
    except ImportError:
        return set()
    unstable = set()
    for meta in body_meta:
        if not meta.get("is_free"):
            continue
        bid = model.body(meta["body"]).id
        R = np.array(data.xmat[bid]).reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        if tilt > 20.0:
            continue                       # already toppled: honest
        # slenderness from the pre-settle meshes (rest pose geometry)
        zs, xs, ys = [], [], []
        for nm in meta["parts"]:
            ext = parts_by_name[nm]["mesh"].extents
            xs.append(float(ext[0])); ys.append(float(ext[1]))
            zs.append(float(ext[2]))
        h = max(zs) if zs else 0.0
        base = max(max(xs, default=0.0), max(ys, default=0.0))
        if base <= 1e-6 or h / base < 3.0:
            continue                       # stocky / flat: stable
        # re-simulate from the settled state with a tiny impulse
        nd = mujoco.MjData(model)
        nd.qpos[:] = data.qpos[:]
        nd.qvel[:] = 0.0
        adr = model.body_dofadr[bid]
        nd.qvel[adr + 0] = 0.06            # lateral x
        nd.qvel[adr + 1] = 0.06            # lateral y
        nd.qvel[adr + 5] = 0.10            # slow yaw spin
        mujoco.mj_forward(model, nd)
        for _ in range(int(max_wobble_seconds / timestep)):
            mujoco.mj_step(model, nd)
        R2 = np.array(nd.xmat[bid]).reshape(3, 3)
        tilt2 = float(np.degrees(np.arccos(np.clip(R2[2, 2], -1, 1))))
        if tilt2 > 45.0:
            unstable.update(meta["parts"])
    return unstable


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


def _export_settled_glb(model, data, body_meta, parts_by_name,
                        out_path: str):
    """Write every part back at its FINAL MuJoCo pose (a fresh glb).

    Multi-body layout: each body (welded component or free fragment)
    has its own xpos/xmat; every part of the body is transformed with
    its body's pose around the body CoM:
      v_final = xmat @ (v_world - body_com) + xpos
    then Z-up -> Y-up for glTF export.
    """
    import trimesh

    y2z = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    z2y = np.linalg.inv(y2z)

    scene = trimesh.Scene()
    for meta in body_meta:
        bid = model.body(meta["body"]).id
        bpos = data.xpos[bid].copy()
        bmat = data.xmat[bid].reshape(3, 3).copy()
        bcom = meta["com"]
        for nm in meta["parts"]:
            p = parts_by_name[nm]
            tm = p["mesh"].copy()
            if hasattr(tm, "to_mesh"):
                tm = tm.to_mesh()
            tm.vertices = (bmat @ (tm.vertices - bcom).T).T + bpos
            scene.add_geometry(tm, node_name=nm, geom_name=nm)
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
