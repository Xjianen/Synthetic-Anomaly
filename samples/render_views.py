"""Blender rendering: multi-view turntable renders of a GLB (+ masks).

Shells out to the server's Blender (CLI background mode) -- no bpy import
needed on our side, any Blender 3.x/4.x works:

    blender --background --python render_views.py -- in.glb out_dir n [frags]

Renders n equally spaced azimuth views at a fixed elevation plus one
hero 3/4 high view. Transparent background, neutral studio lighting,
per-part colored materials, Cycles shadow-catcher ground.

If a comma-separated fragment list is passed, a MASK pass follows the
RGB pass: only the fragment objects stay visible (flat white emission,
black opaque background, no ground, Standard view transform) -- the
per-pixel ground-truth anomaly-region mask for training/evaluation.

Hardening log:
  2026-12-12  FSR_RENDERED marker + PNG double check; Blender exits 0
              even when the --python script raised; stdout/stderr tails
              dumped on failure; no manual Y-up rotation (importer does it).
  2026-12-14  material assignment no longer silently degrades: the old
              code looked up the node BY NAME ("Principled BSDF") which
              fails on localized Blender builds -> every part rendered
              factory-gray (saturation measured 0.000 on server). Node
              is now found BY TYPE (locale-independent) and a missing
              Principled node RAISES so gray renders can never pass.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile


RENDER_SCRIPT = r'''
import bpy, sys, os, math, traceback
import mathutils

def find_bsdf(mat):
    """Principled BSDF node BY TYPE -- name lookup breaks on localized
    Blender builds (server rendered all-gray because nodes.get(
    "Principled BSDF") returned None). Raises if absent: gray must die."""
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    raise RuntimeError("no Principled BSDF node in material " + mat.name)

def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    glb, out_dir, n = argv[0], argv[1], int(argv[2])
    frags = [s.strip() for s in argv[3].split(",")] if len(argv) > 3 and argv[3] else []
    mask_glb = argv[4] if len(argv) > 4 and argv[4] else glb

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError("no meshes imported")

    # ---- materials: deterministic per-part palette ----
    import hashlib
    palette = [
        (0.72, 0.55, 0.35), (0.45, 0.32, 0.20), (0.60, 0.48, 0.30),
        (0.55, 0.58, 0.60), (0.35, 0.42, 0.50),
        (0.70, 0.40, 0.30), (0.40, 0.52, 0.38),
    ]
    for i, o in enumerate(objs):
        h = int(hashlib.md5(o.name.encode()).hexdigest(), 16)
        col = palette[(h + i) % len(palette)]
        mat = bpy.data.materials.new(name=f"m_{o.name[:40]}")
        mat.use_nodes = True
        bsdf = find_bsdf(mat)
        bsdf.inputs["Base Color"].default_value = (*col, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
        o.data.materials.clear()
        o.data.materials.append(mat)

    bb = [o.matrix_world @ mathutils.Vector(c)
          for o in objs for c in (o.bound_box[0], o.bound_box[6])]
    lo = mathutils.Vector((min(v.x for v in bb), min(v.y for v in bb),
                           min(v.z for v in bb)))
    hi = mathutils.Vector((max(v.x for v in bb), max(v.y for v in bb),
                           max(v.z for v in bb)))
    cx, cy, cz = (lo + hi) / 2.0
    r = max((hi - lo).length, 0.5) * 1.1

    scene = bpy.context.scene
    engine = os.environ.get("FSR_RENDER_ENGINE", "CYCLES")
    try:
        scene.render.engine = engine
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"
    if scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
        scene.cycles.samples = 32
        try:
            scene.cycles.device = "CPU"      # headless-safe default
        except Exception:
            pass
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.film_transparent = True

    # ---- shadow-catcher ground: contact shadows, transparent bg ----
    bpy.ops.mesh.primitive_plane_add(size=r * 6,
                                     location=(cx, cy, lo.z - 0.002))
    ground = bpy.context.active_object
    ground.name = "ground_shadow"
    if scene.render.engine == "CYCLES":
        gmat = bpy.data.materials.new("shadow_only")
        gmat.use_nodes = True
        for n_ in list(gmat.node_tree.nodes):
            if n_.type == "BSDF_PRINCIPLED":
                gmat.node_tree.nodes.remove(n_)
        trans = gmat.node_tree.nodes.new("ShaderNodeBsdfTransparent")
        out_ = [n for n in gmat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"][0]
        gmat.node_tree.links.new(trans.outputs["BSDF"],
                                 out_.inputs["Surface"])
        ground.data.materials.append(gmat)
        try:
            ground.is_shadow_catcher = True
        except Exception:
            pass
    else:
        gmat = bpy.data.materials.new("ground_plane")
        gmat.use_nodes = True
        b_ = find_bsdf(gmat)
        b_.inputs["Base Color"].default_value = (0.85, 0.85, 0.85, 1.0)
        ground.data.materials.append(gmat)

    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 50

    def add_light(name, kind, energy, loc):
        ld = bpy.data.lights.new(name, kind)
        ld.energy = energy
        if kind == "AREA":
            ld.size = r * 2
        lo_ = bpy.data.objects.new(name, ld)
        lo_.location = loc
        scene.collection.objects.link(lo_)

    add_light("key", "AREA", 800, (cx - r * 1.5, cy - r * 1.5, cz + r * 2.5))
    add_light("fill", "AREA", 300, (cx + r * 2.0, cy + r * 1.5, cz + r * 1.5))

    os.makedirs(out_dir, exist_ok=True)
    views = [(i * 360.0 / n, 22.0, f"view_{i:02d}") for i in range(n)]
    views.append((45.0, 55.0, "hero"))

    def cam_pose(az, el, d):
        a, e = math.radians(az), math.radians(el)
        cam.location = (cx + d * math.cos(e) * math.cos(a),
                        cy + d * math.cos(e) * math.sin(a),
                        cz + d * math.sin(e))
        direction = mathutils.Vector((cx, cy, cz)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # ---- RGB pass ----
    for az, el, nm in views:
        cam_pose(az, el, r * 3.0)
        scene.render.filepath = os.path.join(out_dir, f"{nm}.png")
        bpy.ops.render.render(write_still=True)

    # ---- MASK pass: only the anomaly fragments, flat white, black bg ----
    n_masks = 0
    if frags:
        # REPLACE the scene with the mask source when it differs
        # (REMOVE anomalies: the missing part only exists in the normal
        # sample; mask_glb defaults to the same anomaly file)
        if os.path.abspath(mask_glb) != os.path.abspath(glb):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=mask_glb)
            objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            # ground/camera/lights are gone after the reset: rebuild them
            bb = [o.matrix_world @ mathutils.Vector(c)
                  for o in objs for c in (o.bound_box[0], o.bound_box[6])]
            lo = mathutils.Vector((min(v.x for v in bb), min(v.y for v in bb),
                                   min(v.z for v in bb)))
            hi = mathutils.Vector((max(v.x for v in bb), max(v.y for v in bb),
                                   max(v.z for v in bb)))
            cx, cy, cz = (lo + hi) / 2.0
            r = max((hi - lo).length, 0.5) * 1.1
            bpy.ops.mesh.primitive_plane_add(size=r * 6,
                                             location=(cx, cy, lo.z - 0.002))
            ground = bpy.context.active_object
            ground.name = "ground_shadow"
            cam_data2 = bpy.data.cameras.new("cam2")
            cam = bpy.data.objects.new("cam2", cam_data2)
            bpy.context.scene.collection.objects.link(cam)
            bpy.context.scene.camera = cam
            cam_data2.lens = 50
        else:
            cam_data2 = cam_data
        mask_dir = os.path.join(out_dir, "masks")
        os.makedirs(mask_dir, exist_ok=True)
        keep = set(frags)
        shown = []
        for o in objs:
            base = o.name  # glTF import keeps the sand3d part name
            if base in keep or any(base.startswith(f + ".") for f in keep):
                shown.append(o)
        if not shown:
            raise RuntimeError("mask pass: no fragment object found for "
                               + ",".join(frags))
        for o in objs:
            o.hide_render = o not in shown
        ground.hide_render = True
        # flat-white emission material: lighting-independent mask
        mmat = bpy.data.materials.new("mask_white")
        mmat.use_nodes = True
        for n_ in list(mmat.node_tree.nodes):
            if n_.type == "BSDF_PRINCIPLED":
                mmat.node_tree.nodes.remove(n_)
        em = mmat.node_tree.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        em.inputs["Strength"].default_value = 1.0
        out_ = [n for n in mmat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"][0]
        mmat.node_tree.links.new(em.outputs["Emission"], out_.inputs["Surface"])
        for o in shown:
            o.data.materials.clear()
            o.data.materials.append(mmat)
        bpy.context.scene.render.film_transparent = False   # opaque black bg
        saved_engine = bpy.context.scene.view_settings.view_transform
        try:
            bpy.context.scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
        old_samples = (bpy.context.scene.cycles.samples
                       if hasattr(bpy.context.scene, "cycles") else None)
        if hasattr(bpy.context.scene, "cycles"):
            bpy.context.scene.cycles.samples = 1
        for az, el, nm in views:
            cam_pose(az, el, r * 3.0)
            bpy.context.scene.render.filepath = os.path.join(mask_dir, f"{nm}.png")
            bpy.ops.render.render(write_still=True)
            n_masks += 1
        if old_samples is not None:
            bpy.context.scene.cycles.samples = old_samples
        bpy.context.scene.view_settings.view_transform = saved_engine

    print("FSR_RENDERED", len(views), "masks", n_masks)

try:
    main()
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(1)
'''


def render_views(glb_path: str, out_dir: str, n_views: int = 4,
                 blender_bin: str = "blender",
                 fragments: list = None,
                 mask_glb: str = None) -> list:
    """Shell out to Blender. Returns list of rendered PNG paths.

    fragments: if given (anomaly fragment part names), a masks/ subdir
    is rendered too -- only the fragments visible, flat white on black:
    the per-pixel ground-truth anomaly mask, one per view.
    mask_glb: source for the MASK pass (default: glb_path). REMOVE
    anomalies no longer contain the damaged part, so their mask renders
    from the NORMAL sample; the RGB pass still uses glb_path.

    Success criterion: FSR_RENDERED marker in stdout AND PNGs on disk
    (Blender can exit 0 even when the embedded script raised). On
    failure, Blender's stdout/stderr tails are dumped for diagnosis.
    """
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as tf:
        tf.write(RENDER_SCRIPT)
        script = tf.name
    try:
        frag_arg = ",".join(fragments) if fragments else ""
        mask_src = os.path.abspath(mask_glb or glb_path)
        cmd = [blender_bin, "--background", "--python", script, "--",
               os.path.abspath(glb_path), os.path.abspath(out_dir),
               str(n_views), frag_arg, mask_src]
        print(f"  [render] {os.path.basename(glb_path)} -> "
              f"{os.path.basename(out_dir.rstrip('/'))}/ "
              f"({n_views}+1 views"
              f"{', +masks' if frag_arg else ''})")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        outs = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
        ok = (r.returncode == 0 and "FSR_RENDERED" in r.stdout and outs
              and (not frag_arg
                   or "masks 0" not in r.stdout))
        if not ok:
            print(f"  !! blender render failed for {glb_path} "
                  f"(rc={r.returncode}, pngs={len(outs)})")
            print("  ---- blender stdout tail ----")
            print("\n".join(r.stdout.splitlines()[-40:]))
            print("  ---- blender stderr tail ----")
            print("\n".join(r.stderr.splitlines()[-40:]))
            raise RuntimeError(f"blender render failed for {glb_path} "
                               f"(rc={r.returncode}, pngs={len(outs)})")
        return [os.path.join(out_dir, f) for f in outs]
    finally:
        os.unlink(script)


def blender_available(blender_bin: str = "blender") -> bool:
    """Probe once; also print the Blender version line (quirks matter)."""
    try:
        r = subprocess.run([blender_bin, "--version"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return False
        for line in (r.stdout or r.stderr).splitlines():
            if line.lower().startswith("blender"):
                print(f"  [render] using {line.strip()}")
                break
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    # python -m samples.render <glb> <out_dir> [n] [blender_bin]
    paths = render_views(sys.argv[1], sys.argv[2],
                         int(sys.argv[3]) if len(sys.argv) > 3 else 4,
                         sys.argv[4] if len(sys.argv) > 4 else "blender")
    for p in paths:
        print(p)
