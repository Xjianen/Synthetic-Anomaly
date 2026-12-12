"""Blender rendering: multi-view turntable renders of a GLB.

Shells out to the server's Blender (CLI background mode) -- no bpy import
needed on our side, any Blender 3.x/4.x works:

    blender --background --python render_views.py -- in.glb out_dir n

Renders n equally spaced azimuth views at a fixed elevation plus one
hero 3/4 high view. Transparent background, neutral studio lighting,
per-part colored materials, Cycles shadow-catcher ground.

Hardening (2026-12-12 evening):
  * Blender may exit 0 even when the --python script RAISED -- so the
    wrapper checks an explicit FSR_RENDERED marker in stdout AND the
    PNG files on disk, not just the return code; on any failure the
    full stdout/stderr tails are dumped so the real error is visible.
  * The whole embedded script body runs under try/except with a forced
    sys.exit(1) on error.
  * NO manual Y-up rotation: Blender's glTF importer already converts
    Y-up -> Z-up (verified on 4.3). The old manual rotation was a
    double fix that tipped objects over.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile


RENDER_SCRIPT = r'''
import bpy, sys, os, math, traceback
import mathutils

def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    glb, out_dir, n = argv[0], argv[1], int(argv[2])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError("no meshes imported")

    # ---- materials: deterministic per-part palette ----
    # sand3d exports raw meshes without materials -> gray renders. Give
    # every object a deterministic colored material (md5 of its name) so
    # part boundaries are VISIBLE and consistent across views.
    import hashlib
    palette = [
        (0.72, 0.55, 0.35), (0.45, 0.32, 0.20), (0.60, 0.48, 0.30),
        (0.55, 0.58, 0.60), (0.35, 0.42, 0.50),
        (0.70, 0.40, 0.30), (0.40, 0.52, 0.38),
    ]
    for i, o in enumerate(objs):
        try:
            h = int(hashlib.md5(o.name.encode()).hexdigest(), 16)
            col = palette[(h + i) % len(palette)]
            mat = bpy.data.materials.new(name=f"m_{o.name[:40]}")
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (*col, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.65
            o.data.materials.clear()
            o.data.materials.append(mat)
        except Exception:
            # degrade gracefully: a gray render beats NO render -- the
            # batch must not die on version-specific material API quirks
            print("material skipped for", o.name,
                  traceback.format_exc(limit=1))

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
    try:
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
            out_ = gmat.node_tree.nodes.get("Material Output")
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
            b_ = gmat.node_tree.nodes.get("Principled BSDF")
            if b_:
                b_.inputs["Base Color"].default_value = (0.85, 0.85, 0.85, 1.0)
            ground.data.materials.append(gmat)
    except Exception:
        print("ground shadow skipped:", traceback.format_exc(limit=1))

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

    for az, el, nm in views:
        a, e = math.radians(az), math.radians(el)
        d = r * 3.0
        cam.location = (cx + d * math.cos(e) * math.cos(a),
                        cy + d * math.cos(e) * math.sin(a),
                        cz + d * math.sin(e))
        direction = mathutils.Vector((cx, cy, cz)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(out_dir, f"{nm}.png")
        bpy.ops.render.render(write_still=True)

    print("FSR_RENDERED", len(views))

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
                 blender_bin: str = "blender") -> list:
    """Shell out to Blender. Returns list of rendered PNG paths.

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
        cmd = [blender_bin, "--background", "--python", script, "--",
               os.path.abspath(glb_path), os.path.abspath(out_dir),
               str(n_views)]
        print(f"  [render] {os.path.basename(glb_path)} -> "
              f"{os.path.basename(out_dir.rstrip('/'))}/ ({n_views}+1 views)")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        outs = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
        if r.returncode != 0 or "FSR_RENDERED" not in r.stdout or not outs:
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
