# Run report: output/v04_vis_v1
qualified samples: 10 -- discarded: 0 (retention 10/10 = 100%)

========================================================================
QUALIFIED (manifest.json present -- these ARE the dataset)
========================================================================

  [KEEP] bed_mattress_moderate
    accepted at iteration 1 (cut on mattress, ratio=0.12000000000000002, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(mattress, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=0.12 falls within the calibrated moderate severity band [0.05,0.30] fo
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] bench_bench_top_moderate
    accepted at iteration 1 (cut on bench_top, ratio=0.12000000000000005, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(bench_top, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=within calibrated moderate range for bench_top
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] cabinet_door_left_moderate
    accepted at iteration 1 (cut on door_left, ratio=0.12, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(door_left, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=calibrated moderate extent for door_left (0.08-0.2)
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] chair_seat_moderate
    accepted at iteration 3 (cut on back_panel, ratio=0.10076271631908301, severity moderate)
    became acceptable at iteration 3/3
    it0: cut(seat, {"shape": "rect", "anchor": "corner", "extent": 0.08, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=False
      design: band=moderate shape=rect/corner rationale=within calibrated moderate range for seat (0.05-0.30)
      failed: G5_still_standing -- {'_why_tipped': 'tilt=99.8deg drift=683.3mm'}
    it1: ?(?, {})  accepted=False
      param change: anchor: corner -> None; aspect: 1.0 -> None; depth: through -> None; extent: 0.08 -> None; seed: 42 -> None; shape: rect -> None
      error: LLM call failed: no JSON decision object in reply: 
<|begin_of_box|>{"operator":"cut","part":"back_panel","params":{"shape":"rect","anchor":
    it2: cut(back_panel, {"shape": "rect", "anchor": "corner", "extent": 0.15, "aspect": 1.0, "depth": "through", "seed": 1})  accepted=True
      param change: (first call)
      design: band=moderate shape=rect/corner rationale=calibrated moderate extent 0.15 for back_panel avoids tipping risk
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] desk_desktop_moderate
    accepted at iteration 1 (cut on desktop, ratio=0.15, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(desktop, {"shape": "rect", "anchor": "corner", "extent": 0.15, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=matches calibrated moderate band and provides visible but not excessiv
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] nightstand_drawer_front_moderate
    accepted at iteration 1 (cut on drawer_front, ratio=0.15, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(drawer_front, {"shape": "rect", "anchor": "corner", "extent": 0.15, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=0.15 falls within the calibrated moderate band [0.05,0.30] for drawer_
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] shelf_shelf_middle_moderate
    accepted at iteration 1 (cut on shelf_middle, ratio=0.11999999999999997, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(shelf_middle, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=within calibrated moderate severity range (0.08-0.3) for shelf_middle
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] stool_seat_moderate
    accepted at iteration 1 (cut on seat, ratio=0.12, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(seat, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=0.12 falls within moderate severity band [0.05,0.30]
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] table_tabletop_moderate
    accepted at iteration 1 (cut on tabletop, ratio=0.12, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(tabletop, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=within calibrated moderate extents [0.05,0.30] for tabletop, ensuring 
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

  [KEEP] wardrobe_door_left_moderate
    accepted at iteration 1 (cut on door_left, ratio=0.11999999999999998, severity moderate)
    became acceptable at iteration 1/1
    it0: cut(door_left, {"shape": "rect", "anchor": "corner", "extent": 0.12, "aspect": 1.0, "depth": "through", "seed": 42})  accepted=True
      design: band=moderate shape=rect/corner rationale=matches calibrated moderate extent range (0.08-0.3) for door_left
      all gates pass; vision: vision recheck unavailable: HTTPError: HTTP Error 400: Bad Request

========================================================================
loop_summary.csv (machine-readable, all runs)
========================================================================
  REJ  chair_seat_moderate: iters= ratio=- channel=- sev=
  KEEP table_tabletop_moderate: iters=1 ratio=0.12 channel=- sev=moderate -> moderate
  KEEP stool_seat_moderate: iters=1 ratio=0.12 channel=- sev=moderate -> moderate
  KEEP shelf_shelf_middle_moderate: iters=1 ratio=0.11999999999999997 channel=- sev=moderate -> moderate
  KEEP wardrobe_door_left_moderate: iters=1 ratio=0.11999999999999998 channel=- sev=moderate -> moderate
  KEEP bed_mattress_moderate: iters=1 ratio=0.12000000000000002 channel=- sev=moderate -> moderate
  KEEP desk_desktop_moderate: iters=1 ratio=0.15 channel=- sev=moderate -> moderate
  KEEP cabinet_door_left_moderate: iters=1 ratio=0.12 channel=- sev=moderate -> moderate
  KEEP bench_bench_top_moderate: iters=1 ratio=0.12000000000000005 channel=- sev=moderate -> moderate
  KEEP nightstand_drawer_front_moderate: iters=1 ratio=0.15 channel=- sev=moderate -> moderate

========================================================================
WHAT IS IN A SAMPLE DIRECTORY
========================================================================
  normal.glb             undamaged reference (paired control for the dataset)
  anomaly.glb            the ACCEPTED settled anomaly (final poses baked)
  iter_N.glb             pre-settle variant of iteration N (as the operator built it)
  iter_N_settled.glb     iteration N AFTER the MuJoCo settle (baked poses)
  itN_views/             in-loop multi-view renders of iteration N: view_XX.png (RGB, turntable) + hero.png + masks/ (white-on-black anomaly mask per view)
  physics.json           full physics report + gates of the accepted iteration
  manifest.json          THE LABEL: operator, params, design block, gate report, severity declared vs measured (dataset entry -- present == qualified)
  iteration_log.json     every LLM call (operator/params/design/reasoning) + physics outcome + gate verdict, per round
  prompt_itN.json        --debug-prompt: the exact system/user message of round N
  meshes/                MuJoCo OBJ assets (internal, per-iteration leak-free dirs)
  custom_ops/            sandboxed LLM-authored operators (.py + sha256 .json)
  program_edit.py        the source of the custom operator used by this sample
  renders/               final RGB renders of the kept sample
  renders/masks/         final anomaly masks of the kept sample
  renders_normal/        renders of the normal reference
