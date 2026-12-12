# Synthetic-Anomaly

Physics-grounded, part-level 3D anomaly generation via LLM-orchestrated
program editing + physical simulation feedback.

**Pipeline (M1 milestone):**

```
sand3d normal sample (named parts)
        |
        v
anomalib3d operators (remove / misalign / detach / ...)
        |   each call returns AnomalyRecord = ground-truth label
        v
MuJoCo settle (gravity, 3s)  -->  physics report (measured, not claimed)
        |
        v
anomaly dataset: mesh + part-level labels + physics measurements
```

Later: LLM (Qwen) orchestrates the operators from an anomaly spec; physics
report feeds back conditionally (settle / preserve / repair); evaluation
(controllability, realism, downstream transfer).

## Quick start (server)

```bash
# 0) environment: python 3.13 (recommended) or 3.11 -- NOT 3.12
python demos/demo01_env_check.py        # must pass all checks

# 1) build the normal chair sample
python demos/demo02_chair.py

# 2) inject part-level anomalies (A/B/C variants, single-anomaly each)
python demos/demo03_anomaly_edit.py

# 3) physics: gravity settle + structured report + label update
python demos/demo04_physics.py

# 4) closed loop (offline MockLLM; real LLM with ANOMALY_LLM_BASE_URL)
python demos/demo05_closed_loop.py

# optional) pull seed programs from the sand3d HF datasets
python scripts/fetch_dataset.py --source articraft --n 3
```

## M2: structural anomaly dataset (remove / fracture, 5 categories)

```bash
# preview the multi-category sample zoo (chair/table/stool/shelf/wardrobe)
python samples/zoo.py                  # -> output/zoo_preview/*.glb

# generate the structural dataset (GLB + manifest + physics + summary)
python scripts/generate_structural.py

# with Blender multi-view renders (server has Blender on PATH):
python scripts/generate_structural.py --render --views 4

# subsets / quick smoke run:
python scripts/generate_structural.py chair --modes fracture --severities severe
python scripts/generate_structural.py --no-physics          # geometry only
```

Output layout per sample (e.g. `chair_left_back_leg_fracture_severe`):

```
output/structural/
  chair_normal.glb ...            normal references per category
  <category>_<part>_<mode>[_<severity>]/
    anomaly.glb                   damaged sample (fragment parts named
                                  <part>_stump / <part>_piece)
    manifest.json                 SINGLE AnomalyRecord = ground truth
                                  (part, GB/T-anchored category, severity,
                                  operator_args incl. fragments, measured
                                  physics)
    physics.json                  full MuJoCo settle report
    renders/view_00..03.png, hero.png   (with --render)
  summary.csv                     one row per sample + outcome flags
```

Sample counts (default): 27 remove + 72 fracture = 99 samples; ~6-15s
each (settle 3s) so the full run is roughly 15-25 minutes on CPU, plus
~30-60s per sample when rendering.

## Layout

```
anomalib3d/           the library
  records.py          AnomalyRecord / SampleManifest (labels, single-anomaly enforced)
  operators.py        physics-informed anomaly operators (GB/T 15757 anchored)
  loop.py             LLM orchestration loop (MockLLM offline + OpenAI-compat)
  physics.py          multi-body MuJoCo settle (_stump/_piece = free bodies)
samples/
  zoo.py              5-category parametric sample library (chair/table/
                      stool/shelf/wardrobe, world-frame mm, named parts)
  _helpers.py         fracture rebuild helpers (weld/free semantics per fragment)
  render_views.py     Blender turntable renderer (CLI, version-hardened)
demos/
  demo01_env_check.py environment self-check (run first)
  demo02_chair.py     normal sample builder (named parts)
  demo03_anomaly_edit.py  operator variants A/B/C (single-anomaly each)
  demo04_physics.py   MuJoCo settle + physics report (M1)
  demo05_closed_loop.py   offline closed-loop demo (MockLLM)
scripts/
  generate_structural.py  M2 batch generator (remove/fracture x 5 categories)
  fetch_dataset.py    seed programs from HF sand3d datasets
output/               generated artifacts (git-ignored)
seeds/                fetched dataset programs (git-ignored)
```

## Status

- [x] Day 1 (M1): static chain -- model -> edit -> settle -> labeled report
- [x] Day 2 (M2): closed loop (MockLLM offline; LLM via env vars) +
      multi-category structural dataset generator (remove/fracture x
      severity) + Blender rendering
- [ ] Day 3 (M3): surface operators wiring (dent/scratch/bump/corrode),
      real-LLM runs, metrics + first results report

## License

TBD (code). sand3d is Apache-2.0; HF datasets CC BY 4.0.
