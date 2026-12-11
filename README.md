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

# 2) inject part-level anomalies (A/B/C variants)
python demos/demo03_anomaly_edit.py

# 3) physics: gravity settle + structured report + label update
python demos/demo04_physics.py

# optional) pull seed programs from the sand3d HF datasets
python scripts/fetch_dataset.py --source articraft --n 3
```

## Layout

```
anomalib3d/           the library
  records.py          AnomalyRecord / SampleManifest (labels)
  operators.py        physics-informed anomaly operators
demos/
  demo01_env_check.py environment self-check (run first)
  demo02_chair.py     normal sample builder (named parts)
  demo03_anomaly_edit.py  operator variants A/B/C
  demo04_physics.py   MuJoCo settle + physics report (M1)
scripts/
  fetch_dataset.py    seed programs from HF sand3d datasets
output/               generated artifacts (git-ignored)
seeds/                fetched dataset programs (git-ignored)
```

## Status

- [x] Day 1 (M1): static chain -- model -> edit -> settle -> labeled report
- [ ] Day 2 (M2): LLM orchestration loop (Qwen API first, self-hosted later)
- [ ] Day 3 (M3): metrics + first results report

## License

TBD (code). sand3d is Apache-2.0; HF datasets CC BY 4.0.
