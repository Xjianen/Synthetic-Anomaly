# Anomaly taxonomy: GB/T 15757 × MPAS primitives × physics intents

This document is the LLM's background knowledge for anomaly generation
(and the paper's Table 1 material). Structure: L1 mode -> L2 quantitative
parameters -> L3 physics intent. SINGLE-ANOMALY RULE: one sample = one
part x one L1 subtype x one parameter set.

## Single-anomaly rule (hard constraint)

- Exactly ONE AnomalyRecord per sample; enforced by SampleManifest.
- A fracture may split a part (stump + falling piece): still ONE anomaly
  (one damage event on one part); both pieces belong to that part's mask.
- Symmetric double damage (e.g. both back legs) is NOT one sample: split
  into two samples.

## L1 damage modes

### A. surface (borrow GB/T 15757 four-way split; implement via MPAS-style primitives)

GB/T 15757-2002 (eqv ISO 8785:1998) surface imperfection types, mapped to
sand3d edit verbs:

| GB/T type (code) | Chinese | primitive | sand3d verb |
|---|---|---|---|
| recession.groove (4.1.1) | 沟槽 | 1D path | `pocket(profile along geodesic)` |
| recession.scratch (4.1.2) | 擦痕 | 1D path | `scratch = thin pocket/displace along path` |
| recession.crack (4.1.3) | 破裂 | 1D path | `cut with thin profile` |
| recession.pore (4.1.4) | 毛孔 | 0D point | `hole(depth)` |
| recession.blowhole (4.1.5) | 砂眼 | 0D/2D | `hole + noise` |
| recession.shrinkage (4.1.6) | 缩孔 | 2D region | `dent(points, r, depth)` |
| recession.fissure (4.1.7) | 裂缝 | 1D path | `cut with V profile` |
| recession.wane (4.1.8) | 缺损 | 2D edge region | `cut corner tool` |
| recession.buckle_concave (4.1.9) | 凹面瓢曲 | 2D region | `dent wide shallow` |
| recession.dent (4.1.10) | 窝陷 | 2D region | `dent(points=[p], r, depth)` |
| raising.wart (4.2.1) | 树瘤 | 0D point | `displace(amount, size, fade)` bump |
| raising.blister (4.2.2) | 疙疤 | 2D region | `displace` soft bump |
| raising.buckle_convex (4.2.3) | 凸面瓢曲 | 2D region | `displace(amount, size, direction)` |
| raising.scale (4.2.4) | 氧化皮 | 2D region | `blend thin shell + material` |
| raising.burr (4.2.6) | 飞边 | 2D edge | `extrude thin lip + cut` |
| combined.crater (4.3.1) | 环形坑 | 2D region | `dent ring + center bump` |
| combined.scoring (4.3.3) | 划痕 | 1D path | `displace along path` |
| area.erosion (4.4.2) | 磨蚀 | 3D field | `displace(noise)` roughen |
| area.corrosion (4.4.3) | 腐蚀 | 3D field | `displace + material color` |
| area.pitting (4.4.4) | 麻点 | 3D field | `hole grid + noise` |
| area.crazing (4.4.5) | 裂纹 | 3D field | `cut crack pattern` |
| area.discoloration (4.4.7) | 褪色 | 2D region | `material(color, fade)` |
| area.flaking (4.4.9) | 劈裂 | 2D region | `cut shallow shell` |

### B. structural (ours; whole-part damage)

| type | Chinese | primitive | note |
|---|---|---|---|
| structural.fracture | 断裂 | 2D plane cut at weak section | pieces: stump + free body; settle |
| structural.remove | 缺失 | parameterized rebuild (omit part) | keep socket traces |
| structural.misalign | 错位 | parameterized rebuild (shift) | preserve |
| structural.deform | 变形 | `bend/twist/taper` by material | wood splinter / metal bend |

### C. articulation (ours; joints)

| type | Chinese | note |
|---|---|---|
| articulation.overtravel | 超行程 | drive joint beyond declared range |
| articulation.axis_skew | 轴线歪斜 | re-declare joint axis rotated |
| articulation.jam | 卡死 | fix joint at odd value + stiff |

## L2 quantitative parameters (severity)

GB/T 15757 section 3 parameters (the measurable vocabulary):

- SIMa length, SIMb width (parallel to reference surface)
- SIMd depth, SIMh height (perpendicular; single/combined variants)
- SIMe area (projected), SIMt total area, SIMn count, SIMn/A density

Plus OUR physical measurements (filled by the physics stage, never by the LLM):

- com_shift (CoM horizontal displacement, mm)
- tilt_deg (assembly up-axis tilt at rest)
- float_height_mm (min unsupported clearance)
- penetration_mm (unexpected interpenetration)
- final_kinetic_energy (convergence evidence)

Severity spec: mild / moderate / severe map to ranges of the L2 parameter
of the chosen type (operator-specific; documented per operator).

## L3 physics intents

- settle: run gravity settling; the damage consequences (topple/fall)
  are the real anomaly appearance. structural.* default.
- preserve: anomaly is a static state (misalign/overtravel/discoloration);
  report but do not "fix" falling behavior unless unintended.
- repair: only for unintended artifacts (glitches the LLM did not ask
  for, e.g. accidental self-penetration) -> fed back as REPAIR instructions.

## Feedback protocol (the loop)

Physics report -> LLM sees structured numbers vs target ranges:
- measured outside target range -> ADJUST operator params (not new geometry)
- unintended artifact -> REPAIR instruction
- converged + in range -> ACCEPT, keep sample
Max 3 iterations; then discard sample (log it as failure case).

## Operator manual (v0.2 signatures for the LLM)

```python
# structural (parameterized rebuild route)
remove(part, keep_socket=True)
misalign(part, offset_mm=(0,0,20), axis="auto")
fracture(part, at="weak_section" | (x,y,z), style="brittle|splinter|tear",
         severity=0.5)          # -> stump + free piece, needs settle
deform(part, mode="bend|twist|dent", magnitude=0.3, material="wood")

# surface (MPAS-style primitives over sand3d edits)
dent(part, at, r, depth)                  # GB/T 4.1.10 窝陷 0D/2D
scratch(part, path, width, depth)         # GB/T 4.1.2 擦痕 1D
corrode(part, region, strength)           # GB/T 4.4.3 腐蚀 3D field
bump(part, at, r, height)                 # GB/T 4.2.1 树瘤 0D
# composition inside ONE operator call is allowed (crater = dent+bump),
# but each sample still carries exactly ONE record.

# articulation
overtravel(joint, extra_deg)
```

Each operator returns `(edited_program, AnomalyRecord)`; execution happens
on rebuild (deterministic), physics validates, record gets `measured`.
