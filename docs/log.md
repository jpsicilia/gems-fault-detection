# Project log

Experiments, submissions and decisions. The key comparison is local CV against the public
leaderboard: if both move together, the local CV can be trusted to pick the final submission.

## Experiments and submissions

| Date | ID | What changed | Local CV DTI (mean ± sd) | Public leaderboard DTI | Submitted? | Notes |
|------|----|--------------|--------------------------|------------------------|------------|-------|
|      |    |              |                          |                        |            |       |

## Decisions

Format: date — decision. Options considered. Why.

- 2026-10-06 — Repository stays private while the competition runs and goes public after
  it closes. Keeping it private costs nothing while sharing rules are unclear.
- 2026-10-06 — Spatial block CV with 50 px (5 km) blocks as a provisional value; to be
  justified later (e.g. from the spatial autocorrelation range of the residuals).
- 2026-10-06 — The final submission is chosen with the local spatial CV, not the public
  leaderboard, because it must be selected without seeing the private score.
- 2026-10-06 — Pixels that are valid in the example submission but have no feature data are
  filled with the nearest predicted value (`write_submission(fill="nearest")`), because the
  platform expects a value there.
- 2026-10-06 — Ruff's line-length rule (E501) is disabled for `notebooks/` only.
- 2026-10-07 — The local metric excludes known faults, as the official scorer does
  (organizers on the forum). In each CV fold: training-fold faults are excluded, held-out
  faults are the truth. Main CV score: one pooled DTI over the out-of-fold map, as the
  leaderboard pools all pixels of its subset; per-fold scores only show stability.
- 2026-10-07 — The metric reproduces the official worked example (TP 3.00, FP 1.89, FN 2.00,
  DTI 0.60) and the proximity-weight table; both are tests.
- 2026-10-07 — CV block size is open again: compare 5, 10 and 20 km blocks (regional bands
  correlate over more than 20 km, so 5 km blocks may leak location).

## Findings

### 2026-10-06 — Data and first exploration (`notebooks/01_exploration.ipynb`)

- Files: `gems-geodawn-numerical-features.tiff` (19 bands), `existing_faults.tiff`,
  `example_submission.tiff`, `tnm_items.json` (894 links to 1 m DEM tiles, not used yet).
- Common grid: 3730 × 3292 pixels, EPSG:32611, 100 m.
- All 19 bands share one NaN mask (57.9 % of the rectangle): study-area outline plus a few
  internal holes of unknown origin.
- Known faults: 60,988 pixels, 1.18 % of the valid area (about 1 in 85). Known faults are
  excluded from the evaluation: only new faults score.
- 94 fault pixels fall outside the feature area. Example-submission mask differs at the edge
  (1,540 and 3,061 pixels).
- About 43 % of the 5 km blocks have no known fault; faults are spread in patches with no
  single hotspot. The spatial CV must include fault-free blocks.
- `deq_n100a15` reaches 4.96e6, about ten times the region size if read as metres: unit or
  definition unknown, to ask on the forum.
- Reference solution (U-Net with Monte Carlo CV) reviewed: it only predicts patches that
  contain known faults (which are not scored), shrinks probabilities when averaging over
  splits, and writes float64 instead of float32.

### 2026-10-07 — Band gallery and distributions (`02_band_gallery`, `03_distributions_and_labels`)

- Known faults in the densest 30 km window run mostly NW-SE. Relief (`det_elev`,
  `det_elev_slope`) follows them best, along range flanks.
- `geod_*`, `deq_n100a15`, `ieq_n100a15` and `cond_surf` are blocky (coarse grid resampled to
  100 m) and regional: they cannot place a fault.
- Each band alone separates fault pixels weakly: best AUC 0.579 (`det_elev_slope` gradient).
  Local bands work better through gradients; regional bands only through raw values (they mark
  active regions). Signal must come from combinations, neighbourhoods and scales.
- Magnetic bands have long but physically expected tails. Only `geod_2ndinv` /
  `geod_shearrate` are near duplicates (0.949).
- Effective resolution ranges from 0.5 km (`tmi_vg`) to more than 20 km (`geod_*`, `ieq`).
- Labels are well formed: 3,198 segments, median 1.2 km, 90 % clean one-pixel lines.
- Known faults are Quaternary, so likely biased towards faults with surface expression; the
  test may contain other kinds (not disclosed).
- Next for modelling: multi-scale neighbourhood features (~0.3, 1, 3 km), gradient direction,
  CV block size comparison, and a with/without regional bands experiment.

## Forum clarifications

- Weekly submission limit: the one shown on the platform prevails (staff).
- Known faults are masked pixel-exact in scoring; predictions next to a known fault and far
  from new faults are full false positives; new faults may lie within 300 m of known ones.
- Leaderboard: one Tversky index pooled over all pixels of the subset; same for private; final
  re-evaluation over the whole GeoDAWN area. Public/private split not disclosed.
- No details on how the new test faults were identified.
- A question on the units of `deq_n100a15` / `ieq_n100a15` was posted on 2026-10-07 (pending
  moderator review).

## Open issues

- Notebook figures were committed once (commit `ae59fac`). Clean the history before making
  the repository public.

## Use of generative AI

The challenge rules require disclosing it. Claude (Anthropic) was used for: reading and
summarising the rules, planning, the initial project structure and code (`metric.py`,
`io.py`, `cv.py`, `features.py` and their tests), reviewing the reference solution, the
exploration notebooks (01-03) and their interpretation, the metric validation against the
official example, and this log. All code is reviewed by the author.
