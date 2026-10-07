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

## Open issues

- Notebook figures were committed once (commit `ae59fac`). Clean the history before making
  the repository public.
- Official worked example of the metric (expected DTI 0.60) not yet reproduced in
  `tests/test_metric.py`.

## Use of generative AI

The challenge rules require disclosing it. Claude (Anthropic) was used for: reading and
summarising the rules, planning, the initial project structure and code (`metric.py`,
`io.py`, `cv.py`, `features.py` and their tests), reviewing the reference solution, the
exploration notebook and this log. All code is reviewed by the author.
