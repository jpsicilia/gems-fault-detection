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

- **2026-11-06 · Spatial CV design ("practice exam").** Hide whole fault packages (pieces with pixel centres ≤ 300 m apart are merged, because the metric gives credit up to 300 m). Packages go to square blocks by centroid; blocks are dealt into 5 folds balanced by fault pixels. Hidden packages are set to 0 and stay in training. Each fold model predicts the whole map and is scored with truth = hidden, exclude = visible (pixel-exact); TP/FP/FN are summed into one DTI.
- **2026-11-06 · Block size: 5 km**, chosen without looking at model error. Rule fixed beforehand: the size whose median CV distance (hidden package → nearest visible fault) is closest, on a log scale, to √(floor × ceiling). The initial 20 km (from feature autocorrelation > 20 km) was rejected: its CV distances are above the ceiling.
- **2026-11-06 · Control practices:** 1 km (easy bound, ≈ random packages) and 10 km (hard bound, ≈ ceiling). Models must rank the same under 1, 5 and 10 km.
- **2026-11-06 · Truth restricted to the valid feature area:** 94 fault pixels outside it are dropped (they cannot be predicted).

- **2026-11-06 · Which practice to believe (rule fixed before submitting).** Submit R02 `distance_prior` and R03 `slope_gradient`, both trained on all known faults and submitted raw (as scored in notebook 06). If R02/R03 > 1.10 on the public leaderboard → believe the 1 km practice (new faults sit close to known ones). If R03/R02 > 1.10 → confirm the 5 km practice. Otherwise inconclusive: keep 5 km and repeat the test with the boosting model. R04 `ones` (1 everywhere in the valid area) is submitted as a scale reference: with FN = 0, its score gives the density of new-fault pixels in the public subset, G/N = 0.2·DTI / (1 − DTI).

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

- **Fault packages (notebook 04):** 3,199 8-connected pieces → 1,915 packages (1.67 pieces per package). Median 17 px, max 883. Largest package 1.4 % of fault pixels; top 10 7.5 %. No giant chains.
- **Distances (notebook 05):** floor (package → nearest package) median 0.50 km, p90 1.48 km; ceiling (any valid non-fault pixel → nearest fault) median 2.35 km, p90 6.89 km. CV medians: 1 km 0.60 · 2 km 0.67 · 5 km 1.20 · 10 km 2.20 · 20 km 4.30 km; 5 km p90 3.80 km, also between floor and ceiling. Folds hold 20 % of fault pixels each (186–187 blocks).

## Forum clarifications

- Weekly submission limit: the one shown on the platform prevails (staff).
- Known faults are masked pixel-exact in scoring; predictions next to a known fault and far
  from new faults are full false positives; new faults may lie within 300 m of known ones.
- Leaderboard: one Tversky index pooled over all pixels of the subset; same for private; final
  re-evaluation over the whole GeoDAWN area. Public/private split not disclosed.
- No details on how the new test faults were identified.
- Seismic bands (staff answer, 2026-10-07): `deq_n100a15` and `ieq_n100a15` are the INGENIOUS
  earthquake rate density layers, clipped to GeoDAWN and regridded to 100 m. Details below.

### 2026-10-07 — What the seismic bands are (INGENIOUS `eq_rate_density_details.docx`)

Source: INGENIOUS Great Basin Regional Dataset Compilation (doi:10.15121/1881483, CC BY 4.0),
"Earthquake Density Models.zip".

- Earthquakes from the ANSS ComCat catalog, 2003-2020, depth <= 30 km, magnitude >= 2.0.
- Events are split into **independent** (main shocks) and **dependent** (clustered events such
  as aftershocks) with the Zaliapin et al. cluster analysis, threshold alpha = 0.05, 0.1 or 0.15.
- Rate density at each midpoint of the strain-rate grid: the N nearest events (N = 50, 100 or
  200) are weighted by w = 1 - r^2 / rmax^2, summed, and divided by the time span and by the
  area pi * [(1 - sum(w) / N) * rmax]^2.
- **Name decoding:** `deq` = dependent events, `ieq` = independent events, `n100` = N = 100
  nearest events (not a 100 km radius), `a15` = alpha = 0.15. The band descriptions in the
  GeoTIFF ("Distance to earthquake", "n=100km radius") are wrong.
- **The extreme tail of `deq` is physical, not a fill value or an error:** when the N events are
  tightly clustered around a grid point (aftershock sequences, swarms), rmax is small, the area
  term is tiny and the density explodes. Dependent events are clustered by definition, hence
  the tail; independent events are not, hence the much smaller maximum of `ieq`.
- **Blocky look explained:** values are computed on the (coarse) strain-rate grid and then
  regridded, like the geodetic bands they correlate with.
- **Limits:** only 2003-2020 seismicity, so quiet faults get low values; some areas are excluded
  from the catalog (e.g. Long Valley, deep Sierra Nevada events), which may lower the values
  near them. Units of the rate density are not stated in the document.
- **Consequences:** regional context only, as before. No change for tree models. For neural
  networks use log1p, which suits a density spanning several orders of magnitude.

## Open issues

- Notebook figures were committed once (commit `ae59fac`). Clean the history before making
  the repository public.

- With 5 km blocks, 28 % of fault pixels lie in a block assigned to another fold (a neighbourhood whose other faults may be visible). No visible fault is within 300 m (package rule) and the effect is included in the CV distances, but keep it in mind.
- The ceiling assumes new faults are equally likely anywhere. If experts favoured poorly mapped areas, the real exam could be harder (covered by the 10 km control). Final check: CV vs public leaderboard ranking after ≥ 3 submissions.

## Use of generative AI

The challenge rules require disclosing it. Claude (Anthropic) was used for: reading and
summarising the rules, planning, the initial project structure and code (`metric.py`,
`io.py`, `cv.py`, `features.py`, `packages.py`, `folds.py`, `practice.py`, `baselines.py` and their tests), the design of the spatial validation, the validation notebooks (04-06), reviewing the reference solution, the
exploration notebooks (01-03) and their interpretation, the metric validation against the
official example, and this log. All code is reviewed by the author.
