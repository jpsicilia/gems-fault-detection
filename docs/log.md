# Project log

Experiments, submissions and decisions. The key comparison is local CV against the public
leaderboard: if both move together, the local CV can be trusted to pick the final submission.

## Experiments and submissions

CV = pooled DTI over the 5 folds of the practice (2026-10-07 decision). "—" = no CV (trained on all faults) or not
measured. Private = DTI on the private test set, recorded only for R08-R10 ("—" = not recorded).

| ID | What changed | CV 5 km | CV 10 km | Public | Private | Selected | Source |
|----|--------------|---------|----------|--------|---------|----------|--------|
| R01 | Reference U-Net (challenge's reference solution), raw | — | — | 0.0311 | — | until R05 | log 2026-11-10, 2026-11-18 (R08); notebook 11 |
| R02 | `distance_prior`, raw | 0.0107 | 0.0071 | 0.0050 | — | no | CV: notebook 11; public: log, finding notebook 07 |
| R03 | `slope_gradient`, raw | 0.0130 | 0.0130 | 0.0146 | — | no | CV: notebook 11; public: log, finding notebook 07 |
| R04 | `ones` (1 in the valid area), raw | 0.0119 | — | not submitted | — | no | notebook 07 |
| R05 | LightGBM v1 + recipe | 0.1500 | 0.1314 | 0.2095 | — | until R06 | log 2026-11-10 |
| R06 | LightGBM v4 + recipe | 0.1561 | 0.1414 | 0.2265 | — | until R07 | log 2026-11-11 |
| R07 | LightGBM v5a + recipe | 0.1660 | 0.1519 | 0.2257 | — | until R09 | log 2026-11-17, 2026-11-18 |
| R08 | Reference U-Net + recipe (diagnostic) | — | — | 0.1872 | 0.1490 | never | log 2026-11-18, 2026-12-14 |
| R09 | U-Net v7b with everything + LightGBM v5a, rank blend w = 0.5 + recipe | 0.1728 | 0.1675 | 0.2522 | 0.2428 | until R10 | log 2026-11-30, 2026-12-14 |
| R10 | U-Net v7b with everything + U-Net v7b cross-fitting + LightGBM v5a, rank blend 1/3 each + recipe with budget 0.75 % | 0.1834 | 0.1737 | 0.2682 | 0.2551 | **final** | log 2026-12-01, 2026-12-02, 2026-12-14 |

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

- **2026-11-09 · Practice confirmed: 5 km.** Pre-registered test: R03/R02 = 0.0146/0.0050 = 2.9 > 1.10. The 10 km control gets more weight (tie-break), and proximity-to-known-fault features are out of v1 (if tried later: computed per fold from visible packages only, and kept only if they win on 5 and 10 km). No leaderboard probing: the final choice is made with the local CV.
- **2026-11-09 · LightGBM v1 output: suppress < 1000 m from known faults + top 1 % binary.** Chosen on the CV (notebook 08). The suppression rule as written was ambiguous ("unless 300 m wins on all 8" did not say against what); the code compared 300 m with 0 m and picked 300 m. Corrected after the run to the stated intent (prefer 1000 m because the CV is optimistic about 300 m): 1000 m beats 300 m on 7/8 outputs (5 km) and 8/8 (10 km). Losses within 300 m are the same for both; the 300–1000 m band is measured honestly by the CV.

- **2026-11-10 · Spaced selection adopted: d 1000 m + r 300 m + top 1 %** (notebook 10, chosen on the CV). Binary submissions are written with `fill='zero'` (with `fill='nearest'`, `write_submission` leaked 92 lit pixels: 2 within 1000 m of known faults, pairs 100 m apart), and the budget is spent only on scored pixels (features exist and the reference is not NaN).
- **2026-11-10 · R05 selected on the leaderboard** instead of R01 (provisional; the final choice is made with the local CV before Dec 1).

- **2026-11-10 · Post-processing frozen: suppress < 1000 m from known faults + spacing 300 m + top 1 %.** d, r and x are stable on the CV (notebooks 09, 10, 12). From now on only the model is compared, always with this recipe, as lift over spaced random. Reference: best spaced random of notebook 10 (r 500 m, top 5 %: 0.0835 / 0.0879). LightGBM v1: 0.1500 / 0.1314 = 1.80× / 1.49×. Every new model also reports the mass within 1 km of visible faults against `hidden_share`.

### 2026-11-11 · v4 (linearity features) replaces v2

- Rule written before the run: v4 replaces v2 if it gains more than 3 % on 5 km and does not lose on 10 km.
- Result (frozen recipe, pooled DTI): 5 km 0.1503 → 0.1561 (+3.9 %), 10 km 0.1321 → 0.1414 (+7.1 %),
  1 km 0.1533 → 0.1582 (+3.2 %). **v4 replaces v2.**
- Before R06, a border check (notebook 16, no retraining): `nearest_fill` + 3 km filters can draw stripes
  perpendicular to the edge of the valid area. Rule written before: if v4/v2 in the > 10 km interior stays
  above 1.03 on 5 km and ≥ 1 on 10 km, the gain is not a border artefact; otherwise v4b (mask-aware
  filters + intensity features) comes first.
- R06 expectation, written before uploading: ≈ 0.22 (R05 × 1.04–1.07); a difference with R05 below 5 % is noise
  and does not change the decision.
- Next: ablation of the 3 km scale (drop it if 5 and 10 km fall less than 1 %).

### 2026-11-11 · Border check fails its rule on 5 km; v4b before R06

- Notebook 16 rule (> 1.03 on 5 km and >= 1 on 10 km in the > 10 km interior) fails on 5 km (1.0225); 10 km holds
  (1.061). Following the rule, no R06 yet.
- v4b = the same 48 linearity features with mask-aware filters (normalized convolution: G(value x mask) / G(mask),
  exact derivatives of the ratio, tensor averaged over valid pixels), + intensity (structure-tensor trace and
  |largest Hessian eigenvalue| per band and scale) = 72 features, + a coverage cut: NaN where less than 90 % of the
  effective window is inside the area. The cut was added after measuring, before any v4b result, that normalized
  convolution leaves about a third of the nearest-fill orientation bias at the edge (edge-cut noise, 3 km:
  cos 2θ -0.82 -> -0.27).
- Rule, written before: v4b replaces v4 if it does not lose more than 1 % on 5 km and on 10 km (it is cleaner), or if
  it wins. R06 = the winner between v4 and v4b, expectation ≈ 0.22.
- The nearest-fill notebook 16 printout said "likely a border artefact"; that wording was too strong for the result
  (see the finding) and was changed to report only the rule.

### 2026-11-11 · v4b does not replace v4; R06 = v4

- Notebook 18: v4b 0.1559 / 0.1397 / 0.1578 vs v4 0.1561 / 0.1414 / 0.1582. Rule (lose at most 1 % on 5 and 10 km)
  fails on 10 km (-1.3 %). v4 stays; R06 = v4 with the frozen recipe, expectation ≈ 0.22.
- Selection rule, written before the score: R06 >= 0.18 -> select R06; R06 < 0.18 -> keep R05 and investigate.
- Next: ablation of the 3 km scale on v4 (drop it if 5 and 10 km fall less than 1 %).

### 2026-11-11 · R06 selected on the leaderboard

- R06 (LightGBM v4 + frozen recipe) = 0.2265 vs R05 0.2095 (+8.1 %). Expectation written before: ≈ 0.22
  (0.218–0.224). Rule (R06 >= 0.18): R06 selected.

### 2026-11-17 · Plan v2; v5a replaces v4; the recipe keeps the current suppression

- Plan to the close (Notion), with four adjustments: tips practice with retraining (no leak); DEM provenance before
  reading v5a; hand labels reduced to 2 sessions (hard negatives, certain scarps) and only a secondary exam; U-Net in
  stages (1 fold first, "trained on all" vs cross-fitting by blocks, Kaggle data always private).
- Provenance: the Earth Engine 3DEP 10 m is the lidar version (rule corr curv30 ≥ 0.90 and slope30 ≥ 0.95 vs a 1 m
  EarthMRI_2020 tile: 0.985 / 0.997). v5a is read as exported; v5a' not needed; 1 m moved after the close.
- v5a (v4 + 27 terrain features from the 10 m DEM) replaces v4: 0.1660 / 0.1519 / 0.1649 (+6.3 / +7.4 / +4.2 %).
- Tips practice: end-aware suppression (B) doubles the score on continuations but loses 3.8 % on the main 10 km CV;
  by the rule the current suppression (A) stays.
- Next (Nov 19): v5b = v5a + HGM ridges (buried faults); rule: replaces v5a if > 3 % on 5 km and no loss on 10 km.

### 2026-11-18 · v5b does not replace v5a; R07 = v5a with the frozen recipe

- v5b (v5a + 16 HGM-ridge features on iso_grav_anom and rtp at 1 and 3 km): 0.1640 / 0.1509 / 0.1640 vs v5a
  0.1660 / 0.1519 / 0.1649. Rule (> 3 % on 5 km, no loss on 10 km) fails: v5a stays.
- R07 = v5a trained on all known faults + frozen recipe (current suppression). Expectation written before uploading:
  ≈ 0.24 (R06 0.2265 × 1.04–1.10 ≈ 0.236–0.249). Selection: R07 >= 0.85 × R06 = 0.1925 → select R07; otherwise keep R06
  and investigate.
- Stack writing order fixed in notebook 21: the feature names are written (atomically) before the stack gets its final
  name, after an interrupted run left a complete stack with an empty names file.

### 2026-11-18 · R07 selected; R08 probe (reference U-Net + recipe) before investing in v7

- R07 (v5a + frozen recipe) = 0.2257 vs R06 0.2265. Rule (R07 >= 0.1925): R07 selected; the choice is made with the CV.
- From now on, expectation ranges include the leaderboard noise (previous score × CV gain, ± 5 %).
- R08 = raw R01 (reference U-Net, 0.0311) + frozen recipe, a diagnostic never selected. Expectation ≈ 0.20 (0.10–0.25).
  Reading rule: >= 0.2257 strong support for v7; 0.15–0.2257 v7 as planned; < 0.15 v7 keeps only the 1-fold gate.

### 2026-11-18 · R08 probe read: v7 as planned; R07 stays selected

- R08 (raw reference U-Net R01 + frozen recipe) = 0.1872, inside the expectation (0.10–0.25). Reading rule
  (0.15–0.2257): v7 as planned. R08 has no CV and is not selected.

### 2026-11-18 · v7b: the 20 m U-Net (Pablo's choice), with the rules written before the run

- Pablo kept the 20 m U-Net of the plan (v7b) rather than a 100 m one. Inputs: four relief channels at 20 m
  (slope30, lap30, relief200, coh100; `gems.terrain.fine_features`) exported by Earth Engine as int16, clipped to the
  valid area + 2 km (`scripts/export_terrain_v7b.py`, checked against the local computation by
  `scripts/check_terrain_v7b_test.py`). A 20 m stem gives one descriptor per 100 m cell (footprint 260 m); the
  competition bands, the 27 v5a summaries and two masks enter at 100 m (bringing the geophysics to 20 m adds no
  information and multiplies the size by 25). Output at 100 m, the grid of the labels, the CV and the recipe.
- Own PyTorch U-Net (`gems.unet`), not the reference one: the input has two resolutions. Overlap-tile inference
  (each cell from the centre of one tile, so no averaging bug), global Gauss-rank normalisation stored as int8
  (`gems.normalize`), focal loss (gamma 2, alpha 0.25), cells next to a visible fault left out of the loss, early
  stopping only on visible faults of a held-out group.
- Notebook 24, on Kaggle with two private datasets (`scripts/package_v7b_kaggle.py`): fold 0 of the 5 km practice,
  "with everything" (1 model) against cross-fitting (5 models, groups aligned with the CV, `gems.crossfit`). Rules:
  gate = runs end to end with both variants scored; variant for the full CV = the higher DTI (within 5 % -> with
  everything); full CV + blend on Nov 24-26 only if the better variant reaches >= 0.5 x LightGBM v5a on that fold.
  Expectation: U-Net / LightGBM ~ 0.9 (0.6-1.2). Check: LightGBM v5a must reproduce 0.1660 on Kaggle.
- The next submission number is R09 (R08 was the probe of the reference U-Net).

### 2026-11-19 · v7b fold 0: the gate passes, the U-Net goes on to the full CV

- Notebook 24 ran end to end on Kaggle (T4, 33 min); LightGBM v5a reproduced 0.1660 there. Fold 0 of 5 km:
  LightGBM 0.1660, U-Net with everything 0.1593, cross-fitting 0.1669. Rule: better / LightGBM = 1.005 >= 0.5 ->
  full CV and blend. The variant rule (within 5 % -> with everything) picks with everything.

### 2026-11-30 · full CV of v7b: the rules pick with everything, and the blend with LightGBM becomes R09

- Notebook 25 (rules of 2026-11-19): cross-fitting won on 5 km (+6.7 %) but lost on 10 km (-2.4 %), so the
  variant is with everything; it loses to LightGBM on 5 km, so LightGBM stays the best single model; the blend
  with LightGBM at w = 0.5 (chosen on 5 km: 0.1728, +4.1 %) holds on 10 km (0.1675 vs 0.1519) -> R09.
- Deviation from the plan: experiments froze on 2026-11-28; R09 is built on 2026-11-30. Nothing new is tried:
  the rules of 2026-11-19 are applied to runs launched on 2026-11-25. Notebook 26 is rerun with
  `VARIANT = "with everything"` (its first run trained cross-fitting, before the 10 km verdict).

### 2026-11-30 · R09 = 0.2522 is selected

- R09 (U-Net with everything + LightGBM v5a, rank blend w = 0.5, frozen recipe) = 0.2522, +11.7 % over R07,
  inside the expectation (0.230-0.253). Rule R09 >= 0.1918 -> R09 selected, R07 unselected.

### 2026-11-30 · Hand labelling not done

- The two hand-labelling sessions of plan v2 (hard negatives, certain scarps; a secondary exam only) were not done.
  By plan v2's rule (in the plan, in Notion; not recorded in this log before), they were the first item to drop if
  time ran short.

### 2026-11-30 · Second deviation from the freeze: notebook 28, rules written before it runs

- Why: after R09 the two U-Net variants still win on different controls (cross-fitting on 5 km, with
  everything on 10 km), and the recipe was frozen with an older LightGBM. Both can be checked on the CV
  maps that already exist (notebooks 25 and 26), without training.
- Grid, fixed before any result (18 configurations): rank blends LightGBM / with everything /
  cross-fitting = 0.5/0.5/0 (B0 = R09), 0.5/0.25/0.25 and 1/3 each, times the recipes top 1 % (frozen),
  0.75 %, 1.25 %, 1.5 % at 300 m and 1 %, 1.25 % at 400 m; suppression stays at 1000 m. LightGBM +
  cross-fitting alone is left out: it was seen in notebook 25, where rule 1 rejected cross-fitting.
- Rule: a configuration replaces B0 with the frozen recipe only if it is more than 3 % above it on 5 km
  and not below it on 10 km; among those that pass, the highest on 5 km. None passes -> R09 stays and
  nothing is uploaded.
- At most one upload (R10). Expectation 0.2522 x (1 + g), g = mean CV gain over B0, range g +/- 5 points.
  R10 >= 0.2144 (0.85 x R09) -> select R10. Expected outcome: nothing passes.

### 2026-12-02 · R10 = 0.2682 is selected

- R10 (LightGBM v5a, U-Net with everything and U-Net cross-fitting, rank blend 1/3 each; recipe with budget
  0.75 %, spacing 300 m, suppression 1000 m) = 0.2682, +6.3 % over R09, inside the expectation (0.2646, range
  0.2520-0.2772). Rule R10 >= 0.2144 -> R10 selected, R09 unselected. Last upload; no more experiments.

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

### 2026-11-06 to 2026-11-10 · Validation design, first models and the recipe (notebooks 04-12)

- **Fault packages (notebook 04):** 3,199 8-connected pieces → 1,915 packages (1.67 pieces per package). Median 17 px, max 883. Largest package 1.4 % of fault pixels; top 10 7.5 %. No giant chains.
- **Distances (notebook 05):** floor (package → nearest package) median 0.50 km, p90 1.48 km; ceiling (any valid non-fault pixel → nearest fault) median 2.35 km, p90 6.89 km. CV medians: 1 km 0.60 · 2 km 0.67 · 5 km 1.20 · 10 km 2.20 · 20 km 4.30 km; 5 km p90 3.80 km, also between floor and ceiling. Folds hold 20 % of fault pixels each (186–187 blocks).

- **Practice-ranking test (notebook 07, 2026-11-09).** Public: R02 `distance_prior` 0.0050, R03 `slope_gradient` 0.0146. Slope/distance ratio: CV 1 km 0.85 · 5 km 1.21 · 10 km 1.83 · leaderboard 2.9. The real exam punishes proximity to known faults more than even the 10 km control (consistent with new faults favouring poorly mapped areas; one comparison only, public subset).
- **LightGBM v1 (notebook 08, 2026-11-09).** 19 bands × 6 features (raw, mean1k, mean3k, std1k, anom3k, grad), no labels involved. Raw DTI: 5 km 0.0166 · 10 km 0.0133 · 1 km 0.0205. With suppression at 1000 m + top 1 %: 5 km 0.0948 · 10 km 0.0728 · 1 km 0.1123. Without suppression the model paints halos: within 1 km of visible faults it puts 55 % of its mass vs 16 % of the truth (5 km, 3.4×; 10 km 6.0×). "All or nothing" holds only with suppression. Fair comparison with baselines under the same post-processing: notebook 09.

- **Spaced selection (notebook 10, 2026-11-10).** Chain on 5 km: raw slope 0.0130 → random + suppression + budget 0.0657 → random spaced 0.0835 → LightGBM spaced 0.1500 (10 km 0.1314). LightGBM lift over spaced random: 1.80× (5 km), 1.49× (10 km), up from 1.44× / 1.01× without spacing. r = 300 m is best for top 1 % on all three practices. Idealised optimum (darts on a straight fault) is 600 m; the data prefer 300 m (LightGBM) to 500 m (random) because packages are short and lit pixels are not exactly on the faults.
- **R05 public 0.2095 (2026-11-10).** CV 0.150 / 0.131. Expectations: above R03 (14×) and R01 (6.7×) as expected; above the expected range 0.08–0.14 (LB/CV = 1.40 vs 1.12 for slope_gradient). The CV ranks the three comparable submissions like the leaderboard (R02 < R03 < R05) but is pessimistic in absolute terms. Causes cannot be separated: new faults farther from known ones, a different truth density in the public subset, training on 100 % of the faults, public-subset noise.

- **Suppression with spacing (notebook 12, 2026-11-10).** d stays at 1000 m: 1500 m beats 1000 m on 0/9 outputs (5 km) and 7/9 (10 km). Best d for r 300 + top 1 %: 1000 m on 5 and 1 km, 1500 m on 10 km (+5 %; −6 % on 5 km), within one grid step. The 1.92× / 1.58× lift printed there is against random restricted to x ≤ 2 %; the fair lift is notebook 10's 1.80× / 1.49×.

### 2026-11-11 · Linearity features: first real model gain (notebook 15)

- 48 features: structure-tensor coherence, orientation (sin 2θ, cos 2θ) and signed Hessian ratio at 300 m,
  1 km and 3 km on det_elev, iso_grav_anom, rtp and depth_to_base_surf. Stack: 143 features.
- Lift over the best spaced random: 1.87× (5 km), 1.61× (10 km).
- Linearity features carry 28.7 % of the total gain; by scale 300 m 6.7 %, 1 km 7.6 %, 3 km 14.4 %.
  Second feature overall: `det_elev__lin300_coh` (escarpments). At 3 km, mostly orientation.
- Excess mass within 1 km of visible faults rose slightly (5 km: 3.31 → 3.48); the recipe's suppression removes it.
- Open question: is the 3 km orientation geology or an artefact of `nearest_fill` at the edge of the valid area?

### 2026-11-11 · v4's gain holds in the interior (notebook 16)

- The gain holds in the interior on 10 km and shrinks on 5 km; there is no evidence that it depends on the edge.
- v4/v2: 5 km 1.039 (all) -> 1.032 (> 3 km from the edge) -> 1.023 (> 10 km); 10 km 1.071 -> 1.066 -> 1.061.
- Lit pixels within 3 km of the edge: v2 0.097, v4 0.094, area 0.091 (10 km band: 0.314, 0.308, 0.310). v4 does not
  lean on the edge.

### 2026-11-11 · The mask-aware version leans on the edge, v4 does not (notebook 18)

- v4b lights 11.4 % of its pixels within 3 km of the edge (v4 9.4 %, area 9.1 %) and gains less in the > 10 km
  interior (vs v2: v4b 1.009 / 1.035, v4 1.023 / 1.061). Likely cause, not tested: the NaN band of the coverage cut
  marks "near the edge". Supports notebook 16: v4's gain does not depend on the edge.
- Intensity features (tensor trace, |largest Hessian eigenvalue|) take 15 % of the gain but add no score: redundant
  with std1k and grad. v4b changed two things at once, so the separate effect of each is unknown.

### 2026-11-11 · R06 = 0.2265: the linearity gain transfers to the leaderboard

- +8.1 % over R05, above R05's noise band (0.199–0.220). Closer to the 10 km practice gain (+7.1 %) than to 5 km
  (+3.9 %): consistent with the real exam behaving like the hard practice (third such sign; one score, weak evidence).
- The CV ranks submissions like the leaderboard (R06 > R05 > R03 > R02) and stays pessimistic in absolute values.

### 2026-11-17 · Lidar terrain at 10 m is the biggest single gain so far; continuations are a blind spot

- v5a: +6.3 % (5 km), +7.4 % (10 km) over v4; lift 1.99× / 1.73× over spaced random. Holds in the interior (> 10 km
  from the edge: 1.053 / 1.068) and does not lean on the edge. Top feature: coherence of the 10 m relief at 300 m (max
  per cell). Cumulative since v2: +10 % (5 km), +15 % (10 km).
- Tips practice (161 packages ≥ 6 km, last 2 km at each end hidden, retrained): 64 % of tip pixels lie within 1000 m
  of the visible core, so the current suppression removes them; end-aware suppression doubles the tips score (0.027 →
  0.056) but costs 0.9 % / 3.8 % on the main CV. The main CV cannot contain continuations and the tips practice
  contains nothing else: the real share is unknown.
- The DEM check (one EarthMRI_2020 tile) found the Earth Engine 3DEP 10 m to be lidar-derived (RMSE 0.56 m, 96 % of
  the fine relief); the 2021 projects were not checked.

### 2026-11-18 · The CV can only reward what its labels hold

- HGM ridges (edges of buried bodies, Blakely and Simpson 1986) take 4.4 % of the gain and add no score. The known
  faults are mostly surface-expressed Quaternary faults, so the CV can neither reward buried-fault features nor, as the
  tips practice showed, continuations of known faults. Both are possible parts of the real exam whose share is unknown.

### 2026-11-18 · R07 = 0.2257: the first CV gain that does not show on the leaderboard

- CV +6.3 % (5 km) / +7.4 % (10 km) over v4, leaderboard −0.4 % (within the ±5 % noise band). Either noise of the
  public subset or a gain specific to the CV's scarp-expressed faults. The CV still orders R02 < R03 < R05 < R06; R07 and
  R06 are tied on the leaderboard.

### 2026-11-18 · R08 = 0.1872: the recipe works on a U-Net too, and the U-Net picks different places

- ×6.0 over the raw R01 (0.0311), close to the ×6.4 measured on the CV for LightGBM: the post-processing transfers
  across model types.
- Only 52 % of R08's picks lie within 300 m of R07's: the two models disagree on half the places, a reason to expect a
  blend to help (to be measured on the CV).

### 2026-11-19 · v7b fold 0: a U-Net on par with LightGBM, cross-fitting looks better, and the blend gains

- The first U-Net already matches LightGBM v5a on fold 0 (1.005 x with cross-fitting), untuned.
- Cross-fitting beats with everything on DTI (+4.8 %, inside the noise margin), on the ranking of the hidden
  faults (AP 0.0207 vs 0.0173) and on the probability they get (1.66 vs 1.52 x the far-area mean): the pattern
  that memorising the hidden faults as 0s would produce. One fold, one seed.
- Blend (information only) with LightGBM at w = 0.5: 0.1801 (+8.5 %); the weight must come from the full CV.
- Early stopping is noisy (best epochs 6-26); a decaying learning rate or weight averaging would smooth it.

### 2026-11-30 · v7b on the full CV: the U-Net helps in a blend, and 10 km reverses the variant

- The untuned U-Net is on par with LightGBM (0.97-1.08 x) and the rank blend gains +4 % (5 km) and +10 %
  (10 km) over LightGBM alone: the two models see different things.
- Cross-fitting won every 5 km fold but lost on 10 km, driven by one fold (0.1247). The memorising hypothesis
  had support on 5 km, not on 10 km: with bigger blocks the U-Net varies a lot from fold to fold. Writing the
  rule before the 10 km run kept us from choosing the variant that loses on the hard control.
- Notebook 26 (cross-fitting on all known faults): best epochs {25, 11, 7, 30, 14}, validation AP 0.074-0.120
  for a fault share of ~0.012 per group (6-10 x chance), more than in the CV (~5-6 x).

### 2026-11-30 · R09 = 0.2522: the blend's CV gain shows on the leaderboard

- +11.7 % over R07 on the leaderboard against +4.1 % (5 km) and +10.3 % (10 km) on the CV: the hard control
  predicted the leaderboard better again (as for R06). R07's CV gain had not shown; this one did.
- R09 keeps most of R07's places (81 % of its picks within 300 m of R07's) and changes about a fifth: what the
  U-Net adds is a different ranking, not a different map.

### 2026-12-01 · Notebook 28: the three-way blend and a smaller budget pass the rule

- Checks passed: notebook 25 reproduced; B0 on the final maps gave back R09 exactly; the R10 file is valid.
- 4 of 17 challengers passed (> 3 % on 5 km, not below on 10 km). Winner B2 · 0.75 %/300: 0.1834 / 0.1737
  (+6.1 % / +3.7 % over B0); all 5 folds of 5 km, 3 of 5 on 10 km.
- Two gains: the three-way blend alone passes with the frozen recipe (+3.4 % / +2.9 %), and the budget of
  0.75 % adds the rest. Larger budgets (1.25 %, 1.5 %) and spacing 400 m lose for every blend.
- Leaderboard +6.3 % (0.2682), between the two controls and close to the 5 km gain; the budget change, the
  riskier part, transferred.

### 2026-12-14 · Final result on the private test set

- Source: DrivenData GEMS submissions page, checked 2026-12-14.
- R10 (selected, id-333056): public 0.2682, private 0.2551. Final rank #76 (leaderboard as of 2026-12-14; #256
  on the public board).
- R09 (id-332579): public 0.2522, private 0.2428.
- R08: public 0.1872, private 0.1490.
- Choosing R10 with the CV also held on the private test (+5.1 % over R09); the order R10 > R09 > R08 is the
  same as on the public board, and R10 > R09 as on the CV (R08 has no CV).

### 2026-12-15 · Final rank is now #77

- Source: DrivenData GEMS submissions page, checked by the author on 2026-12-15. The scores of R10 did not change
  (public 0.2682, private 0.2551); the rank moved from #76 (2026-12-14) to #77.

## Forum clarifications

### 2026-10 · Scoring and submissions (staff answers; undated in the original)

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

### 2026-11-17 · Forum: labels, new-fault definition, scoring

- Hand-labeling is permitted if the labels are saved and provided on request (thread 11543, Oct 1). Review of
  code-generated candidates by a generative-AI model is also allowed if declared (rules 3.2); reproducibility is
  assessed case by case at finalist verification (3.5).
- Eligibility requirements apply to all competitors, and all attest compliance. This project is personal learning,
  not prize-seeking: no eligibility attestation will be made.
- The organizers do not disclose the sources or fault types behind the test faults. In phase 2 the test set is updated
  by expert review of all phase 1 submissions.
- "New fault" = any fault pixel not already in USGS/INGENIOUS, including continuations beyond a known fault's end,
  splays and parallel strands. Our recipe suppresses everything within 1000 m of known faults, and the CV hides whole
  packages, so it cannot measure lost continuations: a blind spot to test with a "tips" practice.
- Leaderboard score pools TP/FP/FN over all public-test pixels into one Tversky index (same as our CV); private
  leaderboard the same; final re-evaluation on the whole GeoDAWN area.

### 2026-11-21 · Final round: how the expert panel uses the submissions (thread 11611)

- The panel decides how to review and which candidates to look at; no more detail is shared. Probability
  values are used in scoring through the published metric.
- Evidence used by the experts: nothing beyond the problem description.
- A fault already on a published geologic map but not in USGS/INGENIOUS can be added to the Phase 2 labels if
  the experts verify it; the excluded USGS/INGENIOUS set stays the same (our 1 km suppression stays right).

## Open issues

- Notebook figures were committed once (commit `ae59fac`). Clean the history before making
  the repository public.

- With 5 km blocks, 28 % of fault pixels lie in a block assigned to another fold (a neighbourhood whose other faults may be visible). No visible fault is within 300 m (package rule) and the effect is included in the CV distances, but keep it in mind.
- The ceiling assumes new faults are equally likely anywhere. If experts favoured poorly mapped areas, the real exam could be harder (covered by the 10 km control). Final check: CV vs public leaderboard ranking after ≥ 3 submissions.

- Final round: labels are expanded by experts from all submissions. A pattern of spaced dots proposes fewer credible traces than lines; consider before the final choice.

## Use of generative AI

The challenge rules require disclosing it. Claude (Anthropic) was used for: reading and
summarising the rules, planning, the initial project structure and code (`metric.py`,
`io.py`, `cv.py`, `features.py`, `packages.py`, `folds.py`, `practice.py`, `baselines.py`, `featurize.py`, `lgbm.py`, `transforms.py`, `spacing.py` and their tests), the design of the spatial validation, the validation, modelling and submission notebooks (04-12), reviewing the reference solution, the
exploration notebooks (01-03) and their interpretation, the metric validation against the
official example, and this log. All code is reviewed by the author.

Superseded by AI_USE.md (2026-11-30), which covers the whole project.
