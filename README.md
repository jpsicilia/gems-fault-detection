# gems-fault-detection

Geological fault detection for the
[GEMS Prize Challenge](https://gems.drivendata.org) (U.S. DOE / DrivenData), in the
GeoDAWN region of western Nevada and eastern California.

## What this is

A personal learning project and portfolio piece. It does not compete for a prize: no
eligibility attestation was made. The emphasis is on honest spatial validation and on
recording every decision, including the ones that did not work, in [`docs/log.md`](docs/log.md).

## Problem and metric

Predict faults that are not yet mapped, on a 100 m grid (3730 × 3292 pixels, EPSG:32611), from 19
geophysical bands provided by the challenge (magnetics, gravity, conductivity, strain rate,
elevation, seismicity). Known faults (USGS/INGENIOUS) are given and are excluded from scoring: only
new faults count. The metric is a distance-weighted Tversky index (DTI): predictions within 300 m
of a new fault earn partial credit, with false positives weighted 0.2 and false negatives 0.8.

## Approach

```mermaid
flowchart LR
    B[19 competition bands, 100 m] --> L[LightGBM v5a]
    D[USGS 3DEP 10 m DEM] --> T1[27 terrain features, 100 m] --> L
    D --> T2[4 relief channels, 20 m] --> U1[U-Net v7b with everything]
    T2 --> U2[U-Net v7b cross-fitting]
    B --> U1
    B --> U2
    T1 --> U1
    T1 --> U2
    L --> R[Rank blend, 1/3 each]
    U1 --> R
    U2 --> R
    R --> P[Recipe: suppress within 1000 m of known faults, top 0.75 %, 300 m spacing]
    P --> S[R10]
```

1. **Spatial validation ("practice exam").** Known faults are grouped into packages (pieces whose
   pixels are ≤ 300 m apart), packages go to square blocks, and blocks are dealt into 5 folds. Each
   fold hides its packages; the model predicts the whole map and one pooled DTI is computed. 5 km
   blocks are the main practice, 1 km (easy) and 10 km (hard) are controls. The block size was
   fixed by a rule on CV distances, before looking at model error.
2. **Frozen post-processing ("recipe").** Suppress everything within 1000 m of a known fault, keep
   the top 1 % of scored pixels, with at least 300 m between picks. Chosen on the CV (notebooks
   08-12) and frozen on 2026-11-10. After that only the model changed, except the budget: notebook 28
   lowered it from 1 % to 0.75 % (rules written before the run).
3. **LightGBM v1 → v5a.** v1: 19 bands × 6 features (raw value,
   local means and spread, anomaly, gradient). v4: + 48 linearity features
   (structure tensor and Hessian at 300 m, 1 km, 3 km). v5a: + 27 terrain features from the USGS
   3DEP 10 m DEM, computed in Google Earth Engine. Variants that failed their rule (v4b mask-aware
   filters, v5b gravity/magnetic ridges) were dropped.
4. **U-Net v7b.** Four relief channels at 20 m (from 3DEP) plus the competition bands, the v5a
   terrain summaries and two masks at 100 m; output at 100 m. Two training variants were compared:
   one model "with everything" (all visible faults) against cross-fitting (5 models on groups
   aligned with the CV folds). The rules picked "with everything".
5. **Rank blend.** U-Net and LightGBM v5a ranks averaged with weight 0.5 (chosen on 5 km, checked
   on 10 km), then the frozen recipe (R09).
6. **Three-way blend and a smaller budget.** Notebook 28 scored a grid fixed before any result, on
   the CV maps that already existed (nothing was trained): LightGBM v5a, U-Net v7b with everything
   and U-Net v7b cross-fitting at 1/3 each, with the recipe's budget at 0.75 % instead of 1 %
   (spacing 300 m and suppression 1000 m unchanged) (R10).

## Results

Public leaderboard DTI, private test DTI and local CV (pooled DTI over 5 folds). CV is not available
for R01 and R08 (both use the reference U-Net, trained on all faults). The private score was recorded
only for R08-R10.

**Final result:** private 0.2551, rank #77 (leaderboard checked 2026-12-15), with the selected submission R10.

![Score of each submission: the public leaderboard rises from 0.0311 (R01) to 0.2682 (R10), above the local CV from R05 on](docs/figures/results.png)

R01 and R08 have no CV. The figure is made by `scripts/plot_results.py` from the scores below.

| ID | Submission | CV 5 km | CV 10 km | Public | Private |
|----|------------|---------|----------|--------|---------|
| R01 | Reference U-Net (challenge's reference solution), raw | — | — | 0.0311 | — |
| R02 | Distance to known faults, raw | 0.0107 | 0.0071 | 0.0050 | — |
| R03 | Slope gradient, raw | 0.0130 | 0.0130 | 0.0146 | — |
| R05 | LightGBM v1 + recipe | 0.1500 | 0.1314 | 0.2095 | — |
| R06 | LightGBM v4 + recipe | 0.1561 | 0.1414 | 0.2265 | — |
| R07 | LightGBM v5a + recipe | 0.1660 | 0.1519 | 0.2257 | — |
| R08 | Reference U-Net + recipe (diagnostic, never selectable) | — | — | 0.1872 | 0.1490 |
| R09 | U-Net v7b with everything + LightGBM v5a, rank blend w = 0.5 + recipe | 0.1728 | 0.1675 | 0.2522 | 0.2428 |
| **R10** | **U-Net v7b with everything + U-Net v7b cross-fitting + LightGBM v5a, rank blend 1/3 each + recipe with budget 0.75 % (selected, final)** | **0.1834** | **0.1737** | **0.2682** | **0.2551** |

The same table, plus R04, is in [`results/submissions.csv`](results/submissions.csv) (empty = not available).

R04 (a constant map) was prepared as a scale reference but not submitted, to avoid probing the
leaderboard.

## What I learned

- **Post-processing carried most of the score.** Without suppression the model painted halos
  around known faults (55 % of its mass within 1 km of visible faults vs 16 % of the truth). Even
  random picks with suppression and spacing beat the raw slope baseline (0.0835 vs 0.0130 on 5 km).
  The recipe transferred across model types (×6.0 on the reference U-Net).
- **The hard control predicted the leaderboard best.** The leaderboard punished proximity to known
  faults more than even the 10 km practice, and the leaderboard gains of R06 and R09 followed the
  10 km CV more than the 5 km CV.
- **The CV ranks, but is pessimistic.** It ordered submissions like the leaderboard, with lower
  absolute values. R07's CV gain (+6–7 %) did not show on the leaderboard (−0.4 %, within noise).
- **What the model sees matters most.** Linearity features were the first real model gain; the 10 m
  lidar terrain was the biggest single gain.
- **The CV can only reward what its labels hold.** The known faults are mostly surface-expressed
  Quaternary faults, so the CV can reward neither buried-fault features (gravity/magnetic ridges)
  nor continuations of known faults (in a tips practice, 64 % of tip pixels lay within 1000 m of
  the visible fault, where the recipe suppresses). Their share in the real test is unknown.
- **Different models pick different places.** Only 52 % of the picks of the reference U-Net with the
  recipe (R08) lay within 300 m of those of LightGBM v5a (R07).
- **Blending the U-Net v7b with LightGBM helped.** The rank blend gained +4.1 % (5 km) and +10.3 %
  (10 km) on the CV over LightGBM v5a alone, and +11.7 % on the leaderboard (R09 vs R07).
- **Writing the rule before the run paid off.** Cross-fitting won every 5 km fold but lost on
  10 km; the rule, written before the 10 km run, kept the variant that loses on the hard control
  out of the R09 submission.
- **The three-way blend and a smaller budget added a little more (notebook 28).** The three-way
  blend passed its rule on its own with the frozen recipe (+3.4 % / +2.9 % over R09's configuration
  on 5 km / 10 km); the budget of 0.75 % added the rest (+6.1 % / +3.7 %). On the leaderboard R10
  gained +6.3 %, between the two controls and close to the 5 km gain: the budget change, the
  riskier part, transferred.

## Protocol

- Every comparison has a rule written in the log before its result (what replaces what, and by
  how much).
- Every submission has an expectation and a selection rule written before it is scored.
- No leaderboard probing: the final choice is made with the local CV.
- Deviations are recorded in the log:
  - Notebook 08 (2026-11-09): the suppression rule was ambiguous ("unless 300 m wins on all 8" did
    not say against what) and the code compared 300 m with 0 m; after the run it was corrected to
    the stated intent, preferring 1000 m, which beats 300 m on 7/8 outputs (5 km) and 8/8 (10 km).
  - Notebook 16 (2026-11-11): a printout said "likely a border artefact", wording too strong for
    the result; it was changed to report only the rule.
  - 2026-11-30: R09 was built two days after the planned experiment freeze (2026-11-28), by
    applying the rules of 2026-11-19 to runs launched on 2026-11-25; nothing new was tried.
    Notebook 26 was rerun with the "with everything" variant, because its first run had trained
    cross-fitting before the 10 km verdict.
  - Notebook 28 (2026-11-30): a second deviation from the freeze, recorded in the log. A small
    grid of blends and recipe budgets on the existing CV maps, with the grid, the rule, the
    expectation and at most one upload (R10) written before the run.

## Data and reproducibility

- **Competition data are not included.** After registering, download them from the challenge's
  data page into `data/raw/` (file names in `config/config.yaml`). Everything under `data/` is
  gitignored except the folds.
- **Folds:** [`data/splits/package_folds.csv`](data/splits/package_folds.csv) gives the fold of each fault package
  in the 1, 5 and 10 km practices (seed 42). It holds only package numbers and folds, no locations; the numbering is
  the one notebook 05 rebuilds from the competition data.
- **External data:** only the USGS 3DEP 10 m DEM (public domain), exported from Google Earth Engine
  by `scripts/export_terrain_v5a.py` and `scripts/export_terrain_v7b.py` (needs an Earth Engine
  account) and checked against a local computation by the `scripts/check_*` scripts. No NBMG data
  were used.
- **Kaggle:** notebooks 24-26 (U-Net) run on Kaggle (GPU T4) with two private datasets built by
  `scripts/package_v7b_kaggle.py`; they stay private because they contain competition data.
- **Reference solution:** R01 and R08 use the challenge's reference solution,
  [drivendataorg/gems-prize-reference-solution](https://github.com/drivendataorg/gems-prize-reference-solution)
  (not included here: its repository has no license file).
- **Notebooks** run in numeric order: 01-03 exploration, 04-07 validation design, 08-23 LightGBM,
  recipe and probes, 24-27 U-Net and blend, 28 three-way blend and recipe budget. Reusable logic
  lives in `src/gems/`. Submissions R01-R10 are written to `data/submissions/` (gitignored).
- **Tests** need no competition data:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install          # pip install -e ".[dev]" + pre-commit hooks
make test             # the U-Net tests are skipped without torch
pip install -e ".[unet]"   # optional: torch, for gems.unet and its tests
```

- **Exact versions:** `uv.lock` records the package versions of the author's laptop environment, installed on
  2026-10-07; `uv sync --extra dev` recreates it. It does not cover `earthengine-api` (needed by the export scripts)
  or the Kaggle environment, where the U-Net was trained.

## Reproducing R10

Run from the repository root, in this order. Times marked "measured" come from the recorded runs; "estimated"
ones were written in the notebooks before running; "—" means not recorded. Except for the Earth Engine and Kaggle
steps, everything ran on a laptop.

| Step | Run | Output | Time |
|------|-----|--------|------|
| 1 | Download the competition data into `data/raw/` | 19-band raster, known faults, example submission | — |
| 2 | `scripts/export_terrain_v5a.py --mode full`, then `scripts/export_terrain_v7b.py --mode full` (Earth Engine; see the usage notes in each script) | terrain at 100 m and 20 m in `data/external/` | — |
| 3 | Notebook 05 | fold plans in `data/interim/` | — |
| 4 | Notebooks 08, 13, 15 and 19 | LightGBM v1, v2, v4 and v5a: feature stacks and CV maps | 15: 38 min, 19: 17 min (measured) |
| 5 | Notebooks 11, 17 and 22 | R05, R06, R07 and the full LightGBM v5a map | 17 and 22: 1 min each (measured) |
| 6 | `scripts/package_v7b_kaggle.py`, then upload both folders to Kaggle as private datasets | U-Net inputs and code | — |
| 7 | Notebook 25 on Kaggle (GPU T4), once per practice (5 km and 10 km); download to `data/interim/v7b/cv/` | U-Net CV maps | 2 h 45 min and 1 h 43 min (measured) |
| 8 | Notebook 26 on Kaggle (GPU T4) with `VARIANT = "with everything"` (the committed value is `"cross-fitting"`); download to `data/interim/v7b/final/` | both final U-Net maps | — |
| 9 | Notebook 27 | R09, used as a check by notebook 28 | — |
| 10 | Notebook 28 | **R10** in `data/submissions/` | 15-30 min (estimated) |

SHA-256 of the author's local R10 file, `R10_blend_lgbm033_all033_cf033_s1000_r300_top0p75.tif`:

```
fe3c56e5d52aafb28e3a87cf1b29f60ca9082e123731a56eaa0d65f3f6916136
```

The U-Net was trained on a GPU, so a full rerun may not give a byte-identical file. Without the trained maps,
which are not published, steps 7 and 8 are needed.

## Repository structure

```
src/gems/      reusable code: metric, spatial validation, features, models, blend, recipe
notebooks/     experiments in numeric order, saved without outputs
scripts/       Earth Engine exports, terrain checks, Kaggle packaging, results figure
tests/         unit tests; no competition data needed
docs/          log.md (rules, results and decisions) and figures
results/       submission scores (CSV)
data/splits/   fold of each fault package; everything else under data/ stays local
config/        data file names and main parameters (notebooks 01-03)
```

## Citation and licences

- To cite this repository, use [`CITATION.cff`](CITATION.cff).
- The code is released under the [MIT licence](LICENSE). It does not cover the competition data, which are
  not included and follow the challenge's own rules.
- The USGS 3DEP elevation data are in the public domain and are not included either.

## Use of generative AI

See [AI_USE.md](AI_USE.md).
