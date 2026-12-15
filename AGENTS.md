# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this project is

Geological fault detection for the GEMS Prize Challenge (U.S. DOE / DrivenData) in the GeoDAWN region: predict
unmapped faults on a 100 m grid, scored with a distance-weighted Tversky index (DTI). The competition is over.
Results and decisions are in `docs/log.md`, not here.

## Working principles

- Make the smallest change that solves the task. Do not refactor, rename or reformat code you were not asked to touch.
- Do not invent facts. Label claims as Fact, Estimate, Inference or Hypothesis and verify them against primary
  sources. If something cannot be verified, ask the author.
- Do not install, upgrade or remove packages without asking.
- The whole repository is in English.

## Commands

- `make install`: editable install with the dev tools, plus the pre-commit hooks
- `make lint`: ruff check and format check
- `make test`: full test suite; needs no competition data (the U-Net tests are skipped without torch)

CI runs `make lint` and `make test` on Python 3.11, 3.12 and 3.13.

## Architecture

- `src/gems/`: reusable code
  - `metric.py`, `io.py`: the DTI; reading rasters and writing submissions
  - `packages.py`, `folds.py`, `practice.py`, `crossfit.py`: spatial validation
  - `featurize.py`, `linearity.py`, `terrain.py`, `hgm.py`, `normalize.py`: features and inputs
  - `lgbm.py`, `unet.py`, `blend.py`: models and rank blend
  - `recipe.py`, `spacing.py`, `transforms.py`, `tips.py`: post-processing
- `scripts/`: Earth Engine exports, terrain checks, Kaggle packaging
- `notebooks/`: experiments in numeric order
- `tests/`: unit tests on small synthetic data
- `docs/log.md`: rules, results and decisions

## Scientific rules

- Write the hypothesis and the adoption rule in `docs/log.md` before each run. Record failures too.
- Never change past results, rules or expectations in the log or the notebooks. Add a dated entry instead.
- Validation hides whole fault packages. Never choose a model with the leaderboard.
- Use external data or weights only with a verified licence, and declare them in the README.

## Invariants

- Grid: EPSG:32611, 100 m, 3730 x 3292 pixels.
- Metric: 300 m radius, false positives weighted 0.2 and false negatives 0.8; known faults are excluded.
- Defaults in `gems.recipe`: suppression 1000 m, spacing 300 m, top 1 %. R10 passes 0.75 % explicitly; do not change
  the default, because notebook 28 asserts it.
- Folds: seed 42. `data/splits/package_folds.csv` must match what notebook 05 produces.

## Gotchas

- Write binary submissions with `fill="zero"`: `fill="nearest"` lit pixels that the recipe had turned off.
- Feature stacks take 2-4 GB each, and predictions are cached by tag in `data/interim/preds/`. A stale cache is reused
  silently.
- Notebooks 24-26 need a Kaggle GPU. Do not launch them without the author's approval.

## Data and security

- Never commit competition data, submissions, model weights, notebook outputs or credentials. Under `data/`, only
  `data/splits/` and the `.gitkeep` files are versioned.
- The Kaggle datasets contain competition data and must stay private.

## Commits

- Conventional Commits (feat, fix, docs, test, refactor, ci, chore, build), with a `Co-Authored-By:` trailer for the
  agent. Do not push or rewrite history without the author's approval.

## Responsibility

The author must be able to explain every line. After each task, summarise what changed and why in plain language.
