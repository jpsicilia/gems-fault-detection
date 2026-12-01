# CLAUDE.md

Personal learning and portfolio entry to the GEMS Prize Challenge (U.S. DOE / DrivenData): geological
fault detection in GeoDAWN, Nevada. Not prize-seeking; no eligibility attestation was made. The
competition closes on 2026-12-03 at 19:00 Brasília time. Experiments are over: only the wrap-up remains
(README, generative-AI disclosure, log review).

## Rules that are never broken

1. Never commit anything under `data/` (competition data, gitignored), large files, tokens or credentials.
2. Never change results, rules written beforehand, expectations or numbers in any notebook or in the
   log. Numbers come only from `docs/log.md` and the notebooks: never invent them or round them differently.
3. The whole repository is in English.
4. Pre-commit (ruff, ruff-format, nbstripout) modifies files on commit, so run `git add -A && git commit`
   twice. No commit or push without the author's approval.
5. Never rewrite git history or change the repository's visibility (it stays private).
6. Never run notebooks or scripts that download or upload data.

## Layout

```
src/gems/      package: metric, I/O, packages/folds/practice CV, features (bands, linearity, terrain,
               HGM), LightGBM, U-Net (torch), cross-fitting, rank blend, recipe (suppress + spacing + top 1 %)
tests/         unit tests per module, no competition data needed (CI: .github/workflows/tests.yml)
notebooks/     01-03 exploration · 04-07 validation design · 08-23 LightGBM v1-v5 + recipe + probes ·
               24-27 U-Net v7b + blend (R09) · kaggle_01 = third-party reference solution
scripts/       Earth Engine terrain exports, DEM/terrain checks, Kaggle packaging
config/        config.yaml: paths and parameters
docs/log.md    decisions, findings, forum clarifications, generative-AI use (source of all numbers)
data/          gitignored: raw/ (competition), submissions/ (R01-R09), interim/, external/, kaggle/
```
