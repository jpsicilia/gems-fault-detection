# Use of generative AI

This file discloses how generative AI was used in this repository.

## Claude (claude.ai, Anthropic): throughout the project

Claude was used throughout the project, both as a teacher and as the author of most of the code:

- design of the spatial validation (fault packages, blocks, folds, the 1/5/10 km practices);
- the modules in `src/gems/`, the scripts in `scripts/`, the generators of the notebooks, and the
  unit tests in `tests/`;
- drafting `docs/log.md`, including the rules and expectations written before each experiment and
  submission.

## What the author did

- Ran everything: locally on a laptop, in Google Earth Engine (terrain exports) and on Kaggle (U-Net
  training and inference).
- Reviewed the results.
- Made the decisions, for example: the 20 m U-Net (v7b) instead of a 100 m one; the four
  adjustments to plan v2; running both U-Net variants ("with everything" and cross-fitting) on
  the full CV.
- Uploaded the submissions.
- Kept the project organised, in Notion and in this repository.

## Claude Code: close-out

Claude Code was used for the close-out: rewriting `README.md`, writing a `CLAUDE.md` working file
(removed in the final clean-up) and this statement, and reviewing the log.

In December 2026, after the final result, it was used again to audit the repository and add the licence, citation,
`AGENTS.md` (with a new one-line `CLAUDE.md`), versioned folds and results, reproduction notes, CI checks and
lockfile. No model, result or past rule changed.

## How decisions were made

Model and submission decisions followed rules written in `docs/log.md` before the results were
seen. The final submission (R10) was chosen with a local spatial CV rule written before its run
(notebook 28), not with the public leaderboard.

## Labels and data

- No generative AI was used to label data. No hand labelling was done either: it was planned
  and dropped for lack of time.
- No external data were used as model inputs apart from the USGS 3DEP 10 m DEM (public domain),
  via Google Earth Engine. For a one-time check of that DEM's provenance
  (`scripts/check_dem_provenance.py`), one USGS 3DEP 1 m lidar tile
  (`USGS_1M_11_x42y427_NV_WestCentral_EarthMRI_2020_D20.tif`, picked from the download links in
  `tnm_items.json`, a file provided with the competition data) was downloaded, and the current
  USGS 1/3 arc-second tile(s) covering the test window were read remotely without being saved.
  Neither was used as a model input.
