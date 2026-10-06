# gems-fault-detection

Geological fault detection for the
[GEMS Prize Challenge](https://gems.drivendata.org) (U.S. DOE / DrivenData), in the
GeoDAWN region of western Nevada and eastern California.

**Status:** in progress. The repository is private while the competition runs.

## Approach

- Faults are predicted at 100 m from the geophysical stack provided by the challenge
  (magnetics, gravity, conductivity, strain rate, elevation, seismicity).
- Known faults are incomplete: an unmapped pixel is not a confirmed non-fault. The
  modelling treats this as a positive-unlabeled problem.
- Validation is spatial. Random pixel splits leak information between neighbouring
  pixels, so model selection uses spatial blocks now and, later, the area of
  applicability (AOA) and kNNDM from [mapvalid](https://github.com/jpsicilia/mapvalid).

## Data

The challenge data are not included. After registering, download them from the
challenge's data page into `data/raw/` and check the file names in
`config/config.yaml`.

## Setup (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make test
```

## Layout

```
src/gems/      package code (metric, I/O, CV, features, models)
tests/         unit tests, no competition data needed
notebooks/     exploration only; logic lives in src/
config/        all paths and parameters
docs/          submission log and decisions
```

## Use of generative AI

The challenge rules require disclosing the use of generative AI. Parts of the
project scaffolding and code were drafted with Claude (Anthropic) and reviewed
by the author. This section will be kept up to date.
