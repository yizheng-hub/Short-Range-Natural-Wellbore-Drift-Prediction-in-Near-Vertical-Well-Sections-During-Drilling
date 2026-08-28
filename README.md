# Short-Range Natural Wellbore Drift Prediction

This repository contains the public, de-identified implementation of the
strict prediction-time-causal 23-feature protocol described in *Geometry-
Anchored Forecasting of Short-Range Natural Wellbore Drift in Near-Vertical
Sections During Drilling*.

The primary forecast is future horizontal displacement conditional on
continued natural rotary drilling. Current causal inclination and azimuth
define a tangent projection; LightGBM predicts the eastward and northward
residuals. Residual shrinkage is selected only within the outer-training wells.

## What is included

- the frozen 23 predictor names and six horizons;
- stepwise-causal 10 and 30 m trajectory-history construction;
- the physical coordinate-continuity audit;
- fivefold complete-well outer validation;
- fourfold complete-well inner selection of the residual weight;
- training-fold median imputation, standardisation and separate Yeo-Johnson
  residual transformations;
- pooled displacement metrics and anonymous CSV/Parquet input interfaces;
- the current manuscript, Supplementary Information and frozen aggregate results.

The repository intentionally excludes field data, derived row-level results,
trained models, figures, notebooks, plotting/export code and source-system
adapters. A user with authorised data must first map those data to the schema in
[`docs/INPUT_SCHEMA.md`](docs/INPUT_SCHEMA.md).

## Installation

Python 3.13 and the frozen package versions are recommended:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Run the primary model

With a prepared endpoint table and a 1 m reference trajectory:

```bash
python run_modeling.py \
  --input path/to/anonymous_endpoints.parquet \
  --trajectory path/to/anonymous_reference_trajectory.parquet \
  --output-dir outputs/modeling
```

When coordinate continuity and source-row causality were already audited by an
upstream controlled pipeline, the explicit acknowledgement flag can be used:

```bash
python run_modeling.py \
  --input path/to/preaudited_endpoints.parquet \
  --accept-preaudited-input \
  --horizons 30 \
  --output-dir outputs/modeling
```

The command writes out-of-fold predictions, fold-specific selected residual
weights and pooled metrics. It does not create publication figures.

The coordinate audit can also be run independently:

```bash
python run_coordinate_audit.py \
  --endpoints path/to/endpoints.csv \
  --trajectory path/to/reference_trajectory.csv \
  --horizon 30 \
  --output outputs/coordinate_audit_30m.csv
```

## Frozen primary result

The final 30 m cohort contains 27,516 endpoints from 196 retained runs in 30
wells. Tangent displacement-vector MAE is 0.108472 m and nested residual MAE is
0.106059 m. Full aggregate results are in
[`docs/PROTOCOL_23D_FREEZE_RESULTS.md`](docs/PROTOCOL_23D_FREEZE_RESULTS.md).

The 0.106059 m result evaluates displacement vectors and does not require an
absolute current-coordinate anchor. The rolling plan-view figure in the paper
is reference-anchored. A separate causal absolute-endpoint reconstruction adds
predicted displacement to the causal current XE/YN estimate and has a 0.162265
m MAE. These quantities are not interchangeable.

## Tests

```bash
python -m pytest -q
```

The MIT license applies to source code in this repository. Manuscript and
Supplementary Information text remain subject to the authors' and journal's
publication terms; see [`docs/NOTICE.md`](docs/NOTICE.md).
