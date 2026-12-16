# Geometry-guided machine learning for multi-horizon prediction of natural wellbore drift during drilling

A local change in direction can shift the well path several surveys ahead. The model learns departures from the tangent in two local frames, adjusts them using completed intervals and projects the resulting direction to a fixed target as drilling advances.

## Reproduce the multi-horizon analysis

Use Python 3.13 and install the packages in requirements.txt. Place authorised anonymous inputs in [data](docs/INPUT_SCHEMA.md). The replay starts from held-out station forecasts and survey geometry. Field workbooks, well identities, trained models and row-level inputs stay with the data owner.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_multi_horizon.py
```

The workflow generates [12 figures and up to six tables](docs/PROTOCOL_23D_FREEZE_RESULTS.md) in result/multi_horizon. The auxiliary grid comparison uses two additional summary tables. Keep generated files local.

Figures 1–7 and S1–S5 use the same anonymous well order. Figure 7c illustrates a bearing correction. Among later-well origins where the positive bearing contribution is at least four times the absolute length contribution, the example minimises the sum of absolute percentile-rank distances from the median for endpoint error and both contributions. Figure 7d follows the middle eligible origin in W04 through three updates. Panels a and b report all wells in each cohort.

| Source | Purpose |
| --- | --- |
| [learning.py](src/multi_horizon/learning.py) | LightGBM fitting, two local frames and depth-gated calibration on prepared arrays |
| [replay.py](src/multi_horizon/replay.py) | Fixed depths, original stations and repeated forecasts for the same target |
| [controls.py](src/multi_horizon/controls.py) | Alternative geometric projections |
| [robustness.py](src/multi_horizon/robustness.py) | Operating evidence, minimum curvature and well-level resampling |
| [region_replay.py](src/multi_horizon/region_replay.py) | Sequential spatial uncertainty |
| [figures.py](src/multi_horizon/figures.py) and [tables.py](src/multi_horizon/tables.py) | Figures, error distributions and paired summaries |

[Study](docs/MANUSCRIPT.md) · [Methods](docs/SUPPLEMENTARY_INFORMATION.md) · [Access](PUBLIC_RELEASE.md)

## Sensitivity analyses

With the [additional prepared inputs](docs/INPUT_SCHEMA.md#sensitivity-inputs) in `data/sensitivity/`, the same command also writes four tables. These quantify the effects of the local frames and projection choices, paired differences in forecast gains, transfer between groups of wells and coordinate rounding. Results are written to `result/multi_horizon/`.

## Auxiliary analyses

The adjacent-station utility evaluates supplied forecasts on single intervals. Use the multi-horizon command above for comparisons across the 633 common origins.

## Fixed-distance residual benchmark

With a prepared endpoint table and a 1 m reference trajectory:

```bash
python run_modeling.py \
  --input data/anonymous_endpoints.parquet \
  --trajectory data/anonymous_reference_trajectory.parquet
```

When coordinate continuity and source-row causality were already audited by an
upstream controlled pipeline, the explicit acknowledgement flag can be used:

```bash
python run_modeling.py \
  --input data/preaudited_endpoints.parquet \
  --accept-preaudited-input \
  --horizons 30
```

The command writes out-of-fold predictions, fold-specific selected residual
weights and pooled metrics. Use `--output-dir` to write these files together in one directory.

The coordinate audit can also be run independently:

```bash
python run_coordinate_audit.py \
  --endpoints data/endpoints.csv \
  --trajectory data/reference_trajectory.csv \
  --horizon 30
```

## Tests

```bash
python -m pytest -q
```

The MIT license applies to source code in this repository. Manuscript and
Supplementary Information text remain subject to the authors' and journal's
publication terms; see [`docs/NOTICE.md`](docs/NOTICE.md).
