# Short-range forecasting of natural wellbore drift

How far will a near-vertical wellbore move horizontally if rotary drilling continues, and where will the next survey place it? The study compares forecasts from the same recorded start. Fixed-distance analyses use 40,220 forecast origins in 23 wells. Adjacent-station analyses use 709 survey pairs in 16 wells.

## Adjacent survey stations

Run the comparison on prepared displacement forecasts from held-out wells:

```bash
python run_station_evaluation.py --input anonymous_station_pairs.parquet --output-dir outputs/stations
```

The program compares tangent extrapolation, the direct blend and history-based corrections. It writes aggregate errors and paired well-bootstrap intervals. Earlier surveys brought the predicted endpoint closer in 14 of 16 wells. The change in drift-distance error was smaller and varied among wells.

[Study abstract](docs/MANUSCRIPT.md) · [Methods](docs/SUPPLEMENTARY_INFORMATION.md) · [Aggregate results](docs/PROTOCOL_23D_FREEZE_RESULTS.md) · [Input schema](docs/INPUT_SCHEMA.md)

## Installation

Python 3.13 and the frozen package versions are recommended:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Fixed-distance residual benchmark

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

## Tests

```bash
python -m pytest -q
```

The MIT license applies to source code in this repository. Manuscript and
Supplementary Information text remain subject to the authors' and journal's
publication terms; see [`docs/NOTICE.md`](docs/NOTICE.md).
