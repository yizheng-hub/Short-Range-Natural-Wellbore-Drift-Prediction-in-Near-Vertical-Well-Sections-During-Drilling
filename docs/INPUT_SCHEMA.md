# Standardised input schema

The public repository starts after source-system normalisation. It does not
contain adapters for field spreadsheets, daily reports or trajectory exports.
All well identifiers supplied to this code should be anonymous and stable.

## Prepared endpoint table

`run_modeling.py` accepts CSV or Parquet. One row represents one prediction MD
within one continuous natural-rotary interval. Required identifiers are:

| Column | Meaning |
|---|---|
| `well_id` | Anonymous well group used by GroupKFold |
| `MD` | Prediction measured depth in metres |

The 23 required predictors are:

```text
MD
current_TVD
current_DEVI
current_AZIM
current_XE
current_YN
current_closure_distance
DEVI_slope_10m
DEVI_delta_10m
AZIM_slope_10m
AZIM_delta_10m
closure_slope_10m
closure_delta_10m
XE_slope_10m
YN_slope_10m
DEVI_slope_30m
DEVI_delta_30m
AZIM_slope_30m
AZIM_delta_30m
closure_slope_30m
closure_delta_30m
XE_slope_30m
YN_slope_30m
```

For each requested horizon `h`, the required label columns are
`delta_XE_hm` and `delta_YN_hm`. For example, the 30 m columns are
`delta_XE_30m` and `delta_YN_30m`. Labels are reference future displacement:
future reference coordinate minus current reference coordinate. Future rows may
be used for these labels but must not contribute to predictors.

If the table was created with `build_history_features`, retain the Boolean
`prediction_time_causal_valid`. The modeling command rejects false values.

## Normalised source rows and causal state grid

`natural_drift.causal_features.build_causal_state_grid` constructs the current
state grid from normalised survey source rows. The prediction grid supplies
`well_id`, `MD` and grouping columns such as `natural_segment_id`. Source rows
supply `well_id`, source-row `MD`, `TVD`, `DEVI`, `AZIM`, `XE`, `YN` and
`closure_distance`. Values are assigned only by backward as-of lookup with a
100 m maximum source age. The function retains the selected source MD for every
state variable. Azimuth is carried in its circular degree representation; no
linear interpolation across the 0/360 degree boundary is performed.

`natural_drift.causal_features.build_history_features` accepts an anonymous 1 m
state grid. It requires `well_id`, `natural_segment_id`, `MD`, and the following
state/provenance pairs:

```text
current_TVD, current_TVD_source_md
current_DEVI, current_DEVI_source_md
current_AZIM, current_AZIM_source_md
current_XE, current_XE_source_md
current_YN, current_YN_source_md
current_closure_distance, current_closure_distance_source_md
```

Each current state must be constructed by backward as-of assignment with a
maximum source age of 100 m. At every historical step `t`, every source MD must
be no greater than `t`. The feature builder checks this stronger stepwise rule,
requires complete 10 and 30 m windows within one natural segment, unwraps
azimuth for slopes and changes, and returns the 23 frozen features.

## Reference trajectory for the coordinate audit

The optional trajectory table supplied to `run_modeling.py` or
`run_coordinate_audit.py` represents the audited 1 m reference trajectory and
requires:

| Column | Unit |
|---|---|
| `well_id` | anonymous identifier |
| `MD` | m |
| `DEVI` | degrees |
| `XE` | m |
| `YN` | m |

For each endpoint and horizon, the audit covers `MD - 30 m` through
`MD + horizon`. Every adjacent step must satisfy

```text
horizontal step <= MD step * sin(max adjacent inclination) + 0.05 m
```

The rule is geometric and contains no well-specific or depth-specific exception.

## Cohort requirements outside the public adapter boundary

Before modeling, the upstream standardisation pipeline must also establish that:

- all stations from the prediction MD through the future endpoint belong to the
  same continuous natural rotary interval;
- the complete future interval has inclination no greater than 5 degrees;
- the future endpoint is strictly before documented kickoff where a kickoff MD
  is available;
- reference endpoint coordinates are complete;
- the frozen trajectory-quality rules have been applied;
- no input uses a source row below the prediction depth, and historical inputs
  satisfy the stepwise source boundary above.

`--accept-preaudited-input` is an explicit acknowledgement of these upstream
responsibilities. It should not be used to bypass an audit.

## Adjacent-station table

Supply one row per protocol, anonymous well and start depth. Required fields are protocol (whole_well or later_wells), well_id_std, MD and horizon_m (metres), and fold (whole-well assignment). For each prefix pred (base forecast), truth (recorded displacement), tangent and direct_blend (direct blend), supply two columns ending in _XE and _YN in the same horizontal frame, in metres. The boolean strict_history and strict_future fields identify the confirmed rotary subgroup. Match the later-well identifiers across protocols. The evaluation starts with out-of-well base forecasts; it updates each prediction using completed contiguous intervals in that well.

## Multi-horizon replay

Use stable anonymous codes W01 through W16 in the published order. Never commit the identifier mapping. The study checks assume the original cohort size.

* data/geometry.csv contains 709 adjacent intervals sorted by well_id_std and MD. Supply MD and horizon_m in metres, tangent_XE, tangent_YN, truth_XE, truth_YN as east/north displacements in metres, end_inc and end_az in degrees, anonymous current_XE_source, contiguous chain identifier unique across wells, and boolean strict_history and strict_future for sensitivity analysis only.
* data/pairs.parquet contains protocol (whole_well or later_wells), well_id_std, MD, horizon_m, tangent_XE, tangent_YN, pred_XE and pred_YN. Supply one held-out forecast per interval in each applicable protocol, in metres. The later protocol covers 305 intervals. Match the same anonymous codes and depths as geometry.csv.
* Table S5 additionally reads data/model_comparison_23d_1m_h30m/model_vector_metrics.csv and data/sequence_seed_stability_23d_1m_h30m/sequence_seed_summary.csv. See the predictor names and columns in src/multi_horizon/tables.py.

## Sensitivity inputs

The optional data/sensitivity directory contains prepared arrays and held-out predictions. Use consistent anonymous keys throughout. Keep all inputs outside version control.

* groups.csv links well_id_std to an anonymous block code. Preserve the two group memberships.
* late_well_diagnosis/origins.parquet gives well_id_std, MD, cohort and azimuth_rad in the original feature row order.
* history.npz contains h (n by 30), u and v (n by 2), usable (boolean vector) and reports (n by p), in the same order as origins. See learning.inputs for the two local frames.
* cross_amplitude/predictions.parquet, direction_replay/direction_predictions.parquet and direction_replay/projection_predictions.parquet contain the held-out variants selected in sensitivity.py. Keep protocol, method, cohort, well_id_std and MD for matching.
* coordinates.npy gives the start and end horizontal coordinates of every geometry.csv interval in metres, shape (709, 2, 2), east then north. Translate each well by a constant integer number of metres to preserve the rounding grid.

The script verifies that coordinate differences reproduce the reference displacements and that the two held-out groups recover the pooled tangent errors.
