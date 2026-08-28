# Frozen strict-causal 23-feature protocol

## Status

The coordinate-continuity correction, strict-causal cohort reconstruction, all model refits, sensitivities and publication figures were completed on 28 August 2026. The scientific conclusion is unchanged: causal current attitude provides a strong short-range geometric reference, and the prespecified residual formulation provides a small but reproducible improvement in displacement-vector MAE under complete-well validation.

## Coordinate-continuity rule

Every candidate prediction window was audited from 30 m before the prediction depth through the future forecast endpoint. For every adjacent source-row pair in that interval, the observed horizontal coordinate step had to satisfy

\[
\Delta r \leq \Delta MD\,\sin(I_{\max}) + 0.05\ {\rm m},
\]

where \(I_{\max}\) is the larger adjacent inclination. The 0.05 m term is a coordinate-precision tolerance. Windows crossing a failed step were excluded. The rule contains no well identifier or depth-specific exception.

## Frozen cohort

| Quantity | Value |
|---|---:|
| Candidate 30 m endpoints | 33,821 |
| Complete 23-feature causal predictors | 27,849 |
| Final endpoints | **27,516** |
| Wells | **30** |
| Continuous modelling runs | **196** |
| Primary feature categories | **23** |
| Complete predictor values | **632,868** |
| Whole-well outer folds | **5** |

All 632,868 primary predictor values were present, so fold-specific median imputation did not change a primary-model input.

## Primary 30 m results

| Formulation | Displacement-vector MAE (m) | Direction MAE (degrees) |
|---|---:|---:|
| Direct Cartesian LightGBM | 0.128307 | 20.929 |
| Current-attitude tangent | 0.108472 | 16.881 |
| Nested direct | **0.104967** | 17.127 |
| Prespecified nested residual | **0.106059** | 17.411 |
| Angular ML plus minimum curvature | 0.109757 | 17.379 |
| Reference-future-angle diagnostic | 0.068594 | 11.437 |

Nested direct had a numerically lower pooled MAE than the prespecified residual formulation by 0.001093 m. No paired confidence interval was calculated for this difference. The residual formulation remains the primary scientific model because its role was specified before the alternative-formulation comparison and directly represents departure from current-attitude geometry.

For the primary residual model, eastward displacement had \(R^2=0.855484\), MAE 0.067286 m and RMSE 0.109034 m. Northward displacement had \(R^2=0.879983\), MAE 0.067083 m and RMSE 0.104370 m. Displacement-vector RMSE was 0.150935 m and displacement-magnitude MAE was 0.061354 m. Direction was within 30 and 45 degrees for 84.892% and 91.009% of endpoints. East-west, north-south and quadrant agreement were 90.093%, 90.758% and 82.025%.

The five inner-fold residual weights were 0.23, 0.29, 0.21, 0.26 and 0.21. Relative to the tangent, the equal-well mean MAE change was -0.002815 m (95% well-bootstrap interval -0.004915 to -0.000904 m), and 22 of 30 wells improved. Mean tangent magnitude was 0.369091 m and mean final weighted correction magnitude was 0.018542 m.

## Horizon results

| Horizon (m) | Endpoints | Vector MAE (m) | Direction MAE (degrees) |
|---:|---:|---:|---:|
| 10 | 31,349 | 0.027802 | 13.087 |
| 20 | 29,408 | 0.064025 | 15.112 |
| 30 | 27,516 | 0.106059 | 17.411 |
| 50 | 24,078 | 0.201258 | 20.324 |
| 60 | 22,533 | 0.250335 | 21.440 |
| 100 | 17,165 | 0.461074 | 24.355 |

The common-horizon cohort contained 17,073 endpoints from 29 wells. Its vector MAEs were 0.026409, 0.060861, 0.100910, 0.192012, 0.241244 and 0.457273 m at 10, 20, 30, 50, 60 and 100 m.

## Other rerun analyses

- Unshrunk history ablation: 0.140394 m with current state, 0.132141 m after 10 m history and 0.120118 m after 30 m history; nested residual MAE was 0.106059 m.
- Target-only versus target-plus-three-offset nested models: 0.106059 versus 0.106047 m. Equal-well increment was +0.000013 m (95% interval -0.000234 to +0.000250 m); 10/30 wells improved.
- Geology/dip information group: 0.106500 m; its equal-well interval crossed zero.
- Nested LSTM and GRU seed means: 0.106693 and 0.106855 m.
- QA-off rebuild: 27,549 endpoints, 0.106376 m and 17.414 degrees.
- Future-label source gap no greater than 30 m: 27,368 endpoints, 0.105266 m and 17.298 degrees.
- Coarsely sampled future-label source gap no greater than 30 m: 18,854 endpoints, 0.105257 m and 18.288 degrees.
- Strict-causal 0.1/1/5/10 m cohorts: 275,215/27,516/5,507/2,766 endpoints, with 2,748 common physical anchors.
- Leave-one-block-out stress test: tangent 0.108472 m and nested residual 0.107405 m pooled across the two held-out blocks.

## Rolling and absolute endpoints

Fig. 4 uses the reference current coordinate only as a common visual anchor. Its displayed intervals were 2,064-3,096 m and 2,810-3,199 m, with vector/direction MAEs of 0.108306 m/13.096 degrees and 0.100190 m/17.879 degrees.

The primary displacement-vector metric uses no absolute current-coordinate anchor. The separate prediction-time endpoint reconstruction uses causal current XE/YN plus predicted displacement:

| Current-coordinate subset | Endpoints | Displacement-vector MAE (m) | Causal absolute-endpoint MAE (m) |
|---|---:|---:|---:|
| All endpoints | 27,516 | 0.106059 | 0.162265 |
| Both coordinate sources at prediction MD | 7,761 | 0.114148 | 0.114154 |
| Either coordinate source precedes prediction MD | 19,755 | 0.102881 | 0.181166 |

The all-endpoint absolute-error median, 90th percentile and maximum were 0.109453, 0.359341 and 1.920828 m. The former discontinuity-driven extreme is not retained.

## Frozen interpretation

The correction does not overturn the main conclusion. It materially improves RMSE and component \(R^2\) because the invalid coordinate jumps had disproportionate squared-error influence. It also removes the false extreme absolute-endpoint error. All comparisons that depend on the main out-of-fold predictions were rerun rather than recalculated after deleting rows.
