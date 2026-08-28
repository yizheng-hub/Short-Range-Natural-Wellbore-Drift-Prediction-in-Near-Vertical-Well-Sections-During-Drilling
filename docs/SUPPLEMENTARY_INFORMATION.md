# Supplementary Information for

**Geometry-Anchored Forecasting of Short-Range Natural Wellbore Drift in Near-Vertical Sections During Drilling**

## S1. Supplementary methods

### S1.1 Data alignment and prediction-time source provenance

All source tables were normalised to measured depth before alignment. The primary analysis used a 1 m working grid. Numerical duplicates at the same measured depth were averaged, whereas categorical records were assigned by the nearest observation within 0.5 m. Continuous logging variables were interpolated only across gaps no greater than 1 m. Daily drilling records were mapped to left-closed, right-open measured-depth intervals, with the terminal observation included in the final interval.

Two trajectory products were maintained. A gap-bounded two-sided interpolation of the normalised trajectory-source rows supplied the reference trajectory used exclusively for target construction and reference-only diagnostics. Prediction-time trajectory variables used backward as-of assignment.

For each causal trajectory variable, the source-row measured depth was retained. A causal state at depth *t* was accepted only when:

|                                        |         |
|----------------------------------------|---------|
|                                        
 MD<sub>source</sub> ≤ MD<sub>*t*</sub>  | Eq (S1) |

and source age did not exceed 100 m. The same rule was applied independently at every historical step entering a 10 or 30 m trajectory summary. Closure distance used its own causal source where available and otherwise was reconstructed from causal XE and YN, with effective source depth equal to the later of the two coordinate source depths.

Trajectory sources were grouped descriptively according to their observed sampling density. A source series with a median row spacing of no more than 1 m was termed densely sampled; all other source series were termed coarsely sampled. This classification describes the spacing present in the available data and does not identify the survey technology or upstream processing method.

### S1.2 Operation screening and cohort construction

Eligible natural rotary drilling required rotary speed of at least 30 r/min, WOB greater than 1 t, daily footage greater than 0.1 m, and, when a pure-drilling-time field existed in the source table, pure drilling time greater than 0.1 h. Operation text was used to detect conflicting or intervention states and did not replace the required numerical evidence. When operation text was absent, complete qualifying numerical evidence was sufficient.

Sliding, toolface-controlled drilling, steering, trajectory correction, anti-deviation activity, non-drilling activity, compound states, conflicting states, and ambiguous states were excluded. Records with RPM no greater than 5 r/min, WOB greater than 1 t, footage greater than 0.1 m, and positive pump pressure or flow rate were identified as possible sliding or other low-rotation control and excluded from the natural-rotary cohort.

For each 30 m candidate endpoint, the complete future 1 m window had to remain within the same natural-drilling interval and satisfy the near-vertical criterion. The future endpoint had to satisfy:

|                                    |         |
|------------------------------------|---------|
|                                    
 *s* + 30 &lt; MD<sub>kickoff</sub>  | Eq (S2) |

where a documented kickoff MD was available.

The primary cohort excluded observations at or above global 99.9th-percentile thresholds for dogleg angle, horizontal displacement or absolute walk rate. It also excluded prediction windows that crossed a physically inconsistent coordinate-source step. For adjacent source rows within the interval from 30 m before the prediction depth through the future endpoint, horizontal coordinate change was required to be no greater than the measured-depth step multiplied by the sine of the larger adjacent inclination, plus a 0.05 m coordinate-precision tolerance.

**Table S1. Audited construction of the strict-causal primary 30 m cohort.** *Intermediate filter counts are individual audit totals on the 33,821 candidate endpoint rows and should not be read as a sequential subtraction; the final row is their joint intersection. Quality removal can split parent intervals, producing 196 retained continuous modelling runs.*

| **Audit stage**                                           | **Endpoints** | **Wells** |
|-----------------------------------------------------------|---------------|-----------|
| Candidate 30 m natural-drift endpoint rows                | 33,821        | 30        |
| Complete target displacement                              | 33,821        | 30        |
| Passed trajectory-label QA                                | 33,503        | 30        |
| Complete future window with inclination ≤5 degrees        | 33,405        | 30        |
| Complete history-to-label coordinate window               | 33,612        | 30        |
| Physically continuous coordinate window                   | 33,603        | 30        |
| Future endpoint before documented kickoff where available | 33,478        | 30        |
| Complete 23-feature causal input                          | 27,849        | 30        |
| All causal input source-depth constraints satisfied       | 27,849        | 30        |
| Joint final cohort                                        | 27,516        | 30        |

The final cohort comprised 196 continuous natural-drilling modelling intervals. The count satisfying the kickoff criterion is larger than the count satisfying the near-vertical criterion because the criteria were counted separately rather than applied as a sequential filtering waterfall.

### S1.3 Model implementation and nested weight selection

The 23-variable trajectory model used the causal variables defined in the main Methods. Preprocessing was fitted separately within each outer-training set. Missing predictor values, when present in an evaluated configuration, were replaced by medians calculated from the training wells. Predictors were standardised using training-well statistics. Eastward and northward residual responses were separately transformed using a Yeo-Johnson transformation fitted on the outer-training wells and inverse-transformed before physical-scale evaluation <sup>1</sup>.

The LightGBM residual models used 600 trees, a learning rate of 0.03, 31 leaves, row and feature subsampling fractions of 0.85, and *L*<sub>2</sub> regularisation of 1.0. Row subsampling was applied at every boosting iteration. The random seed was fixed at 42, and reproducible column-wise training was used. No model setting was selected using an outer-test well.

For comparison, random forest and ExtraTrees models used 600 trees, minimum leaf size 2, and feature subsampling of 0.85. Histogram gradient boosting used 300 boosting iterations, learning rate 0.05, 31 leaves, and *L*<sub>2</sub> regularisation of 1.0. XGBoost used 600 trees, learning rate 0.03, maximum depth 6, minimum child weight 2, row and column subsampling of 0.85, and *L*<sub>2</sub> regularisation of 1.0.

For the tangent-plus-residual formulation, the shrinkage coefficient *α* was searched from 0.00 to 1.00 in increments of 0.01 using fourfold GroupKFold within each outer-training set.

The nested direct coefficient *γ* was selected using the same grid and objective.

### S1.4 Sequence models and sequence causality

GRU and LSTM models predicted eastward and northward tangent residuals from a 31-step sequence containing the current station and the preceding 30 one-metre states. Each sequence state contained causal inclination, sine and cosine of causal azimuth, and a validity indicator. A sequence could not cross a natural-drilling interval boundary.

The causal sequence definition required the source MD for each value to be no greater than the measured depth of that sequence step. We also compared this definition with the weaker prediction-depth boundary, under which every sequence source need only precede the final prediction depth.

Each network contained one recurrent layer with 32 hidden units followed by a two-output linear layer. Training used batch size 512, Adam learning rate of 10<sup>-3</sup>, weight decay of 10<sup>-4</sup>, a maximum of 50 epochs, and patience of 7 epochs. Within each outer fold, 18 wells were used for network fitting and 6 additional outer-training wells for early-stopping and model-selection decisions before refitting on all 24 outer-training wells.

The residual shrinkage weight for each GRU and LSTM model was searched from 0.00 to 1.00 in increments of 0.01 using training-well validation only. Three fixed random seeds were used to quantify optimisation variability.

### S1.5 Time-ordered offset-well prior

Offset-well selection was reconstructed independently for each target well and each outer fold. A historical well was eligible only if it belonged to the same block, belonged to the corresponding outer-training set, and satisfied:

|                                                                             |         |
|-----------------------------------------------------------------------------|---------|
|                                                                             
 last report date<sub>neighbor</sub> &lt; first report date<sub>target</sub>  | Eq (S3) |

The matched target-plus-offset comparison used the three nearest eligible historical wells by wellhead distance. We also repeated the construction with one and five neighbours.

For each selected historical well, eligible local 30 m tangent residuals within the corresponding major stratigraphic segment were identified. Eastward and northward residual components were summarised separately by their within-segment medians. Selection attributes such as wellhead distance, neighbour count, completeness, or valid-neighbour count were not supplied to the residual learner.

Valid neighbour vectors were combined using weights proportional to:

|                                           |         |
|-------------------------------------------|---------|
|                                           
 $$\\frac{1}{\\max\\left( d,1m \\right)}$$  | Eq (S4) |

If no eligible prior existed, both offset-prior components were set to zero.

For the target-only model, *α* was searched from 0.00 to 1.00 in increments of 0.01. For the matched target-plus-offset model, *α* and *β* were selected jointly. An initial 21×21 grid searched both parameters from 0.00 to 1.00 in increments of 0.05. Each dimension was then refined within 0.05 of the coarse optimum using increments of 0.01, truncated to \[0,1\]. Selection minimised pooled inner out-of-fold displacement-vector MAE.

In addition to the two-component segment-residual prior used in the matched comparison, we evaluated three other prior representations. The gross-segment representation used the eastward and northward components of the segment’s cumulative displacement after conversion to a 30 m equivalent. The four-quantity segment representation combined these two components with the median eastward and northward local 30 m tangent residuals from the same stratigraphic segment. The full-well representation calculated the same four quantities over the complete recorded trajectory of each historical well. We evaluated the segment representations with one, three, and five neighbours.

### S1.6 Strict-causal aligned data-scale reconstruction

The complete causal pipeline was independently rebuilt at alignment steps of 0.1, 1, 5, and 10 m. At every scale, operation assignment, continuous-interval construction, future-window eligibility, causal current state, stepwise-causal 10 and 30 m history, preprocessing, model fitting, and shrinkage selection were repeated.

A history slope required at least two distinct measured-depth states. Consequently, the 10 m history on the 10 m grid was defined by its two endpoint states rather than by altering the feature category.

The scale-specific cohorts were evaluated both on all retained rows and on physical measured-depth anchors common to all four reconstructed datasets. Before fitting, we verified the source MDs of current states, the availability of the historical summaries, and the aggregate prediction-time source boundary.

### S1.7 Held-out-well model interpretation

TreeSHAP values <sup>2</sup> were calculated separately for the eastward and northward residual LightGBM models. For each outer fold, the model fitted on outer-training wells was explained on up to 1,000 endpoints from the held-out wells. Predictor values and residual targets were represented in the fold-standardised space fitted using the corresponding training wells.

Permutation importance was evaluated in the final displacement metric. One predictor at a time was shuffled within the outer-test fold, both residual components were predicted again, response transformations were inverted, the selected shrinkage coefficient was applied, and final displacement-vector MAE was recalculated. Both analyses quantify predictive reliance on recorded variables rather than causal effects.

### S1.8 Operating-regime, cross-block, and additional-input analyses

Residual-minus-tangent performance was summarised after out-of-fold prediction within major stratigraphic intervals, current-inclination groups, measured-depth quartiles, and reference-displacement-magnitude quartiles. These strata did not alter fitting.

For the cross-block analysis, all eligible wells in one study block were used to train and select the residual model before evaluation in the other block. We used this experiment to assess transfer between the two study blocks; because both blocks came from the same field database, it does not constitute external-field validation.

Additional-input models started from the 23-variable trajectory base. Additional configurations included four completed-interval drilling-report summaries; formation, stratigraphic-surface, and formation-dip descriptors; the joint report-plus-geology set; nominal bit diameter and target-independent recorded-bit identity; and post-drilling logging variables with their 10 and 30 m histories.

Completed-interval report summaries could contain information finalised after an interior prediction station, while post-drilling logs were not available during drilling. We evaluated these configurations retrospectively to estimate the incremental information in variables that were not available to the deployable prediction-time model. Their incremental effects were evaluated using equal-well paired comparisons with 20,000 bootstrap resamples.

### S1.9 Robustness analyses and absolute-endpoint reconstruction

Direction metrics were recalculated after requiring reference displacement greater than 0, 0.02, 0.05, and 0.10 m. Fitted predictions were otherwise unchanged. The common-endpoint horizon analysis used the 17,073 physical prediction stations in 29 wells eligible at all six horizons. Each independently fitted horizon model was re-evaluated on the same stations. The trajectory-quality analysis rebuilt the 30 m cohort and nested residual model without the global 99.9th-percentile limits while retaining the coordinate-continuity rule and all other eligibility requirements.

For the source-provenance analysis, the normalised trajectory rows underlying XE, YN, inclination, and azimuth were traced through the future-label window and the combined preceding-30 m plus future-30 m context. Out-of-fold predictions were re-evaluated under maximum source-row-gap thresholds of 30 and 50 m. Models were not refitted within these source-gap subsets. The prediction-time absolute endpoint was reconstructed from the causal current XE/YN estimate plus the predicted displacement. Because this evaluation contains current-coordinate reconstruction error in addition to forecast displacement error, it was analysed separately from the primary displacement-vector metric.

## S2. Supplementary results

### S2.1 Predictor completeness, model-family, and sequence-model comparison

All 632,868 values in the 23-variable predictor matrix were complete across the 27,516 endpoints. Median imputation therefore did not alter an input to the 23-variable trajectory model.

Direct tree ensembles produced displacement-vector MAEs from 0.1224 to 0.1444 m. The current-attitude tangent achieved 0.10847 m, nested direct LightGBM 0.10497 m and nested residual LightGBM 0.10606 m. Across three fixed random seeds, nested GRU achieved a mean MAE of 0.106855 m with an SD of 0.000152 m, while nested LSTM achieved 0.106693 m with an SD of 0.000078 m. The recurrent models remained numerically close to the geometry-anchored tabular formulation under the same backward-looking information boundary.

The inner-validation residual weights α for the five outer folds were 0.23, 0.29, 0.21, 0.26 and 0.21. Comparing the sequence-step source boundary with the weaker final-prediction-depth boundary added no sequence states: all 27,516 endpoints contained all 31 states under both definitions.


**Fig. S1. Model-family comparison under a common held-out-well protocol.** *(a) Pooled displacement-vector MAE and (b) direction MAE for direct tree ensembles, the current-attitude tangent projection, nested direct LightGBM, nested LightGBM residual prediction, and nested GRU/LSTM residual models. (c) Paired mean per-well displacement-vector MAE differences relative to the tangent projection with 95% well-bootstrap intervals; negative values denote lower MAE. (d) Residual weights selected across outer folds for LightGBM and across folds and fixed computational repetitions for GRU/LSTM.*

### S2.2 Strict-causal alignment-scale sensitivity

The independently reconstructed 0.1, 1, 5 and 10 m datasets retained 275,215, 27,516, 5,507 and 2,766 endpoints from 30 wells. Final residual-model displacement-vector MAEs on all retained rows were 0.107034, 0.106059, 0.103720 and 0.104475 m, respectively.

The four alignments shared 2,748 physical measured-depth anchors. At these common anchors, corresponding MAEs were 0.104165, 0.103790, 0.103750 and 0.103971 m. Relative to the 1 m analysis, the equal-well mean MAE differences were +0.000220 m at 0.1 m (95% interval -0.000274 to +0.000760 m), -0.000112 m at 5 m (-0.000807 to +0.000628 m) and +0.000259 m at 10 m (-0.000881 to +0.001512 m). None of these intervals excluded zero. Inner-fold residual weights were 0.22/0.29/0.20/0.24/0.17, 0.23/0.29/0.21/0.26/0.21, 0.19/0.25/0.24/0.24/0.20 and 0.22/0.25/0.22/0.23/0.17 from 0.1 to 10 m.


**Fig. S2. Strict-causal aligned data-scale sensitivity.** *Displacement-vector MAE at 0.1, 1, 5 and 10 m alignment using (a) all retained rows rebuilt at each scale and (b) 2,748 common physical depth anchors. (c) Paired mean per-well displacement-vector-MAE differences relative to the 1 m model with 95% well-bootstrap intervals. (d) Residual weights selected within the outer training wells at each scale. Every scale passed the current-state, history and coordinate-continuity audits before fitting.*

### S2.3 Held-out-well predictive attribution

Current azimuth ranked first in the held-out permutation analysis: shuffling it increased final displacement-vector MAE by 0.00625 m on average. The mean current-attitude tangent magnitude was 0.3691 m, compared with 0.0772 m for the unshrunk predicted residual and 0.0185 m for the final weighted correction.


**Fig. S3. Held-out-well interpretation of the residual predictor.** *(a) Mean absolute TreeSHAP importance calculated for outer-test-well samples in fold-standardised residual-target space. (b) Change in final displacement-vector MAE after each feature was permuted within outer test folds. (c) Standardised feature value and SHAP value for the leading eastward- and northward-residual features. (d) Mean magnitudes of the current-attitude tangent displacement, unshrunk machine-learning residual, and final weighted residual correction. Feature attribution represents predictive reliance rather than causal attribution.*

### S2.4 Operating-regime and cross-block analyses

Residual-minus-tangent differences were evaluated across stratigraphic intervals, current inclination, measured-depth quartiles, and reference-displacement-magnitude quartiles. These subgroup comparisons were descriptive and were not used for model selection.

In leave-one-block-out transfer, pooled displacement-vector MAE was 0.10847 m for the tangent and 0.10741 m for the nested residual forecast. Because both blocks came from the same field database, this result represents internal block-to-block transfer rather than independent-field validation.


**Fig. S4. Operating-regime and cross-block analyses.** *Displacement-vector MAE difference between the residual model and current-attitude tangent projection across (a) major stratigraphic intervals, (b) current-inclination strata, and (c) measured-depth and reference-displacement-magnitude quartiles. (d) Displacement-vector MAE when each study block was held out and the other block supplied the fitted residual model. The cross-block comparison evaluates transfer between the two blocks of the study database and not validation in an independent field.*

### S2.5 Additional-input sensitivity

The 23-variable current-state and backward-history model achieved a displacement-vector MAE of 0.106059 m. Adding completed-interval drilling-report summaries produced 0.105990 m; adding geology and dip descriptors produced 0.106500 m; adding both groups produced 0.106251 m; adding bit information produced 0.106396 m; and the offline configuration including post-drilling logs produced 0.106633 m.

Equal-well paired effects all had 95% intervals spanning zero: completed-interval reports, -0.023 mm with interval -0.584 to +0.507 mm; geology and dip descriptors, +0.098 mm with interval -0.886 to +1.261 mm; reports plus geology, +0.055 mm with interval -1.015 to +1.230 mm; bit information, +0.028 mm with interval -0.546 to +0.556 mm; and post-drilling logs, +0.306 mm with interval -0.103 to +0.768 mm.


**Fig. S5. Additional-input sensitivity.** *(a) Displacement-vector MAE and (b) direction MAE for the 23-variable current-state and backward-trajectory base and after adding completed-interval drilling-report summaries, geology and formation-dip descriptors, recorded bit information, or post-drilling logging variables. (c) Paired mean per-well displacement-vector MAE differences for each addition with 95% well-bootstrap intervals. (d) Residual weights selected within the outer-training wells for each configuration. The completed-interval drilling summaries and post-drilling logging variables were retrospective additions because they were not available at prediction time.*

### S2.6 Target-well history and alternative offset-prior constructions

Before shrinkage, residual-model displacement-vector MAE was 0.140394 m with the seven current-state variables, 0.132141 m after adding the preceding 10 m trajectory and 0.120118 m after adding both the preceding 10 and 30 m histories. This comparison isolates the residual structure learned from each target-well history set before shrinkage. The target-only and tested offset-prior constructions produced unshrunk displacement-vector MAEs from 0.1193 to 0.1238 m.

In the final nested matched comparison, the target-only forecast achieved 0.106059 m and the target-plus-three-offset-well forecast 0.106047 m. The equal-well mean target-plus-offset minus target-only difference was +0.000013 m, with a 95% well-bootstrap interval of -0.000234 to +0.000250 m. Ten of the 30 held-out wells improved. This result is specific to the tested time-ordered prior construction and leaves open whether higher-resolution or differently aligned offset-well trajectories contain useful local information.

Across the five outer folds, the target-only weights α were 0.23, 0.29, 0.21, 0.26 and 0.21. In the matched target-plus-offset model, the corresponding *α* values were 0.23, 0.29, 0.21, 0.25 and 0.20, while the offset weights *β* were 0.00, 0.12, 0.23, 0.10 and 0.21.

### S2.7 Near-zero reference-displacement sensitivity

Direction is increasingly ill-conditioned as horizontal displacement approaches zero. At 30 m, direction MAE decreased from 17.411 degrees for all endpoints to 17.053, 16.564 and 15.246 degrees after excluding reference displacements no greater than 0.02, 0.05 and 0.10 m, respectively. These thresholds retained 27,348, 26,865 and 24,867 endpoints (**Table S2**).

**Table S2. Near-zero reference-displacement sensitivity at the primary 30 m horizon.**

| **Minimum reference displacement** | **Retained endpoints** | **Retained fraction** | **Displacement-vector MAE (m)** | **Direction MAE (degrees)** | **Within 30 degrees** |
|------------------------------------|------------------------|-----------------------|---------------------------------|-----------------------------|-----------------------|
| &gt;0 m                            | 27,516                 | 100.0%                | 0.10606                         | 17.41                       | 84.89%                |
| &gt;0.02 m                         | 27,348                 | 99.4%                 | 0.10647                         | 17.05                       | 85.20%                |
| &gt;0.05 m                         | 26,865                 | 97.6%                 | 0.10752                         | 16.56                       | 85.83%                |
| &gt;0.10 m                         | 24,867                 | 90.4%                 | 0.11102                         | 15.25                       | 87.78%                |

### S2.8 Common-endpoint multi-horizon analysis

To separate forecast distance from changing endpoint composition, all six independently fitted models were re-evaluated on 17,073 prediction stations from 29 wells that were eligible at every horizon. Displacement-vector MAE increased monotonically from 0.026409 m at 10 m to 0.457273 m at 100 m. The common-cohort metrics are listed in **Table S3**.

**Table S3. Common-endpoint multi-horizon performance of the nested residual model.**

| **Horizon (m)** | **Displacement-vector MAE (m)** | **Displacement-vector RMSE (m)** | **Displacement-magnitude MAE (m)** | **Direction MAE (degrees)** |
|-----------------|---------------------------------|----------------------------------|------------------------------------|-----------------------------|
| 10              | 0.026409                        | 0.041206                         | 0.014448                           | 13.32                       |
| 20              | 0.060861                        | 0.090486                         | 0.034478                           | 15.23                       |
| 30              | 0.100910                        | 0.142773                         | 0.058111                           | 17.43                       |
| 50              | 0.192012                        | 0.260663                         | 0.113742                           | 20.00                       |
| 60              | 0.241244                        | 0.325325                         | 0.145363                           | 21.06                       |
| 100             | 0.457273                        | 0.611204                         | 0.283727                           | 24.07                       |

Every row contains the same 17,073 physical current stations from 29 wells. These values therefore differ from the independently eligible horizon-specific results in the main text.

### S2.9 Sensitivity to percentile-based trajectory-quality exclusions

Removing the global 99.9th-percentile trajectory-quality exclusions while retaining the coordinate-continuity and all other eligibility conditions increased the cohort by 33 endpoints. Displacement-vector MAE changed from 0.106059 to 0.106376 m, while direction MAE changed from 17.411 to 17.414 degrees.

**Table S4. Sensitivity to percentile-based trajectory-quality exclusions at the 30 m horizon.**

| **Percentile QA** | **Endpoints** | **Wells** | **Displacement-vector MAE (m)** | **Displacement-vector RMSE (m)** | **Displacement-magnitude MAE (m)** | **Direction MAE (degrees)** |
|-------------------|---------------|-----------|---------------------------------|----------------------------------|------------------------------------|-----------------------------|
| Applied           | 27,516        | 30        | 0.10606                         | 0.15094                          | 0.06135                            | 17.41                       |
| Not applied       | 27,549        | 30        | 0.10638                         | 0.15192                          | 0.06148                            | 17.41                       |

### S2.10 Source-row spacing and gap sensitivity

The 51 coordinate source series comprised 10 densely sampled and 41 coarsely sampled series under the spacing-based classification. Across all series, the median of the series-level median row spacings was 25.0 m and the 90th percentile was 28.74 m. Within the coarsely sampled series alone, these values were 27.49 and 28.77 m.

The largest future-label coordinate-source gap had a median of 25.0 m, a 90th percentile of 28.80 m and a maximum of 57.0 m. Future-label and combined traces were complete for all 27,516 endpoints. Both reference-coordinate endpoints coincided exactly with source rows in 19.7% of cases and were both within 0.5 m in 31.0% of cases; these proportions describe source coincidence, not statistical independence.

The future-label sampling-density partition contained 8,514 densely sampled endpoints (30.9%; nine wells) and 19,002 coarsely sampled endpoints (69.1%; 23 wells), with residual-model MAEs of 0.10529 and 0.10641 m. A well could contribute depths to more than one class, and the strata differed in well and depth composition. Limiting the future-label source-row gap to 30 m retained 27,368 endpoints (99.5%) and produced a displacement-vector MAE of 0.10527 m. The corresponding coarsely sampled subset retained 18,854 endpoints (68.5%) and produced 0.10526 m. Requiring the complete combined four-variable trace and the 30 m gap limit retained 27,278 endpoints (99.1%) overall and 18,764 endpoints (68.2%) in the coarsely sampled subset, with MAEs of 0.10481 and 0.10459 m (**Table S5**).

**Table S5. Source-row spacing and gap sensitivity at the 30 m horizon.**

| **Source-gap criterion**     | **Source subset** | **Maximum gap (m)** | **Endpoints** | **Retained fraction** | **Tangent vector MAE (m)** | **Residual vector MAE (m)** | **Residual direction MAE (degrees)** |
|------------------------------|-------------------|---------------------|---------------|-----------------------|----------------------------|-----------------------------|--------------------------------------|
| Full cohort                  | All               | 100                 | 27,516        | 100.0%                | 0.10847                    | 0.10606                     | 17.41                                |
| Future 30 m label window     | All               | 50                  | 27,480        | 99.9%                 | 0.10853                    | 0.10612                     | 17.43                                |
| Future 30 m label window     | All               | 30                  | 27,368        | 99.5%                 | 0.10760                    | 0.10527                     | 17.30                                |
| Future 30 m label window     | Coarsely sampled  | 50                  | 18,966        | 68.9%                 | 0.10846                    | 0.10650                     | 18.48                                |
| Future 30 m label window     | Coarsely sampled  | 30                  | 18,854        | 68.5%                 | 0.10711                    | 0.10526                     | 18.29                                |
| Combined four-variable trace | All               | 50                  | 27,480        | 99.9%                 | 0.10853                    | 0.10612                     | 17.43                                |
| Combined four-variable trace | All               | 30                  | 27,278        | 99.1%                 | 0.10712                    | 0.10481                     | 17.16                                |
| Combined four-variable trace | Coarsely sampled  | 50                  | 18,966        | 68.9%                 | 0.10846                    | 0.10650                     | 18.48                                |
| Combined four-variable trace | Coarsely sampled  | 30                  | 18,764        | 68.2%                 | 0.10642                    | 0.10459                     | 18.09                                |

The density classes describe demonstrated row spacing only and do not establish native survey frequency or processing provenance. Models were not refitted within these subsets.

### S2.11 Causal absolute-endpoint reconstruction

The displacement-vector evaluation compares predicted and reference future displacements and therefore does not depend on the prediction-time absolute current-coordinate anchor. A separate analysis reconstructed the future endpoint from the causal current-coordinate estimate plus predicted displacement.

**Table S6. Causal absolute-endpoint reconstruction stratified by current-coordinate source depth.**

| **Current-coordinate subset**                      | **Endpoints** | **Displacement-vector MAE (m)** | **Causal absolute-endpoint MAE (m)** |
|----------------------------------------------------|---------------|---------------------------------|--------------------------------------|
| All endpoints                                      | 27,516        | 0.106059                        | 0.162265                             |
| Both coordinate source MDs equal prediction MD     | 7,761         | 0.114148                        | 0.114154                             |
| Either coordinate source MD precedes prediction MD | 19,755        | 0.102881                        | 0.181166                             |

Across all 27,516 endpoints, causal absolute-endpoint error had a median of 0.109453 m, a 90th percentile of 0.359341 m and a maximum of 1.920828 m.

The two source-depth subsets differ in well and depth composition. Their difference is therefore a descriptive reconstruction comparison rather than a causal estimate of the effect of coordinate-source lag.

## References

<https://doi.org/10.1093/biomet/87.4.954>

<https://doi.org/10.1038/s42256-019-0138-9>

1 Yeo, I. K. & Johnson, R. A. A new family of power transformations to improve normality or symmetry. *Biometrika* **87**, 954-959 (2000). 2 Lundberg, S. M. *et al.* From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* **2**, 56-67 (2020).
