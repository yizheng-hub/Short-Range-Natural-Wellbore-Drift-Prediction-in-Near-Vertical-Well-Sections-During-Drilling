# Geometry-Anchored Forecasting of Short-Range Natural Wellbore Drift in Near-Vertical Sections During Drilling

Yizheng Li <sup>a,b</sup>, Weikai Liu <sup>c</sup>, Yongan Zhang <sup>a,b,\*</sup>, Jinlu Liu <sup>d</sup>, Guandong Su <sup>e</sup>, Zhangxing Chen <sup>a,**\***</sup>

1.  Eastern Institute of Technology, Ningbo, Zhejiang Province, 315200, China

2.  Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University, Hong Kong, China

3.  College of Computer Science and Technology, China University of Petroleum, Qingdao, Shandong Province, China

4.  PetroChina Tarim Oilfield Company, Korla, 841000, Xinjiang, China

5.  School of Chemical Engineering, Ocean and Life Sciences, Dalian University of Technology, Panjin, 124221, China

**\*Corresponding Authors**

**Author email addresses:** Yizheng Li, yizheng.li@connect.polyu.hk; Weikai Liu, z25070011@s.upc.edu.cn; Yongan Zhang, a374456248@outlook.com; Jinlu Liu, liujinlu21@qq.com; Guandong Su, gsu@dlut.edu.cn; Zhangxing Chen, zxchen@eitech.edu.cn.

## Acknowledgement

The authors would like to thank Mr. Renkun Luo and Prof. An Gong for their administrative support and contributions.

## Abstract

Natural wellbore drift in long near-vertical sections can accumulate into measurable lateral displacement, motivating short-range forecasts of future displacement during drilling. We developed an endpoint-displacement forecast conditional on continued natural rotary drilling and constrained every input source row to occur at or before the prediction depth. The source dataset comprised 316,904 aligned 1 m records from 51 candidate wells in two blocks of a deep Chinese oilfield. After excluding documented trajectory-control operations and enforcing trajectory-coordinate continuity, inclination, quality and strict causal-input criteria, 27,516 future-30 m endpoints from 196 retained continuous runs in 30 wells were retained. A current-attitude tangent projection represented the first-order trajectory geometry, and LightGBM learned a shrunken Cartesian residual from 23 causal current-state and backward-trajectory features. All preprocessing, fitting and residual-weight selection were nested within fivefold held-out-well validation. At 30 m, displacement-vector mean absolute error decreased from 0.1085 m for the tangent to 0.1061 m for the residual forecast. Across independently fitted horizons, error increased from 0.0278 m at 10 m to 0.4611 m at 100 m, and the same monotonic trend remained on common eligible endpoints. Reference-anchored rolling visualizations tracked the displacement evolution of two representative natural intervals. Regional directional coherence was observed at the major-stratigraphic-interval scale, whereas time-ordered offset-well priors did not provide stable incremental skill for local 30 m prediction. The results support a well-held-out, updating formulation for future natural-drift displacement and show that recent target-well trajectory helps estimate departures from current-attitude geometry.

## Keywords

Natural wellbore drift; Near-vertical drilling; Wellbore trajectory forecasting; Geometry-anchored forecasting; Residual learning

## 1. Introduction

Deep and ultra-deep wells are increasingly drilled under complex geological conditions, and long vertical or near-vertical sections commonly form an important part of the well trajectory before subsequent directional or horizontal drilling <sup>1-3</sup>. Small changes in inclination and azimuth within these sections can accumulate with measured depth and produce appreciable lateral displacement <sup>4,5</sup>. Accumulated deviation changes the position and attitude from which subsequent drilling proceeds and may increase the need for trajectory correction <sup>6</sup>. Wellbore irregularity and tortuosity can also increase torque and drag and complicate the running of casing, liners, and completion equipment <sup>7,8</sup>. In addition, the position and attitude reached at the end of a near-vertical section affect the initiation of subsequent directional drilling and the ability to place the wellbore within the intended geological target <sup>3,9</sup>. In this study, natural wellbore drift refers to trajectory evolution that develops during rotary drilling in the absence of documented deliberate steering or correction. Characterising and forecasting this natural tendency can therefore provide a quantitative basis for anticipating short-range trajectory evolution before subsequent trajectory-control decisions are made.

The tendency of a borehole to build, drop, or walk results from the coupled response of formation properties, bit-rock interaction, bottom-hole assembly (BHA) mechanics, and the existing wellbore attitude <sup>4,10,11</sup>. Mechanical anisotropy and formation dip can alter the interaction between the bit and rock and produce systematic directional tendencies during rotary drilling <sup>12,13</sup>. Field and analytical studies further show that the magnitude and direction of this response depend on the relationship among formation anisotropy, formation attitude, borehole orientation, and bit characteristics <sup>14,15</sup>. BHA configuration and borehole enlargement can additionally influence vertical-drilling build tendency and anti-deviation performance <sup>11</sup>. Dynamic behaviour provides another source of trajectory variation because lateral motion, torsional motion, and bit whirl can generate asymmetric cutter loading and modify the instantaneous rock-breaking direction <sup>16,17</sup>. Natural drift is therefore the observable trajectory response of a coupled formation, bit, BHA, and drilling system rather than the consequence of a single controlling factor. This provides a physical motivation for examining recent target-well trajectory history as an observational summary of the local tendency already expressed by the wellbore.

Research on wellbore trajectory evolution has developed along both physics-based and data-driven directions. Mechanistic studies have related trajectory behaviour to bit-rock interaction, formation properties, BHA response, and wellbore stability or trajectory design <sup>11,13,18</sup>. With the increasing availability of digital drilling records, machine-learning methods have also been applied to drilling-efficiency prediction, drilling-operation recognition, and rock or formation characterisation <sup>19-21</sup>. For trajectory prediction specifically, ensemble-learning and recurrent-network approaches have been used to model inclination, azimuth, survey coordinates, and related trajectory variables <sup>22-24</sup>. Recent sequence-learning studies have further addressed steering-drilling trajectories and real-time trajectory prediction using recurrent architectures <sup>25</sup>. These studies demonstrate that previously drilled trajectory and drilling information contain predictive structure that can be exploited for forecasting subsequent wellbore evolution.

The present problem, however, is more specific than general prediction of the observed wellbore trajectory. If the objective is to characterise and forecast natural drift during rotary drilling without documented deliberate steering or correction, trajectory responses generated during sliding, steering, correction, or other controlled operations do not represent the same physical process and should therefore not form part of the natural-drift prediction sample. Drilling-operation records provide a practical basis for separating rotary drilling from controlled and non-drilling states <sup>21</sup>. A forecast intended for use during drilling must also respect the information available at the prediction depth. Using measurements, reconstructed survey states, or derived variables that depend on deeper observations introduces information leakage and can produce optimistic estimates of predictive performance <sup>26</sup>. In addition, closely spaced depth samples from the same well share trajectory history, geological sequence, and operating context. Randomly splitting such samples between training and test sets can therefore overstate transferability to new wells, whereas grouped validation and nested model selection provide more appropriate safeguards for clustered observations <sup>27,28</sup>. The research gap addressed here is consequently not simply the development of another trajectory-prediction algorithm, but the formulation of a natural-drift forecasting problem in which the physical sample definition, prediction-time information boundary, and validation unit are aligned with the intended during-drilling application.

Against this background, this study develops a geometry-anchored framework for forecasting short-range natural wellbore drift in near-vertical sections. Future drift is formulated as horizontal displacement conditional on continued natural rotary drilling, and every input to the primary prediction model is restricted to information available at or before the current prediction depth. The current wellbore attitude provides a first-order geometric projection of future displacement, while machine learning estimates the residual departure from this projection using the current state and preceding target-well trajectory. Generalisation is evaluated by complete-well held-out validation over forecast horizons from 10 to 100 m. The analysis further examines the contribution of recent target-well trajectory history, the evolution of repeated short-range forecasts along continuous natural intervals, and the relationship between local natural-drift prediction and regional cumulative horizontal-displacement patterns. Model-family, data-scale, operating-regime, information-boundary, and quality-control sensitivities are evaluated under the same held-out-well framework. The overall objective is to establish how much short-range natural drift can be forecast from strictly prediction-time information while separating natural target-well behaviour from deliberate trajectory-control responses and broader regional directional tendencies.

## 2. Methods

### 2.1 Field data and causal trajectory reconstruction

The field database contained trajectory records, drilling-operation reports, wellhead coordinates, formation tops, formation-attitude records where available, bit records, and post-drilling logs from 51 candidate wells in two blocks of a deep Chinese oilfield. After source normalisation and measured-depth alignment, 316,904 records were obtained on the primary 1 m grid.

Two trajectory representations were maintained for different purposes. A reference trajectory was generated from the normalised trajectory records using gap-bounded two-sided interpolation and was used for future-label construction, reference diagnostics, and reference-anchored visualisations. It was not supplied as an input to any prediction-time model. In contrast, the prediction-time trajectory state was reconstructed by backward as-of assignment. At a prediction or historical depth *t*, XE, YN, inclination, azimuth, and true vertical depth (TVD) were assigned only from a source row with source measured depth no greater than *t*, with a maximum source age of 100 m. Azimuth was handled in the circular domain. Closure distance used its own causal source where available and otherwise was calculated from causal XE and YN. When calculated from the coordinate pair, its effective source depth was taken as the later of the XE and YN source depths.

The same causal rule was applied independently at every historical depth used for feature construction. A historical state at depth *t* could therefore use only source information available at or before that depth, rather than information that became available by the later prediction depth. Endpoints for which a required current or historical trajectory state could not be reconstructed under this rule were excluded. Future trajectory information was confined to reference-label construction and diagnostic analyses.

Formation tops were used to define stratigraphic intervals for the regional and historical-prior analyses. We also evaluated whether adding formation identity, stratigraphic-surface position, and available formation-attitude and dip descriptors to the 23 trajectory variables changed predictive performance (*Supplementary Methods*, *Section S1.8*; *Supplementary Results*, *Section S2.5*).

### 2.2 Natural-drift cohort construction

Eligible natural rotary drilling required rotary speed of at least 30 r/min, weight on bit greater than 1 t, daily footage greater than 0.1 m, and, when the source table contained a pure-drilling-time field, pure drilling time greater than 0.1 h. Operation text was used to identify conflicting or intervention states and was not a substitute for the required numerical rotary-drilling evidence. When operation text was absent, complete qualifying numerical evidence was sufficient.

Records documenting sliding, toolface-controlled drilling, steering, trajectory correction, anti-deviation activity, non-drilling activity, compound or conflicting operating states, or other intervention information were excluded. Ambiguous records were also excluded. Records with rotary speed no greater than 5 r/min, weight on bit greater than 1 t, footage greater than 0.1 m, and positive pump pressure or flow rate were excluded from the natural-rotary cohort as numerical evidence of possible sliding or other low-rotation control, even when the operation text did not explicitly identify sliding.

Eligible 1 m stations were grouped into continuous natural-drilling intervals. For a forecast issued at measured depth *s* with horizon *h*, the current station and every 1 m station through *s+h* were required to remain within the same continuous natural-drilling interval. The complete forecast window was additionally required to remain near vertical, with inclination no greater than 5°, and to contain complete reference coordinates at the current and future endpoints. The future endpoint *s+h* was required to lie strictly before the documented kickoff MD where available. No kickoff restriction was applied when a documented kickoff depth was unavailable. The prediction target is therefore conditional on continued natural rotary drilling throughout the complete forecast horizon.

For the primary 30 m task, an endpoint was eligible only when the current station and all 30 future 1 m stations belonged to the same continuous natural interval, all inclinations were no greater than 5 degrees, the endpoint occurred before any documented kickoff, and the coordinate labels were complete. Thus the evaluated response is explicitly conditional on continued natural rotary drilling throughout the forecast horizon. Coordinate continuity was audited from 30 m before the prediction station through the future endpoint. A window was excluded if any adjacent reference step had a horizontal increment greater than the measured-depth increment multiplied by the sine of the larger adjacent inclination, plus a 0.05 m coordinate-precision tolerance. Quality control also removed observations at or above globally calculated 99.9th-percentile thresholds of dogleg angle, horizontal displacement or absolute walk rate. Eligibility additionally required complete causal current state and complete causal 10 and 30 m histories. The resulting cohort comprised 27,516 endpoints from 196 retained continuous runs in 30 wells; its construction is summarised in **Table S1**. Operation-derived quantities summarised over an entire daily interval, including daily footage and pure drilling time, were used for cohort definition but excluded from the primary prediction-time feature set because their final values were not necessarily known at the prediction depth.

### 2.3 Forecast target and forecasting formulations

The forecasting protocol specified Cartesian horizontal displacement as the response for the held-out-well evaluation. Under the same complete-well folds, we also evaluated the current-attitude tangent projection, direct Cartesian prediction, a tangent-plus-residual formulation, a nested direct formulation, and prediction of angular changes followed by minimum-curvature reconstruction. We also evaluated a label-side Reference-future-angle reconstruction diagnostic.

For a prediction issued at measured depth *s* over a drilled-distance horizon *h*, the reference future horizontal displacement was:

|                                                                                    |        |
|------------------------------------------------------------------------------------|--------|
|                                                                                    
 $$d\_{h}\\left( s \\right) = \\begin{bmatrix}                                       
 XE\_{\\text{ref}}\\left( s + h \\right) - XE\_{\\text{ref}}\\left( s \\right) \\\\  
 YN\_{\\text{ref}}\\left( s + h \\right) - YN\_{\\text{ref}}\\left( s \\right) \\\\  
 \\end{bmatrix}$$                                                                    | Eq (1) |

where XE and YN are referred to as trajectory-local coordinates because the available schema does not directly establish either a wellhead-relative origin or an absolute field-coordinate interpretation.

The first-order geometric forecast used the causal current inclination *I*<sub>*c*</sub> and azimuth *A*<sub>*c*</sub>:

|                                                    |        |
|----------------------------------------------------|--------|
|                                                    
 $$d\_{tan,h}\\left( s \\right) = h\\begin{bmatrix}  
 \\sin{I\_{c}\\sin A\_{c}} \\\\                      
 \\sin{I\_{c}\\cos A\_{c}} \\\\                      
 \\end{bmatrix}$$                                    | Eq (2) |

The machine-learning residual target was:

|                                                                                     |        |
|-------------------------------------------------------------------------------------|--------|
|                                                                                     
 *r*<sub>*h*</sub>(*s*) = *d*<sub>*h*</sub>(*s*) − *d*<sub>*t**a**n*, *h*</sub>(*s*)  | Eq (3) |

and the primary forecast was:

|                                                                                    |        |
|------------------------------------------------------------------------------------|--------|
|                                                                                    
 *d̂*<sub>*r**e**s*, *h*</sub> = *d*<sub>*t**a**n*, *h*</sub> + *α**r̂*<sub>*h*</sub>  | Eq (4) |

where *α* was selected using only outer-training wells.

Direct Cartesian LightGBM instead predicted:

|                                              |        |
|----------------------------------------------|--------|
|                                              
 $${\\widehat{d}}\_{dir,h} = \\begin{bmatrix}  
 \\widehat{\\mathrm{\\Delta}XE\_{h}} \\\\      
 \\widehat{\\mathrm{\\Delta}YN\_{h}} \\\\      
 \\end{bmatrix}$$                              | Eq (5) |

and the nested direct formulation combined this prediction with the tangent projection,

|                                                                                                                           |        |
|---------------------------------------------------------------------------------------------------------------------------|--------|
|                                                                                                                           
 *d̂*<sub>*n**e**s**t**e**d* − *d**i**r*, *h*</sub> = (1−*γ*)*d*<sub>*t**a**n*, *h*</sub> + *γ**d̂*<sub>*d**i**r*, *h*</sub>  | Eq (6) |

where *γ* was selected within the outer-training data.

The angular formulation separately predicted the reference inclination change and wrapped azimuth change,

|                                                                                                                                                                    
 *Δ**I*<sub>*r**e**f*, *h*</sub> = *I*<sub>ref</sub>(*s*+*h*) − *I*<sub>ref</sub>(*s*)                                                                               | Eq (7) |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------|
|                                                                                                                                                                    
 *Δ**A*<sub>*r**e**f*, *h*</sub> = wrap<sub>\[ − 180<sup><sup>∘</sup></sup>, 180<sup><sup>∘</sup></sup>)</sub>\[*A*<sub>ref</sub>(*s*+*h*)−*A*<sub>ref</sub>(*s*)\]  | Eq (8) |

The predicted changes were added to the causal current attitude,

|                                                                                                                                         |        |
|-----------------------------------------------------------------------------------------------------------------------------------------|--------|
|                                                                                                                                         
 $$I\_{2} = I\_{c} + \\widehat{\\mathrm{\\Delta}I\_{h}},A\_{2} = A\_{c} + \\widehat{\\mathrm{\\Delta}A\_{h}}\\text{mod}360^{{^\\circ}}$$  | Eq (9) |

and the resulting single course of length *h* was converted to horizontal displacement using the standard minimum-curvature formulation <sup>5</sup>.

The Reference-future-angle diagnostic inserted the true reference current-to-future angular changes into Eqs. (7) and (8) while retaining the causal current attitude as the reconstruction starting point. This calculation used future reference information and served as a label-side reconstruction diagnostic.

### 2.4 Prediction-time features and residual model

The primary predictor contained 23 variables. Seven represented the causal current state: measured depth, TVD, inclination, azimuth, XE, YN, and closure distance. Eight variables summarised the preceding 10 m trajectory: inclination slope and change, wrapped-azimuth slope and change, closure-distance slope and change, XE slope, and YN slope. The same eight summaries were calculated over the preceding 30 m, giving 23 variables in total.

All historical states entering these summaries satisfied the stepwise causal source rule described in *Section 2.1*. No future trajectory value, future operating state, completed daily drilling summary, post-drilling log, formation-dip descriptor, or offset-well variable was included in the primary predictor.

Within each outer-training set, preprocessing parameters were fitted using training wells only. Predictors were standardised using training-well statistics. When an evaluated model configuration contained missing predictor values, those values were replaced by medians calculated from the training wells. Yeo-Johnson transformations were fitted separately to the eastward and northward residual responses and inverted before physical-scale metrics were calculated <sup>29</sup>. Predictor completeness for the 23-variable trajectory model is reported in *Supplementary Results*, *Section S2.1*.

Separate LightGBM regressors were fitted for the eastward and northward residual components. Model settings were fixed across outer folds and were not selected using outer-test wells. Detailed LightGBM settings and alternative ensemble specifications are provided in *Supplementary Methods*, *Section S1.3*.

### 2.5 Held-out-well validation and statistical evaluation

Generalisation was evaluated using fivefold complete-well GroupKFold cross-validation. Each outer fold contained 24 training wells and 6 held-out test wells. All preprocessing, response transformation, model fitting, and model-weight selection were performed without access to the outer-test wells. Predictions from the five held-out folds were concatenated to form the final out-of-fold evaluation.

Within each outer-training set, fourfold GroupKFold cross-validation was used to select the residual weight *α* and nested-direct weight *γ*. Candidate weights ranged from 0 to 1 in increments of 0.01. Selection minimised pooled displacement-vector MAE across all inner out-of-fold endpoint rows,

|                                                                                                                                                                                                                                           |         |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|
|                                                                                                                                                                                                                                           
 $$L\\left( w \\right) = \\frac{1}{N}\\sum\_{i = 1}^{N}\\sqrt{\\left( \\widehat{\\mathrm{\\Delta}XE\_{i}} - \\mathrm{\\Delta}XE\_{i} \\right)^{2} + \\left( \\widehat{\\mathrm{\\Delta}YN\_{i}} - \\mathrm{\\Delta}YN\_{i} \\right)^{2}}$$  | Eq (10) |

Thus, weight selection was based on pooled two-dimensional displacement error rather than component MAE, RMSE, or an equal-well mean objective.

Performance was evaluated using eastward and northward component R<sup>2</sup>, MAE and RMSE; displacement-vector MAE and RMSE; horizontal displacement-magnitude MAE; and absolute direction error. East-west and north-south sign agreement and quadrant agreement were also calculated. Direction-error sensitivity was evaluated after progressively excluding endpoints with very small reference displacement magnitudes.

For the residual-versus-tangent comparison, errors were first averaged within each held-out well and then compared across wells. We estimated the confidence interval for the equal-well mean MAE difference using 5,000 bootstrap resamples of wells. For the matched target-only versus target-plus-offset comparison in *Section 2.8*, we used 20,000 well-level bootstrap resamples. Inference therefore used wells, rather than endpoint rows, as statistical replicates.

### 2.6 Multi-horizon and rolling analyses

The same endpoint definition and held-out-well protocol were applied at 10, 20, 30, 50, 60 and 100 m. For each horizon, endpoint eligibility and causal inputs were reconstructed so that the complete future path remained within a natural interval, the coordinate-continuity audit covered the preceding 30 m and the entire future path, and every input source row remained at or before the prediction MD. This produced 31,349, 29,408, 27,516, 24,078, 22,533 and 17,165 endpoints, respectively. Models and shrinkage were refitted for every horizon; a longer-horizon result was therefore not produced by recursively applying the 30 m model. A common-endpoint sensitivity additionally restricted all horizons to the 17,073 stations in 29 wells eligible at every tested distance. The 30 m horizon was used for the primary representation, ablation and interpretation analyses because it supplied a practically short look-ahead with a large cohort. The horizon experiment was designed to quantify how displacement-vector error changes with look-ahead distance, not to prescribe one operating horizon for every application.

Repeated 30 m out-of-fold forecasts were examined along continuous natural-drilling intervals. Among wells containing at least one eligible continuous interval with 120 or more prediction rows, the longest qualifying interval was identified for each well. One interval per block was then selected using a prespecified pooled-MAE proximity rule: among the qualifying intervals, its displacement-vector MAE was closest to the pooled out-of-fold MAE.

For the plan-view visualisation, the reference and predicted displacement vectors at each prediction station were placed at the same reference current XE/YN. Predicted current positions were not propagated recursively between stations. The resulting plots therefore represent reference-anchored rolling displacement forecasts rather than prediction-time absolute trajectories.

A separate analysis evaluated prediction-time absolute endpoints. The causal absolute prediction was:

|                                                                              |         |
|------------------------------------------------------------------------------|---------|
|                                                                              
 *p̂*<sub>abs</sub>(*s*+*h*) = *p*<sub>*c*</sub>(*s*) + *d̂*<sub>*h*</sub>(*s*)  | Eq (11) |

where *p*<sub>*c*</sub>(*s*) is the causal current XE/YN estimate. The comparison endpoint was constructed from the reference current position and the reference future displacement. This analysis was reported separately because it includes error in the causal estimate of current position in addition to displacement-forecast error. Results stratified by the source depth of the causal current coordinates are reported in **Table S6**.

### 2.7 Regional cumulative horizontal-displacement direction

Regional cumulative trajectory behaviour was analysed separately from the operation-screened local natural-drift cohort. The primary stratigraphic intervals were the surface-to-Triassic-bottom and Triassic-to-Silurian-bottom intervals. Full-well summaries were additionally constructed for the historical-prior analyses.

For a complete stratigraphic segment, the start and end formation-boundary mismatch could not exceed 1.5 m, and minimum-curvature integration had to cover at least 99% of the requested segment. A strict prior-eligible segment additionally required maximum inclination no greater than 5°, and its endpoint had to lie strictly before the documented kickoff MD where kickoff information was available. No kickoff restriction was applied where a documented kickoff depth was unavailable. These strict segment criteria concerned trajectory and geometric eligibility and did not apply the pointwise operation-state screening used for the primary natural-drift endpoint cohort.

Cumulative eastward and northward displacement over each segment was calculated from the available trajectory using minimum-curvature integration <sup>5</sup>. Directional statistics used one equal observation per well. Directions were summarised using 30° circular histograms, circular mean direction, mean resultant length R, and the Rayleigh test for angular uniformity <sup>30,31</sup>. We limited confirmatory interpretation to subsets containing at least five strict prior-eligible segments and reported smaller subsets descriptively.

Complete and strict cumulative-segment counts were calculated separately to describe the availability of the regional segment summaries. These summary-level eligibility criteria were not imposed as an additional requirement on every local offset-well residual used in the matched experiment described below.

### 2.8 Target-well history and time-ordered offset-well prior

We evaluated the contribution of target-well trajectory history using three otherwise identical unshrunk LightGBM residual models. The first used the seven current-state variables; the second added the eight preceding-10 m summaries; and the third additionally included the eight preceding-30 m summaries. No residual shrinkage was applied in this comparison. We also applied the inner-fold residual-weight procedure described in *Section 2.5* to the complete 23-variable model.

We evaluated offset-well information as a separate historical prior. Candidate neighbours had to belong to the same block as the target well and to the corresponding outer-training set. Temporal ordering required the neighbour’s last report date to precede the target well’s first report date. For the matched target-plus-offset comparison, we selected the three eligible historical wells with the smallest wellhead distance and repeated the construction with one and five neighbours.

For each selected neighbour, eligible local 30 m tangent residuals within the major stratigraphic segment containing the target endpoint were used. The eastward and northward residual components for each neighbour were summarised by their corresponding segment medians. Valid neighbour residuals were combined using normalised inverse wellhead-distance weights,

|                                                                                                      |         |
|------------------------------------------------------------------------------------------------------|---------|
|                                                                                                      
 $$w\_{j} = \\frac{1/max\\left( d\_{j},1m \\right)}{\\sum\_{k}^{}{1/max\\left( d\_{k},1m \\right)}}$$  | Eq (12) |

where *d*<sub>*j*</sub> is the wellhead distance between the target well and neighbour *j*. The resulting offset prior was:

|                                                        |         |
|--------------------------------------------------------|---------|
|                                                        
 $$r\_{offset,h} = \\sum\_{j}^{}{w\_{j}\\begin{bmatrix}  
 {\\widehat{r}}\_{E,j} \\\\                              
 {\\widehat{r}}\_{N,j} \\\\                              
 \\end{bmatrix}}$$                                       | Eq (13) |

where *r̂*<sub>*E*, *j*</sub> and *r̂*<sub>*N*, *j*</sub> are the segment-median eastward and northward eligible local 30 m tangent residuals. If no valid historical prior was available, both offset-prior components were set to zero.

The matched target-plus-offset forecast was:

|                                                                                                                                        |         |
|----------------------------------------------------------------------------------------------------------------------------------------|---------|
|                                                                                                                                        
 *d̂*<sub>*h*</sub> = *d*<sub>*t**a**n*, *h*</sub> + *α**r̂*<sub>*t**a**r**g**e**t*, *h*</sub> + *β**r*<sub>*o**f**f**s**e**t*, *h*</sub>  | Eq (14) |

Both *α* and *β* were selected jointly using grouped inner validation within the outer-training wells. Selection used the same pooled displacement-vector MAE objective defined in **Eq. (10)**. Held-out target wells were never used to construct their historical prior.

Strict cumulative-segment eligibility defined the regional summary subsets and associated segment-availability counts but was not imposed on every neighbour contributing to the local residual prior. We estimated the matched prior from eligible local 30 m residuals and separately compared gross-segment, four-quantity segment, full-well, and one-, three-, and five-neighbour constructions.

Implementation details for the alternative tree and recurrent models are given in *Supplementary Methods*, *Sections S1.3–S1.4*; the offset-well prior and aligned-scale reconstructions are described in *Sections S1.5–S1.6*; and model interpretation, block transfer, additional-input, source-spacing, and absolute-endpoint analyses are described in *Sections S1.7–S1.9*.

## 3. Results

### 3.1 Target representation and geometry-anchored forecasting

Directly representing the future horizontal displacement in Cartesian components yielded positive held-out-well coefficients of determination at 30 m (R<sup>2</sup>*=*0.813 for east displacement and R<sup>2</sup>*=*0.852 for north displacement; **Fig. 1a**). In contrast, predicting changes in inclination and azimuth produced negative R<sup>2</sup> values (*-*0.052 and *-*0.099, respectively; **Fig. 1a**). Transforming those angular predictions back to coordinates by minimum-curvature reconstruction resulted in a displacement-vector MAE of 0.1098 m and a direction MAE of 17.38 degrees.


**Fig. 1. Target representation and future-displacement formulation.** *(a) Pooled out-of-fold R<sup>2</sup> for eastward displacement, northward displacement, inclination change and azimuth change over 30 m. (b) Horizontal displacement-vector MAE for direct Cartesian prediction, current-attitude tangent projection, nested direct blending, nested tangent-plus-residual prediction, angular prediction followed by minimum-curvature conversion and the Reference-future-angle diagnostic. (c) Vector MAE in each of the five held-out-well folds; points denote folds and black bars denote medians. (d) Displacement-vector MAE plotted against direction MAE; colours identify the six formulations. Preprocessing and nested weights were fitted using outer-training wells only. The Reference-future-angle diagnostic used label-side future angles and was not available to any forecast.*

The direct Cartesian LightGBM model had a displacement-vector MAE of 0.1283 m, compared with 0.1085 m for the current-attitude tangent forecast (**Fig. 1b**). Nesting a direct model around the geometric forecast reduced MAE to 0.10497 m, and the prespecified nested residual formulation reached 0.10606 m. The nested direct formulation therefore had a numerically lower pooled MAE by 0.00109 m; no paired interval was calculated for the difference between these two formulations. Fold-specific errors are shown in **Fig. 1c**. A Reference-future-angle diagnostic using label-side future angular changes achieved 0.0686 m and 11.44 degrees and was not available to any forecast. The mean tangent displacement at 30 m was 0.3691 m, whereas the mean magnitude of the final weighted correction was 0.0185 m. The joint displacement-vector and direction errors of all formulations are compared in **Fig. 1d**.

### 3.2 Held-out-well performance at the 30 m horizon

Across all 27,516 held-out endpoints, the final residual model achieved component R2 values of 0.855 east and 0.880 north (**Figs. 2a** and **b**). The corresponding component MAEs were 0.0673 and 0.0671 m, and RMSEs were 0.1090 and 0.1044 m. Horizontal displacement-vector MAE was 0.1061 m, vector RMSE was 0.1509 m and displacement-magnitude MAE was 0.0614 m; the reference-versus-predicted magnitude distribution is shown in **Fig. 2c**. Direction MAE was 17.41 degrees; 84.9% and 91.0% of predictions were within 30 degrees and 45 degrees of the reference direction, respectively (**Fig. 2d**). East-west and north-south sign agreement reached 90.1% and 90.8%, and 82.0% of endpoints were assigned to the correct quadrant.


**Fig. 2. Out-of-fold predictions of future 30 m displacement.** *(a,b) Reference and predicted eastward and northward displacements; hexagon colour represents sample count on a logarithmic scale, and dashed lines denote identity. (c) Reference and predicted horizontal displacement magnitude; hexagon colour uses the same density definition. (d) Empirical cumulative distribution of absolute direction error; vertical lines mark 30 degrees and 45 degrees. The panels contain 27,516 endpoints from 30 wells evaluated by fivefold grouped cross-validation.*

Relative to the current-attitude tangent, the mean per-well change in displacement-vector MAE was -0.00282 m (95% well-bootstrap interval *-*0.00492 to *-*0.00090 m), and 22 of 30 wells improved (**Fig. S1c**). This comparison is distinct from the 0.0185 m mean magnitude of the weighted correction: the latter describes how far the displacement forecast was moved, whereas the former describes the net error reduction after that move. Direction MAE was 16.88 degrees for the tangent and 17.41 degrees for the final model. Excluding endpoints with reference displacement below 0.02, 0.05 and 0.10 m reduced direction MAE to 17.05 degrees, 16.56 degrees and 15.25 degrees, respectively, while retaining 99.4%, 97.6% and 90.4% of the cohort (**Table S2**). Repeating the primary analysis without percentile-based trajectory-quality exclusions changed displacement-vector MAE from 0.10606 m (27,516 endpoints) to 0.10638 m (27,549 endpoints; **Table S4**). A 30 m source-row-gap limit on the future label window retained 27,368 endpoints (99.5%) and produced an MAE of 0.10527 m. Restricting the same criterion to coarsely sampled source-row series retained 18,854 endpoints (68.5%; 23 wells) and produced an MAE of 0.10526 m (**Table S5**).

### 3.3 Forecast error increased monotonically with look-ahead distance

The final residual model’s displacement-vector MAE increased from 0.0278 m at 10 m to 0.0640 m at 20 m, 0.1061 m at 30 m, 0.2013 m at 50 m, 0.2503 m at 60 m and 0.4611 m at 100 m (**Fig. 3b**). Direction MAE increased from 13.09 degrees to 24.36 degrees over the same range (**Fig. 3c**). Component R<sup>2</sup> values across horizons are shown in **Fig. 3a**. The number of eligible endpoints decreased from 31,349 at 10 m to 17,165 at 100 m because the complete future interval had to remain within a continuous natural section, pass the coordinate-continuity audit and have all prediction-time inputs causally available.


**Fig. 3. Prediction-horizon sensitivity.** *(a) Pooled out-of-fold R<sup>2</sup> for eastward and northward displacement at 10, 20, 30, 50, 60 and 100 m. (b) Displacement-vector MAE and (c) direction MAE for direct Cartesian prediction, current-attitude tangent projection, nested direct blending and nested residual prediction. (d) Direct-blend and residual weights selected within each outer training fold. The grey band and dotted line identify the 30 m primary analysis horizon.*

The current-attitude tangent remained a strong reference at every distance, and the nested residual forecast reduced the pooled displacement-vector MAE at every tested horizon; its fold-specific inner-selected weights are shown in **Fig. 3d**. On the 17,073 endpoints in 29 wells eligible at every horizon, residual-model MAE was 0.0264, 0.0609, 0.1009, 0.1920, 0.2412 and 0.4573 m, preserving the monotonic increase independently of changing cohort composition (**Table S3**).

### 3.4 Reference-anchored rolling forecasts along continuous natural intervals

For the representative interval in block A (2,064-3,096 m), repeated 30 m displacement forecasts had a vector MAE of 0.108 m and direction MAE of 13.1 degrees (**Figs. 4a** and **b**). The representative block B interval (2,810-3,199 m) achieved 0.100 m and 17.9 degrees, respectively (**Figs. 4c** and **d**). Both displayed paths were placed at the same reference current coordinate at every prediction station, so the plan-view panels show the evolution of reference-anchored displacement forecasts rather than a fully prediction-time-available absolute position forecast.


**Fig. 4. Reference-anchored rolling displacement forecasts over 30 m in two held-out intervals.** *(a,c) Plan-view coordinates obtained by placing the reference trajectory and the out-of-fold predicted displacement at the same reference current XE/YN for each station. The panels are visualizations of displacement forecasts, not fully prediction-time-available absolute endpoint forecasts. (b,d) Reference and predicted 30 m horizontal displacement magnitude against current measured depth. The displayed interval in each block was selected by the prespecified representativeness rule described in Section 2.6. The intervals span 2,064-3,096 m and 2,810-3,199 m; centred annotations report displacement-vector and direction MAE.*

The reported 0.10606 m primary metric compares reference displacement with predicted displacement and is independent of an absolute current-coordinate anchor. In a separate full-cohort audit, reconstructing prediction-time absolute endpoints as causal current XE/YN plus predicted displacement, and comparing them with reference current XE/YN plus reference future displacement, yielded an MAE of 0.16227 m. When both causal coordinate source MDs equalled the prediction MD (7,761 endpoints), the vector and causal-absolute MAEs were 0.11415 and 0.11415 m; when either source row preceded the prediction MD (19,755 endpoints), they were 0.10288 and 0.18117 m. Causal absolute-endpoint error had a median of 0.10945 m, a 90th percentile of 0.35934 m and a maximum of 1.92083 m. These results distinguish displacement-vector skill from the additional error associated with an as-of current-position estimate. Neither reconstruction is an autonomous trajectory rolled forward from a single initial state.

### 3.5 Regional cumulative horizontal-displacement direction across stratigraphic intervals

Cumulative horizontal-displacement directions in the surface-to-Triassic-bottom interval were concentrated in both study blocks (**Figs. 5a** and **b**). Using one equal directional observation from each well with a strict prior-eligible segment, block A included 18 wells, with a circular mean direction of 173.1°, a mean resultant length *R=*0.909, and Rayleigh *p&lt;*0.001. Block B included 11 wells, with a mean direction of 161.7°, *R=*0.808, and *p&lt;*0.001. The cumulative horizontal displacement in both blocks was therefore concentrated toward the southern sector of the local coordinate system.


**Fig. 5. Cumulative drift direction across major stratigraphic intervals.** *One-well-one-vote 30-degree directional histograms are shown for the surface-to-Triassic-bottom interval in blocks A and B (a,b) and the Triassic-to-Silurian-bottom interval in blocks A and B (c,d). The radial scale represents the percentage of wells in each 30-degree bin. Grey bars denote complete segments under all recorded operations, teal bars denote strict prior-eligible segments, and arrows mark the circular mean of the strict subset. Panel annotations give strict/complete well counts, circular mean, mean resultant length R and Rayleigh-test results; panel d contains three strictly eligible wells and is designated exploratory.*

Directional coherence was weaker in the Triassic-to-Silurian-bottom interval. Block A contained nine wells with a strict prior-eligible segment, with a circular mean of 174.0° and a mean resultant length *R=*0.449; the Rayleigh test did not reject angular uniformity (*p=*0.167; **Fig. 5c**). Block B contained only three wells with a strict prior-eligible segment and was below the prespecified minimum of five wells for confirmatory interpretation (**Fig. 5d**). The regional analysis therefore identified coherent cumulative horizontal-displacement direction in the well-supported upper stratigraphic interval, rather than a single directional tendency that applied uniformly across all stratigraphic intervals or to every local 30 m natural-drift displacement.

### 3.6 Incremental information from target-well history and offset wells

Coverage for the three cumulative offset-well segments is summarised in **Fig. 6a**. Before shrinkage, the residual predictor using current state alone had a displacement-vector MAE of 0.1404 m (**Fig. 6b**). Adding the preceding 10 m trajectory reduced it to 0.1321 m; adding the 30 m history reduced it further to 0.1201 m. After inner-fold shrinkage, the complete target-only forecast achieved the final 0.10606 m MAE reported above.


**Fig. 6. Offset-well coverage, target-well history and prior sensitivity.** *(a) Numbers of wells with complete and strict prior-eligible statistics for surface-to-Triassic, Triassic-to-Silurian and full-well intervals. (b) Displacement-vector MAE for the tangent, current-state residual model, additions of 10 m and 30 m target-well history, and nested residual shrinkage. (c) Displacement-vector MAE without an offset-well prior and with gross-segment, four-quantity segment, full-well and K=1,3,5 prior-construction variants; the final matched model used a two-component segment residual prior. (d) Target-well and offset-well residual weights selected within the outer training wells. Block, date, fold membership, wellhead distance, neighbour count and completeness were selection or audit variables rather than model inputs.*

Within the unshrunk construction experiment, the target-only and tested offset-prior formulations produced displacement-vector MAEs from 0.1193 to 0.1238 m (**Fig. 6c**). In the matched comparison after nested shrinkage, the target-only model achieved 0.106059 m and the target-plus-three-offset-well model achieved 0.106047 m. The mean per-well MAE increment was *+*0.000013 m (95% well-bootstrap interval *-*0.000234 to *+*0.000250 m), and 10 of 30 wells improved. The training-only target and offset weights are reported in **Fig. 6d**. Thus the regional cumulative pattern did not supply a stable additional correction to the local 30 m displacement once target-well state and backward history were included.

## 4. Discussion

The results indicate that short-range natural wellbore drift in near-vertical sections can be forecast primarily from the current trajectory geometry, with recent target-well history providing a smaller residual correction. Over a short along-hole distance, current inclination and azimuth define the first-order horizontal continuation of the borehole, consistent with standard directional-survey geometry <sup>5</sup>. The learned correction was comparatively small but produced a measurable reduction in displacement-vector error across held-out wells. Importantly, this improvement concerned horizontal displacement-vector accuracy rather than direction accuracy, because direction MAE did not improve relative to the tangent projection. The nested direct formulation achieved a numerically lower pooled MAE by 0.00109 m; no paired interval was calculated for the difference between the two formulations. The geometry-anchored residual formulation provides an explicit decomposition of geometric continuation and the learned departure from that continuation. The tangent should therefore be regarded as a kinematic reference rather than a complete representation of the formation, bit and BHA response. More broadly, recent subsurface studies have increasingly combined physical structure with data-driven learning rather than relying solely on unconstrained black-box models <sup>32</sup>.

Against this strong geometric baseline, the evaluated recurrent sequence models offered little additional benefit beyond the geometry-anchored tabular formulation. LSTM-, GRU-, mechanics-informed and lightweight sequence models have recently been developed for wellbore trajectory or build-up-rate prediction <sup>22,23,33,34</sup>, while hybrid bit-projection systems have combined kinematic projection with data-driven correction for directional drilling <sup>35</sup>. In the present operation-filtered near-vertical task, however, GRU and LSTM produced numerically similar MAEs to the tabular residual formulation, whereas the direct tree models were less accurate (**Figs. S1a** and **b**). This suggests that the additional capacity of the evaluated GRU and LSTM architectures did not substantially alter the dominant predictive structure of the present problem. Held-out-well permutation and SHAP analyses likewise showed the strongest predictive reliance on current trajectory geometry, particularly current azimuth (**Fig. S3**), although these attributions should not be interpreted causally. In the unshrunk ablation, adding the preceding target-well trajectory reduced displacement-vector error, indicating useful local path dependence. This history may summarise the recent response of the coupled formation, bit, BHA and drilling system, but its predictive value does not by itself identify the physical cause of the observed drift.

Forecast distance introduced a clear trade-off between look-ahead and accuracy. Error increased monotonically from 10 to 100 m in independently fitted horizon-specific models, and the same ordering remained when all horizons were evaluated at common physical prediction locations. The trend therefore did not arise solely from changes in the evaluated endpoint cohort. Thirty metres should consequently be regarded as the primary experimental horizon rather than a universal operational optimum. In practice, the appropriate horizon will depend on survey frequency, required intervention lead distance and acceptable displacement error. The rolling formulation allows forecasts to be updated as new causal trajectory states become available, whereas prediction of an absolute future endpoint additionally depends on the accuracy and recency of the current-coordinate estimate.

The regional and local analyses suggest a potentially important scale dependence. Formation attitude and anisotropic rock response can generate systematic borehole tendencies <sup>12,14</sup>, and the separate stratigraphic analysis identified a coherent cumulative horizontal-displacement direction in the well-supported upper interval. However, this formation-scale cumulative pattern was not accompanied by a stable additional correction to local 30 m natural-drift prediction when the tested time-ordered same-block offset prior was added. This result is specific to the tested major-stratigraphic-segment prior and leaves open whether more locally aligned offset-well trajectories contain short-range predictive information. The tested priors summarised major stratigraphic intervals that were substantially longer than the 10 to 100 m prediction horizons. Although segment displacement was calculated from the full trajectory using minimum-curvature integration, the resulting segment-scale information was compressed into only a small number of displacement and residual summaries. Local build, drop and walk variations could therefore be averaged or mutually cancelled, while wells within the same major interval were not necessarily aligned at the same local stratigraphic or mechanical position. Related ahead-of-bit work has demonstrated the potential value of matching current observations with locally comparable historical signals <sup>36</sup>. This leads to a testable hypothesis: higher-resolution offset-well trajectories aligned by local stratigraphic position may preserve short-range predictive information that is lost in formation-scale summaries.

Available formation and dip descriptors, recorded bit information, completed-interval drilling summaries and post-drilling logs did not provide stable incremental accuracy once current trajectory state and recent history were available (**Figs. S5a–c**). These comparisons quantify the incremental predictive value of the available representations rather than the physical importance of the underlying factors. Recent studies continue to show that wellbore response and trajectory design depend on geological heterogeneity, geomechanical conditions and drilling-system mechanics <sup>18,30,37-42</sup>. One plausible interpretation is that the available variables were too incomplete, coarsely aligned or insufficiently resolved to add stable short-range predictive information after the observed target-well trajectory was known. Future work should therefore prioritise improved physical and spatial alignment rather than simply increasing the number of variables, including locally resolved formation-relative depth, higher-resolution BHA and bit histories, time-resolved drilling parameters, and locally aligned offset-well trajectory windows.

Several limitations define the scope of these conclusions. First, the forecast is conditional on the complete future horizon remaining within natural rotary drilling. It does not predict the realised trajectory after subsequent steering or correction, and retrospective cohort construction may underrepresent deviations that prompted early intervention. Second, densely overlapping 1 m endpoints within the same well are not statistically independent, which motivated complete-well validation and well-level inference; grouped validation is important when observations share hierarchical or spatial dependence <sup>27</sup>. The main displacement-vector conclusion remained similar under stricter source-row spacing, alternative alignment scales and removal of percentile-based trajectory-quality exclusions (**Fig. S2**; **Tables S4** and **S5**), although uncertainty in the provenance and measurement quality of the original trajectory sources remains. Third, both blocks originated from the same field database, so leave-one-block-out testing represents an internal transfer stress test rather than external-field validation (**Fig. S4d**). Finally, the present records support forecasting rather than causal drilling-control recommendations. A prospective extension should combine online drilling-state recognition, time-resolved command and response records, higher-resolution geological and offset-well alignment, and external-field validation. Recent work on drilling-state recognition, bit projection, trajectory-control calibration and closed-loop trajectory optimization illustrates the additional measurement and control structure required for such a prospective extension <sup>43-45</sup>. Such a design would allow two distinct questions to be addressed separately: how natural drift is expected to evolve if rotary drilling continues, and how deliberate control actions alter that evolution.

## 5. Conclusion

We developed a complete-well-validated method for forecasting natural wellbore drift as a future horizontal displacement conditional on continued natural rotary drilling. Strictly causal current attitude supplied most of the 10-100 m displacement geometry, while a shrunken LightGBM residual reduced 30 m vector MAE from 0.1085 to 0.1061 m and lowered error in 22 of 30 held-out wells. Error increased monotonically with look-ahead distance, including on a common endpoint cohort, and reference-anchored rolling visualizations followed the evolution of representative natural intervals. Regional cumulative direction was coherent in the well-populated upper stratigraphic interval, but a time-ordered offset-well prior did not add stable local accuracy after target-well state and backward history were included. Absolute while-drilling endpoint reconstruction additionally depends on the causal current-position estimate and is reported separately from displacement-vector performance.

## References

<https://doi.org/10.11911/syztjs.2024024>

<https://doi.org/10.1016/S1876-3804(24)60470-2>

<https://doi.org/10.1007/s40948-016-0038-y>

<https://doi.org/10.2118/5070-PA>

<https://doi.org/10.2118/84246-PA>

<https://doi.org/10.2118/170861-PA>

<https://doi.org/10.1016/j.petlm.2021.03.008>

<https://doi.org/10.2118/133417-PA>

<https://doi.org/10.3389/fenrg.2022.1073135>

<https://doi.org/10.7623/syxb199002011>

<https://doi.org/10.1016/0148-9062(81)90003-6>

<https://doi.org/10.7623/syxb199302012>

<https://doi.org/10.7623/syxb199402014>

<https://doi.org/10.2118/19571-PA>

<https://doi.org/10.1016/j.geoen.2024.213085>

<https://doi.org/10.1016/j.jngse.2017.02.019>

<https://doi.org/10.1016/j.petrol.2019.03.041>

<https://doi.org/10.1016/j.petrol.2020.107883>

<https://doi.org/10.1038/s41598-025-89826-z>

<https://doi.org/10.1080/10916466.2023.2193608>

<https://doi.org/10.3390/math11061297>

<https://doi.org/10.1109/ACCESS.2023.3347611>

<https://doi.org/10.1145/2382577.2382579>

<https://doi.org/10.1111/ecog.02881>

<https://doi.org/10.1186/1471-2105-7-91>

<https://doi.org/10.1093/biomet/87.4.954>

<https://doi.org/10.1016/j.geoen.2024.212736>

<https://doi.org/10.1016/j.geoen.2025.213713>

<https://doi.org/10.1016/j.geoen.2024.213594>

<https://doi.org/10.1007/s40747-026-02321-4>

<https://doi.org/10.1016/j.geoen.2024.212987>

<https://doi.org/10.1016/j.geoen.2024.213318>

<https://doi.org/10.1038/s41598-026-48924-2>

<https://doi.org/10.1038/s41598-025-34235-5>

<https://doi.org/10.1016/j.geoen.2025.213647>

<https://doi.org/10.1016/S1876-3804(26)60734-3>

<https://doi.org/10.1016/S1876-3804(18)30068-5>

<https://doi.org/10.1016/S1876-3804(25)60607-0>

<https://doi.org/10.1016/j.petlm.2024.06.003>

<https://doi.org/10.1016/j.geoen.2024.213642>

<https://doi.org/10.1016/j.geoen.2024.213479>

1 Gao, D. & Huang, W. Research and Development Suggestions on Theory and Techniques in Ultra-Deep Well Engineering. *Petroleum Drilling Techniques* **52**, 1-11 (2024). 2 He, D. *et al.* Research progress and key issues of ultra-deep oil and gas exploration in China. *Petroleum Exploration and Development* **50**, 1333-1344 (2023). 3 Ma, T., Chen, P. & Zhao, J. Overview on vertical and directional drilling technologies for the exploration and exploitation of deep petroleum resources. *Geomechanics and Geophysics for Geo-Energy and Geo-Resources* **2**, 365-395 (2016). 4 Bradley, W. B. Factors Affecting the Control of Borehole Angle In Straight and Directional Wells. *Journal of Petroleum Technology* **27**, 679-688 (1975). 5 Sawaryn, S. J. & Thorogood, J. L. A Compendium of Directional Calculations Based on the Minimum Curvature Method. *SPE Drilling & Completion* **20**, 24-36 (2005). 6 Liu, Z. & Samuel, R. Wellbore-Trajectory Control by Use of Minimum Well-Profile-Energy Criterion for Drilling Automation. *SPE Journal* **21**, 449-458 (2016). 7 Weijermans, P., Ruszka, J., Jamshidian, H. & Matheson, M. in *SPE/IADC Drilling Conference* SPE-67715-MS (2001).8 Jing, J., Ye, W., Cao, C. & Ran, X. Actual wellbore tortuosity evaluation using a new quasi-three-dimensional approach. *Petroleum* **8**, 118-127 (2022). 9 Ekseth, R. *et al.* High-Integrity Wellbore Surveying. *SPE Drilling & Completion* **25**, 438-447 (2010). 10 Lubinski, A. & Woods, H. B. Factors affecting the angle of Inclination and Dog-Legging in Rotary Bore Holes. *Drilling And Production Practice* (1953). 11 Xi, C., Zhang, W., Zhang, N. & Chu, H. Study on factors affecting vertical drilling bottom hole assembly performance and a new bottom hole assembly design method considering formation uncertainties. **Volume 10 - 2022** (2022). 12 Gao, D. & Liu, X. The Effect of An Orthotropic Formation on Bore Hole Deviation. *Acta Petrolei Sinica* **11**, 98-105 (1990). 13 Brown, E. T., Green, S. J. & Sinha, K. P. The influence of rock anisotropy on hole deviation in rotary drilling— A review. *International Journal of Rock Mechanics and Mining Sciences &amp; Geomechanics Abstracts* **18**, 387-401 (1981). 14 Gao, D. A Method for The Evaluation of Formation Anisotropy. *Acta Petrolei Sinica* **14**, 96-101 (1993). 15 Gao, D. A Diagrammatic Method for Drilling Charactoristics of Formation Anisotropy And Drill Bit. *Acta Petrolei Sinica* **15**, 126-132 (1994). 16 Brett, J. F., Warron, T. M. & Bohr, S. M. Bit Whirl—A New Theory of PDC Bit Failure. *SPE Drilling Engineering* **5**, 275-281 (1990). 17 Menand, S., Sellami, H., Simon, C., Besson, A. & Da Silva, N. in *IADC/SPE Drilling Conference* SPE-74459-MS (2002).18 Chen, F. *et al.* Optimizing the wellbore trajectory of directional wells considering wellbore stability Subjected to the non-independence and uncertainty of geomechanical parameters. *Geoenergy Science and Engineering* **241**, 213085 (2024). 19 Hegde, C. & Gray, K. E. Use of machine learning and data analytics to increase drilling efficiency for nearby wells. *Journal of Natural Gas Science and Engineering* **40**, 327-335 (2017). 20 Klyuchnikov, N. *et al.* Data-driven model for the identification of the rock type at a drilling bit. *Journal of Petroleum Science and Engineering* **178**, 506-516 (2019). 21 Tripathi, A. M., DuttaBaruah, R. & Subbiah, S. Oil well drilling activities recognition using a hierarchical classifier. *Journal of Petroleum Science and Engineering* **196**, 107883 (2021). 22 Gao, Y., Wang, N. & Li, F. Steering drilling wellbore trajectory prediction based on the NOA-LSTM-FCNN method. *Scientific Reports* **15**, 5215 (2025). 23 Huang, M., Zhou, K., Wang, L. & Zhou, J. Application of long short-term memory network for wellbore trajectory prediction. *Petroleum Science and Technology* **42**, 3185-3204 (2024). 24 Yan, B. *et al.* A Random Forest-Based Method for Predicting Borehole Trajectories. *Mathematics* **11**, 1297 (2023). 25 Gao, Y., Wang, N. & Ma, Y. L2-SSA-LSTM Prediction Model of Steering Drilling Wellbore Trajectory. *IEEE Access* **12**, 450-461 (2024). 26 Kaufman, S., Rosset, S., Perlich, C. & Stitelman, O. Leakage in data mining: Formulation, detection, and avoidance. **6**, Article 15 (2012). 27 Roberts, D. R. *et al.* Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* **40**, 913-929 (2017). 28 Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* **7**, 91 (2006). 29 Yeo, I. K. & Johnson, R. A. A new family of power transformations to improve normality or symmetry. *Biometrika* **87**, 954-959 (2000). 30 Chen, D. *et al.* An artificial intelligent well trajectory design method combining both geological and engineering objectives. *Geoenergy Science and Engineering* **236**, 212736 (2024). 31 Mardia, K. V. & Jupp, P. E. *Directional Statistics*. (1999).32 Sinha, U. & Dindoruk, B. Review of physics-informed machine learning (PIML) methods applications in subsurface engineering. *Geoenergy Science and Engineering* **250**, 213713 (2025). 33 Li, Z. *et al.* Integrating mechanics and machine learning for build-up rate prediction. *Geoenergy Science and Engineering* **246**, 213594 (2025). 34 Wu, T., Shi, Y., Xu, L., Liao, H. & Li, W. Well path lightweight prediction model construction method for rotary steerable system based on composite knowledge distillation. *Complex & Intelligent Systems* **12**, 158 (2026). 35 Zhang, Y. *et al.* A data-driven bit projection system with motor yield prediction and advisory for directional drilling and well trajectory control. *Geoenergy Science and Engineering* **239**, 212987 (2024). 36 Mohagheghian, E. *et al.* Data-driven prediction of drilling strength ahead of the bit. *Geoenergy Science and Engineering* **243**, 213318 (2024). 37 Bhattacherjee, R., Ahmed, N. & Sutradhor, S. S. From deviation risk to trajectory complexity: machine learning-based deviation characterization and tortuosity analysis for wellbore quality assessment. *Scientific Reports* **16**, 20521 (2026). 38 Guo, S. *et al.* An integrated geomechanical–drill string trajectory optimization method for initial wellbore design. *Scientific Reports* **16**, 4146 (2026). 39 Wang, Z. *et al.* Multi-objective optimization of the wellbore trajectory considering both geological and engineering factors. *Geoenergy Science and Engineering* **246**, 213647 (2025). 40 Chen, Z. *et al.* A multi-agent collaborative framework with human-in-the-loop for well log interpretation and applications. *Petroleum Exploration and Development* **53**, 900-914 (2026). 41 Zhang, D., Chen, Y. & Meng, J. Synthetic well logs generation via Recurrent Neural Networks. *Petroleum Exploration and Development* **45**, 629-639 (2018). 42 Chen, Z. *et al.* Artificial intelligence large model for logging curve reconstruction. *Petroleum Exploration and Development* **52**, 842-854 (2025). 43 Li, F., Song, H. & Wang, Y. Drilling dynamics measurement of drilling motors and its application in recognition of motor operation states through machine learning. *Petroleum* **10**, 608-619 (2024). 44 Saavedra Jerez, L., Cayeux, E. & Sui, D. Automatic calibration of systematic biases in directional drilling control for planar and non-planar curves. *Geoenergy Science and Engineering* **246**, 213642 (2025). 45 Sun, S., Gao, Y., Sun, X., Wu, J. & Chang, H. Intelligent Optimization of Horizontal Wellbore Trajectory Based on Reinforcement Learning. *Geoenergy Science Engineering* (2024).
