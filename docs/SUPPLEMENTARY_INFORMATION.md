# Forecast geometry and learning

The horizontal tangent is (sin I sin A, sin I cos A) for inclination I and azimuth A clockwise from north. A correction r is the difference between the forecast displacement per metre and this tangent. At distance H the correction to tangent displacement is r times H²/30 up to 30 m and r times (2H − 30) beyond it. The displacement and its slope are continuous at 30 m.

## Model kernels

In learning.py, inputs accepts a tuple of history matrix, unit axis, perpendicular axis and usable-history mask. Each matrix row starts with inclination, depth since survey, two axis components and the mask. Five blocks follow, newest first, each with two local departure components, two tangent-change components (both scaled to 30 m) and interval length. Reports contain operating features available before the origin. The second frame uses capped recent departures with weights 0.5, 0.3 and 0.2.

Fit on training wells only. fit_forecast estimates signed changes. calibrated_vector uses one protocol and fold at a time and admits outcomes only after their release depth plus 10 m. two_frame_forecast takes calibrated base departures, mirrored training examples generated internally and train/test indices. It returns departures in the input axes. The field adapter converts these to east and north displacements and adds the tangent before replay. Tests demonstrate the numerical interfaces using synthetic arrays.

## Evaluation

Four contiguous survey intervals support all six targets. For each new survey the measured path replaces the completed part of both forecasts. Compare methods at the same remaining distance. Uncertainty estimates resample complete wells to retain dependence between overlapping origins.

## Interval eligibility

The unit of selection is a survey interval. The drilling logs provide the operating evidence at each metre. The primary set includes confirmed conventional rotary drilling and qualified drilling with an uncertain assembly description and no recorded steering. The numerical thresholds are rotary speed at least 30 rpm, weight on bit above 1 kN, pure drilling time above 0.1 h and advance above 0.1 m. Use the lower bound of a reported range. Exclude active steering, composite rotary–motor drilling and documented anti-deviation assemblies.

All grid points within each pair must qualify. Of 709 pairs, 614 had confirmed conventional drilling throughout. Four successive pairs define an evaluation window. The stricter check requires confirmed evidence in the 30 m history and all four intervals, retaining 547 of 633 origins. Subsequent operating records define the evaluation set. Model inputs use information available at the origin.

## Turn length

The 30 m learning target approximates the mean spacing of 28.67 m to the next survey. The model changes direction over this interval and carries the new direction forward. At 100 m in the later wells, continued turning gave a lower pooled endpoint error (274.41 versus 279.13 mm). The finite turn reduced mean endpoint error relative to the tangent in five of six wells versus four for continued turning and had lower mean absolute drift distance error (160.93 versus 165.78 mm). The sensitivity analysis varies the turn length from 15 to 60 m while preserving the displacement at 30 m.
