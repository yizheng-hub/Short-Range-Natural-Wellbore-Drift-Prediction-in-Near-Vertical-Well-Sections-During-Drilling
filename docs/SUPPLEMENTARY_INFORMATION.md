# Forecast geometry and learning

The horizontal tangent is (sin I sin A, sin I cos A) for inclination I and azimuth A clockwise from north. A correction r is the difference between the forecast displacement per metre and this tangent. At distance H the correction to tangent displacement is r times H²/30 up to 30 m and r times (2H − 30) beyond it. The displacement and its slope are continuous at 30 m.

## Model kernels

In learning.py, inputs accepts a tuple of history matrix, unit axis, perpendicular axis and usable-history mask. Each matrix row starts with inclination, depth since survey, two axis components and the mask. Five blocks follow, newest first, each with two local departure components, two tangent-change components (both scaled to 30 m) and interval length. Reports contain operating features available before the origin. The second frame uses capped recent departures with weights 0.5, 0.3 and 0.2.

Fit on training wells only. fit_forecast estimates signed changes. calibrated_vector uses one protocol and fold at a time and admits outcomes only after their release depth plus 10 m. two_frame_forecast takes calibrated base departures, mirrored training examples generated internally and train/test indices. It returns departures in the input axes. The field adapter converts these to east and north displacements and adds the tangent before replay. Tests demonstrate the numerical interfaces using synthetic arrays.

## Evaluation

Four contiguous survey intervals support all six targets. For each new survey the measured path replaces the completed part of both forecasts. Compare methods at the same remaining distance. Uncertainty estimates resample complete wells to retain dependence between overlapping origins.
