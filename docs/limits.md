# Limits, and when it refuses

## When it refuses, and why

`labplan` raises an error instead of guessing when:

- a `Model` has an empty name, a prediction function (or `jac`)
  that cannot be called, missing or repeated parameter names, or a
  `reference` shorter than 8 characters;
- `jac` returns an array of the wrong shape or values that are not
  finite;
- the prediction function returns the wrong number of values, or
  values that are not finite (infinite or NaN);
- `theta` has the wrong number of entries, or settings, readings or
  reading errors are not finite, or reading errors are not positive,
  or there is neither one reading error for all readings nor one per
  reading (since 0.2.0 the message says so, instead of NumPy's
  broadcasting error);
- the design cannot tell the parameters apart (condition number above
  1e10 after rescaling, or a parameter that no reading responds to):
  `fit` refuses; `design` refuses when even the full candidate list
  cannot; `information` does not raise but reports
  `identifiable: False` with no error bars, and also does so when
  there are fewer settings than parameters;
- `fit` gets fewer readings than parameters, or, without `sigmas`,
  no spare reading to estimate the scatter from;
- `fit` does not converge within `max_iter` steps (a `RuntimeError`),
  or gets a `max_iter` below 1 or a negative `tol` (since 0.3.0);
- `design` is asked for fewer picks than parameters or more picks
  than candidates, or (since 0.3.0) for a number of picks that is not
  a whole number, such as 2.5, which 0.2.0 silently cut to 2;
- `design_weights` and `design_efficiency` (new in 0.6.0) get
  candidates that even all together cannot identify the parameters,
  a `tol` that is not a positive number, or a `max_iter` that is not
  a whole number of at least 1; `design_weights` also an `n_total`
  that is not a whole number of at least the number of parameters,
  and `design_efficiency` `counts` that are not one whole number
  `>= 0` per candidate, or that are all 0. When the search does not
  reach `tol` within `max_iter` rounds, `design_weights` raises a
  `RuntimeError` that gives the efficiency reached;
- `repeats_for` gets a plan that is not identifiable (no number of
  repeats can fix that), an unknown parameter name, a target that
  is not positive, or (since 0.3.0, with a clear message) an empty
  dictionary of targets;
- `conformal_quantile` gets negative or non-finite scores, an alpha
  outside 0 to 1, or too few scores for the level (the message names
  the minimum); `coverage_exact` refuses the same levels;
  `conformal_interval` refuses a negative or non-finite `q`;
- `inverse_predict` finds no setting in the bracket at which the
  model reaches the reading (the message gives the range the model
  covers there), finds more than one (narrow the bracket to one
  branch), finds the model flat at the solution or equal to the
  reading over a whole range, or finds that the slope `df/dx` changes
  by more than `max_slope_change` (10 %) within one error bar of the
  solution; or gets a bracket that is not two finite numbers with
  low < high, a reading that is not finite, a negative
  `reading_sigma`, a `FitResult` of another model, both a result and
  `theta=`/`cov=`, a covariance that `propagate` would refuse, or
  (since 0.5.0) a `full_cov` that is not `True` or `False`;
- `fit_xy` gets no reading errors `sigmas` (without them the balance
  between the two kinds of error is unknown), `x_sigmas` of the wrong
  shape, negative or not finite, or a model whose prediction for one
  measurement changes when the settings of another one change (it is
  checked once, by moving one row's settings); since 0.7.0 also an
  `xy_correlation` of the wrong shape, not finite, not 0 where a
  setting is exact, or with squares that add up to 1 or more for one
  measurement (such errors have no valid covariance); and it refuses
  everything `fit` refuses with `sigmas`;
- `runs_test` gets residuals that are not finite or not a 1-D array,
  an `order` of the wrong length, fewer than 2 nonzero residuals, or
  residuals that all have the same sign (no runs to count);
- `Model.numeric_jacobian` gets a `rel_step` that is not a finite
  positive number (since 0.4.0; 0.3.0 failed with an
  `UnboundLocalError`), and `coverage_exact` gets an `n` that is not
  a whole number (since 0.4.0; 0.3.0 cut 29.9 to 29);
- `propagate` gets no covariance (`None`, as from a plan that is
  not identifiable), one of the wrong size, one that is not
  symmetric or has a negative diagonal, one that is not positive
  semidefinite (since 0.3.0), or a `func` that cannot be
  called, returns non-finite values, or returns an array with more
  than one dimension (a table instead of a list of numbers);
- `propagate_mc` (new in 0.7.0) refuses what `propagate` refuses, an
  `n_draws` that is not a whole number or that leaves fewer than 10
  draws beyond each end of the interval (fewer than
  `20 / (1 - level)`, so 400 for 0.95), a `level` outside 0 to 1, a
  `seed` that is not a whole number `>= 0` or `None`, and a `func`
  that is not finite at some draw (the message gives the parameters)
  or returns a different number of values there;
- `audit_record` gets an operator or note that is not text, or
  `report_text` gets something that is not an audit record;
- `goodness_of_fit` gets a fit made without `sigmas` (it has no
  chi2), zero degrees of freedom, a negative or non-finite chi2, a
  `dof` that is not a whole number, or both a fit and numbers;
- a measurement file is empty, has an unexpected header, has no data
  rows, has a row with the wrong number of values, or has a value that
  is not a number;
- `load_columns` is asked for a column name that is not in the header
  (the message lists the names that are), a name that appears twice,
  a position outside the table, the same column twice, or (since
  0.6.0) a `skip_rows` that is not a whole number `>= 0` (0.5.0 cut
  2.7 to 2 without a word); or finds a row with a different number
  of fields than the header, an empty cell, text, NaN or infinity in
  a requested column, a reading error
  that is not positive, a header in which more than one of comma, tab
  and semicolon occurs (pass `delimiter=`), a `.` in a number when
  `decimal=","` (a thousands separator?), or no data rows. Each
  message names the line.

## Limits

- The error bars assume independent, Gaussian ("bell-curve") reading
  errors. For a model that is not a straight-line function of its
  parameters, they come from a linear approximation around the
  guessed or fitted parameters and are approximate; the planned error
  bars also depend on how good your guess is. Errors that are
  correlated from one reading to the next (a drifting baseline shared
  by all readings, say) are not supported: `sigmas` is one error bar
  per reading, not a covariance matrix, in every function but `fit`,
  `information` and `profile_interval`, which take `reading_cov`
  since 0.11.0. The design functions (`design`, `design_weights`,
  `design_efficiency`), `rejection_chance`, `fit_groups`, `fit_xy` and
  the files still take one error bar per reading. `fit_xy` (since
  0.7.0) takes a correlation, between the error of a setting and that
  of its own reading.
- Robust losses (since 0.11.0) reduce the pull of outlying readings;
  Huber's loss bounds it but does not remove it (example 22). Their
  error bars are the sandwich estimate, which in the tests matched the
  simulated scatter within 8 % for Huber and soft_l1 on a line with 10 %
  of the readings ten times noisier; for the "cauchy" and "arctan"
  losses, whose pull falls back to zero, our simulation found them
  about 10 % too small. A robust fit has no chi2. Bounds are handled by
  an active-set projection of the Levenberg-Marquardt step; a
  parameter that ends on a bound gets error bar 0, and the others are
  then the error bars with it held there. `profile_interval` gives the
  honest interval near a bound.
- `profile_interval` (since 0.11.0) assumes, as `fit` does, Gaussian
  reading errors; its level is exact for straight-line models and the
  usual large-sample (Wilks) approximation otherwise. Each end costs
  about 15 to 30 refits. A side is reported open (`None`) when the rise
  stays below the threshold out to `max_sigmas` straight-line error
  bars or up to a bound; a model with two separate minima can hide a
  closed end beyond a hump that it does not search past.
- Unless you give `jac`, slopes are computed by finite differences,
  not exact derivatives. For a parameter at zero the step is found by
  shrinking a 1e-9 step until two successive steps agree, and (since
  0.7.0) by enlarging it when rounding swamps it; both assume the
  model is smooth in that parameter. A step whose rounding error is
  below 1e-4 of the slopes is not enlarged (that keeps earlier
  results unchanged), so such slopes can carry an error of up to
  about that size, and an enlarged step is used only when a step 10
  times larger agrees with it. When in doubt, write the parameter in
  units where its natural size is near 1, or give `jac`.
- `labplan` cannot check a hand-written `jac`; a wrong one gives wrong
  error bars. Compare it once with `Model.numeric_jacobian`, as in
  example 10.
- `propagate` is first order: exact for straight-line functions of
  the parameters, an approximation otherwise that is good when the
  function is close to a straight line within about one error bar.
  `propagate_mc` (since 0.7.0) needs no such approximation, but it
  assumes that the parameters are Gaussian with the given covariance
  (for a fit of a model that is not a straight line in its
  parameters, that is itself the first-order description), and its
  answers carry a random error that shrinks only like
  `1 / sqrt(n_draws)`. It calls `func` once per draw, which is slow
  for an expensive `func`. A quantity whose mean does not exist in
  theory (`1 / a` when `a` can reach zero) still gets a finite
  average from the draws; check that the interval makes sense. Both
  refuse a covariance that is not positive semidefinite, but they
  cannot tell when a valid one was rounded: copy covariances at full
  precision.
- `goodness_of_fit` assumes independent Gaussian reading errors of the
  stated size. Its chi-squared distribution is exact for models that
  are straight-line functions of their parameters and approximate
  otherwise. A small p-value says that the model or the stated errors
  are wrong, not which one, and a large one does not prove the model
  right: with few readings or large errors the test has little power.
- `fit_groups` (since 0.9.0) is `fit` on a combined model, so it has
  the same limits: independent Gaussian reading errors (one error bar
  per reading), and error bars from the straight-line approximation
  around the best fit for laws that are not straight lines in their
  parameters. Each group must hold more readings than it has own
  parameters. `leave_one_out` starts each refit from the full fit; a
  law with several minima can settle in another one.
- `rejection_chance` (since 0.8.0) assumes independent Gaussian
  reading errors of the stated size and that the true model is exactly
  the one you give. For a fitted model that is not a straight line in
  its parameters the chance is the usual large-sample approximation,
  and the fit to the noise-free readings must find the best fit (give
  a sensible `theta0`); run it with `simulations` to check. Each
  simulated data set is one full fit, so many simulations of a slow
  model take time.
- `design` is a greedy heuristic: it adds the best single setting at
  each step and does not prove that the chosen set is the best
  possible. `exchange=True` improves it until no single swap helps,
  which in the tests reached the best subset every time, but that is
  still not a proof. Since 0.6.0 `design_efficiency` gives proven
  bounds on how close any design comes to the best one on the same
  candidates (example 16). Each swap pass tries every chosen setting
  against every unused one; since 0.4.0 these are scored in batches
  (3000 candidates take a fraction of a second), but the work still
  grows with the number of picks times the number of candidates for
  every pass. It picks each candidate at most once; use `repeats_for`
  to repeat the whole design, or `design_weights` (since 0.6.0) to
  share measurements among the candidates with repeats.
- `design_weights` and `design_efficiency` judge a design by the
  determinant by default; since 0.11.0 also by the A, c, I or your own
  L criterion. The c criterion's best design can have fewer settings
  than parameters; the search keeps the information matrix
  invertible, so it approaches such a design without reaching it
  exactly (efficiency bound 1 - 1e-6 after a few seconds for 201
  candidates in the tests); the counts can reach it. The E criterion
  (the largest eigenvalue) and the minimax G criterion are not
  included. For a model that is not a straight-line function of its parameters the answer depends on the
  guessed parameters, as for `information`. "Best" means best among
  the candidates you give: the best setting can lie between two
  candidates, and on a fine grid its weight is then shared between
  neighbors (0.8 and 0.9 in example 16). `tol` limits the efficiency,
  not the weights: near the best design the determinant is flat, so
  weights that are within `tol` in efficiency can differ from the
  best weights by more than `tol`. The whole numbers `counts` come
  from rounding and are not proven best (their efficiency bounds are
  returned). Each round of the search costs about the number of
  candidates times the square of the number of parameters; on a
  2-CPU machine a quartic on 2001 candidates took 0.6 s and a
  polynomial of degree 5 on 501 candidates 1.2 s (medians of 3 runs).
- `inverse_predict` needs settings that are one number per
  measurement and a bracket in which the model reaches the reading
  exactly once. It scans the bracket at `n_scan` points, so two
  crossings closer together than the scan spacing are not seen (no
  scan can rule them out without knowing how fast the model can turn
  back; narrow the bracket or raise `n_scan`). Its
  error bar is first order, like `propagate`; it refuses when the
  slope changes by more than 10 % within one error bar, and below that
  the error bar can still be a few percent too small where the curve
  bends (in the tests the simulated scatter was 1.014 times the error
  bar at a slope change of 10.5 %).
- `fit_xy` assumes Gaussian errors in every reading and every
  setting, independent from one measurement to the next. Since 0.7.0
  the error of a setting may be correlated with that of its own
  reading (`xy_correlation`), but the errors of two settings of one
  measurement must stay independent of each other (a full covariance
  per measurement is not taken). Its error bars are first order, like
  those of `fit`, and its chi2 follows the chi-squared distribution only approximately for a
  model that is not a straight line in its parameters and settings.
  With large setting errors on a curved model, the fitted true
  settings can be biased; check with simulation when the setting
  errors are not small next to the curvature. Its slopes with respect
  to the settings are finite differences with a step of 1e-6 of each
  setting; a setting at or very near zero gets 1e-6 of the largest
  setting in its column instead, checked against smaller steps since
  0.7.0. That check assumes the model is smooth there; for a model
  with a kink at zero (such as `abs(x)`) no finite difference is
  right, and `fit_xy` cannot tell. Each measurement's prediction must
  depend only on its own row of settings. The work grows with the
  number of measurements times the number of setting
  columns (there is one unknown per uncertain setting).
- `inverse_predict` returns, by default, the full covariance of all
  readings, which needs memory for `n x n` numbers: pass
  `full_cov=False` for long series.
- `runs_test` looks only at the signs, so it needs enough residuals
  to have power (with 10 residuals, 5 of each sign, the smallest
  possible `p_value` is 2/252 = 0.008). For
  residuals of a fit it is approximate (the residuals are not exactly
  independent); in the tests that made it more cautious, not less.
- The conformal guarantee is an average over calibration sets and new
  measurements, not a promise at each setting, and it needs the
  calibration data to be exchangeable with the new measurement:
  calibration data from last month's instrument state do not certify
  next month's drift. The tighter bound `1 - alpha + 1/(n + 1)`
  assumes scores without ties. Since 0.7.0 every `alpha` is read as
  an exact number and the rank is exact for it. But a floating-point
  number cannot say which number you meant: `1/3` and the decimal
  `0.3333333333333333` are the same float, and `labplan` reads it as
  1/3 (a fraction with a denominator of at most 10^6 comes before a
  long decimal). If you meant the long decimal, the rank for it can be
  one larger at some `n`; the coverage for 1/3 then still holds, but
  falls short of your decimal by less than 1e-16 (and by at most
  1e-15 for any alpha read as a fraction).
- `save_measurements_csv` and `load_measurements_csv` use `labplan`'s
  own CSV layout (`x1, ..., y, sigma`). Other delimited text tables
  are read with `load_columns` (since 0.3.0), which needs one header
  line (or none), one row per line (no line breaks inside quoted
  fields) and names given exactly as in the header. It does not read
  binary instrument formats or spreadsheet files (`.xlsx`); export
  those as text first.
- No physics ships with the package. Your model and its `reference`
  carry the physics.
