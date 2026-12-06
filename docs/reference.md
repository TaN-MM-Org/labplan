# What is in the package

**The model**

- `Model(name, f, param_names, reference, units="", jac=None)`:
  your prediction function `f(theta, x)` with a name, one name per
  parameter, and a required `reference` (a paper, a manual, your own
  derivation note). `units` is an optional note, free text or a
  dictionary such as `{"fc": "Hz"}`, that is copied into fit
  results, audit records and text reports. `jac` is an optional
  function `jac(theta, x)` returning the exact slopes as an `(n, p)`
  array (one column per parameter); when given it replaces the
  numerical slopes everywhere.
- `Model.predict(theta, x)` evaluates `f` with shape and finiteness
  checks. `Model.jacobian(theta, x)` gives the slope of each
  prediction with respect to each parameter: from `jac` if the model
  has one, otherwise from `Model.numeric_jacobian(theta, x)`.
- `Model.numeric_jacobian(theta, x)` computes the slopes by central
  differences (it nudges one parameter a small step up and down and
  divides the change in the predictions by the distance between the
  two parameter values). The step is 1e-6 times the parameter's
  size. When that is too small to change the predictions measurably
  (a parameter that is zero, or tiny compared with the rest of the
  prediction), it uses the step of version 0.1.0 instead: 1e-6 times
  the larger of the parameter's size and 1e-3. Since 0.2.0 that
  fallback step is checked against a step 10 times smaller; while
  the two disagree by more than 1e-6 of the largest slope (plus an
  allowance for rounding), the smaller step is taken, at most 8
  times. Since 0.4.0, when that fallback step reaches or crosses zero
  and the model returns values that are not finite there (a time
  constant of 1e-9 s, say), it is divided by 10 until they are finite,
  at most 8 times, and then checked the same way. Since 0.7.0, when
  the step finally used changes the predictions so little that
  rounding could make up more than 1e-4 of the slopes (a detuning of
  0 Hz in a model whose times are in seconds, say), the step is
  multiplied by 10, at most 16 times, until it changes them by more
  than 1e-8 of their size; those slopes are used if a step 10 times
  larger again gives the same slopes within 1e-6, and the earlier
  slopes are kept otherwise. `rel_step` (default 1e-6) must be a
  positive number. `Model.n_params` counts the parameters.

**Planning**

- `information(model, theta, x, sigmas=None)`: the information
  matrix of a planned design at your guessed parameters, whether it
  is identifiable, its condition number, the expected error bar of
  each parameter and the covariance. Without `sigmas` the error bars
  are per unit reading error. Since 0.11.0 `reading_cov=` (an `(n, n)`
  covariance of the reading errors) replaces `sigmas` for errors that
  are correlated between readings.
- `design(model, theta, candidates, n_pick, sigmas=None,
  exchange=False)`: picks `n_pick` of the candidate settings, one
  at a time, each time taking the candidate that makes the
  determinant of the information matrix largest (greedy D-optimal
  selection; F. Pukelsheim, Optimal Design of Experiments, SIAM
  (2006)). With `exchange=True` it then swaps one chosen setting for
  one unused setting while that increases the determinant (the
  exchange idea of V. V. Fedorov, Theory of Optimal Experiments,
  Academic Press (1972)). Returns the chosen indices (in pick order,
  a swapped-in setting taking the place of the one it replaced), the
  information matrix, `identifiable`, the condition number, the error
  bars and the covariance; the result can be passed to
  `repeats_for`. Since 0.4.0 the candidates are scored in batches,
  9 to 24 times faster for 400 to 3000 candidates (medians of 7 runs
  on a shared 2-CPU machine). The batches use the same arithmetic and
  the same LAPACK routine as one candidate at a time; the tests find
  the same picks as the 0.3.0 loops, and since 0.5.0 they compare the
  information matrices to 1e-12 of their largest entry rather than
  digit for digit, because batched and single LAPACK calls are not
  guaranteed to round alike on every processor.
- `repeats_for(target_sigma, plan)`: the number of repeats `r` of a
  planned design needed to bring every error bar down to a target,
  from the rule that `r` repeats divide the error bars by `sqrt(r)`.
  The target is one number for all parameters, or a dictionary
  `{name: target}`. Returns `r` and the error bars at `r` repeats.
  `plan` is the output of `information`, `design`, `design_weights`
  (then `r` is the number of measurements in all) or
  `design_efficiency`.
- `design_weights(model, theta, candidates, sigmas=None, n_total=None,
  tol=1e-6, max_iter=10000)` (new in 0.6.0): the best share of the
  measurements for each candidate setting, repeats allowed: the
  weights `w_i` (adding up to 1) that make the determinant of the
  information per measurement, `M = sum_i w_i J_i J_i^T / sigma_i^2`,
  largest. Returns `weights`, `max_variance` (the largest
  `d_i = J_i^T M^-1 J_i / sigma_i^2`, the variance of the predicted
  reading at candidate `i` in units of its error, times the number of
  measurements), `efficiency_bound` (`p / max_variance`, a proven
  lower bound on the D-efficiency of the weights), `n_iter`, and
  `fisher`, `identifiable`, `condition_number`, `sigma` and `cov` as
  `information` gives them for `M`: the error bars for one
  measurement spread by the weights, so `N` measurements give
  `sigma / sqrt(N)`. With `n_total`, also `counts`, whole numbers of
  measurements per candidate that add up to `n_total`, with bounds
  `counts_efficiency_low` and `counts_efficiency_high`. The weights
  are found by alternating the multiplicative update
  `w_i <- w_i d_i / p` and a "vertex exchange" step that moves the
  best amount of weight from the support point with the smallest
  `d_i` to the candidate with the largest; the search stops when the
  largest `d_i` is at most `p (1 + tol)`. The counts are the weights
  times `n_total` rounded down, filled up one measurement at a time
  where it helps most and then improved by moving single
  measurements while that helps.
- `design_efficiency(model, theta, candidates, counts, sigmas=None,
  tol=1e-6, max_iter=10000)` (new in 0.6.0): how close the design
  with `counts[i]` measurements at candidate `i` comes to the best
  weights on the same candidates. Returns proven bounds
  `efficiency_low` and `efficiency_high` on its D-efficiency, its own
  `max_variance`, `n_total`, the plan of the design (`fisher`,
  `identifiable`, `condition_number`, `sigma`, `cov`, as from
  `information`) and the best weights under `best`. For the picks of
  `design`, pass `np.bincount(result["indices"],
  minlength=len(candidates))`. Why the bounds hold: `sum_i w_i d_i =
  p` for any weights (a trace identity), so the largest `d_i` is at
  least `p`; at the best weights it equals `p` (J. Kiefer and J.
  Wolfowitz, Canadian Journal of Mathematics 12, 363 (1960)); and by
  the inequality of the arithmetic and geometric means applied to the
  eigenvalues of `M^-1 M*` (with `M*` the best), the D-efficiency is
  at least `p / max_i d_i`. A design that cannot identify the
  parameters gets 0. See example 16.
- Since 0.11.0 both take `criterion` (`"D"`, the default, `"A"`, `"c"`,
  `"I"` or `"L"`), with `c=` (one coefficient per parameter, for the
  variance of `c^T theta`), `L=` (your own positive semidefinite
  matrix) and `prediction_settings=` (for `"I"`, the settings where the
  average variance of the predicted reading should be small; default
  the candidates). Each is `psi = trace(L M^-1)`: `L = I` for A (the
  sum of the parameter variances, which depends on their units),
  `c c^T` for c, the average of `f f^T` over the prediction settings
  for I. The result then has `criterion_value` (psi for one
  measurement spread by the weights), `max_variance` (the largest
  `d_i = g_i^T M^-1 L M^-1 g_i`) and `efficiency_bound`
  (`psi / max_variance`, a proven lower bound on `psi* / psi`; the
  proof is in the source, before `_CRITERIA`). The weights come from
  the multiplicative step `w_i <- w_i sqrt(d_i / psi)` and vertex
  exchanges whose best amount is found in closed form. A c-optimal
  design can have fewer settings than parameters (example 24);
  `design_efficiency` then still rates it, and gives efficiency 0 to a
  design that cannot estimate `c^T theta` at all.

**Error bars of derived numbers**

- `propagate(func, theta, cov)`: the value, error bar and
  covariance of `func(theta)` (one number or an array of numbers
  computed from the parameters), by first-order propagation
  `J C J^T`, where `C` is the parameter covariance and `J` holds the
  numerical slopes of `func`. Use the covariance of a fit, or of a
  plan for the error bars you should expect. Values and error bars
  come back as plain numbers when `func` returns one number. Since
  0.3.0 a covariance that is not positive semidefinite (one that
  would give some combination of parameters a negative variance) is
  refused.
- `propagate_mc(func, theta, cov, n_draws=100000, seed=0, level=0.95)`
  (new in 0.7.0): the same question answered without the straight-line
  approximation, by the Monte Carlo method of JCGM 101:2008. It draws
  `n_draws` parameter vectors from the Gaussian distribution with mean
  `theta` and covariance `cov`, calls `func` on each, and returns
  `value` (the mean), `sigma` (the standard deviation), `cov`, and
  `low` and `high`, the `(1 - level)/2` and `(1 + level)/2` quantiles
  of the results (an interval with equal probability outside it on
  each side), with `n_draws`, `seed` and `level`. The value has a
  random error of about `sigma / sqrt(n_draws)`. The same seed gives
  the same numbers. See example 18.

**Fitting**

- `fit(model, x, y, theta0, sigmas=None, max_iter=200, tol=1e-12)`:
  weighted least squares by the Levenberg-Marquardt method (a
  standard step-by-step search that adjusts the parameters until the
  weighted sum of squared differences between readings and
  predictions stops decreasing), written in NumPy. With `sigmas`, the
  covariance is the inverse information matrix and chi2 is reported;
  without them, the covariance is scaled by the residual scatter
  (chi2 / degrees of freedom), which needs at least one more reading
  than parameters. The search stops when a step changes the weighted
  sum of squares by at most `tol` times (one unit + the sum) and
  moves no parameter by more than 1e-10 times (1 + the largest
  parameter). With `sigmas` the unit is 1; without them, since 0.3.0,
  it is the residual variance (at most 1), so the result no longer
  depends on the units of the readings (see Corrections).
  Since 0.11.0, keyword-only: `reading_cov` (an `(n, n)` covariance of
  the reading errors, for errors correlated between readings:
  generalized least squares, chi2 = r^T C^-1 r, as `curve_fit` with a
  2-D `sigma`); `bounds` (`(low, high)` or `{name: (low, high)}`; a
  parameter that ends on a bound with the cost pushing outward is
  listed in `FitResult.at_bound`, gets error bar 0, and the others are
  conditional on it); `fixed` (`{name: value}`, held there and not
  counted in the degrees of freedom); and `loss`/`f_scale`
  (`"soft_l1"`, `"huber"`, `"cauchy"` or `"arctan"`, defined as in
  `scipy.optimize.least_squares`) for readings with outliers, solved
  by reweighted steps; its error bars are the sandwich estimate of
  M-estimation, and a robust fit has no chi2. Without these options a
  fit is bit for bit that of 0.10.0. See examples 21 and 22.
- `profile_interval(model, x, y, result, name, level=0.6827,
  sigmas=None, reading_cov=None, bounds=None, fixed=None,
  max_sigmas=100, rtol=1e-6)` (new in 0.11.0): the profile-likelihood
  interval of one parameter: it holds the parameter at trial values,
  refits the others, and finds where chi2 has risen by the chi-squared
  quantile with one degree of freedom (known errors) or where
  S / S_min - 1 reaches t^2 / (n - p) (errors from the scatter, the
  F-test lmfit's `conf_interval` uses). Returns `low`, `high` (`None`
  for a side that stays open), `value`, `sigma`, `straight_low`,
  `straight_high` (the straight-line interval at the same level),
  `threshold`, `level` and `n_fits`. For a straight-line model it
  equals value -+ z sigma or -+ t sigma exactly. Pass the same data
  and options as to the fit (the data digest is checked). See
  example 23.
- `labplan.stats.beta_regularized(a, b, x)` and
  `labplan.stats.student_t_quantile(q, dof)` (new in 0.11.0): the
  regularized incomplete beta function and Student's t quantile, in
  NumPy and the standard library.
- `FitResult`: what `fit` returns: `values` and `sigma`
  (dictionaries by parameter name), `theta` and `cov` (arrays),
  `chi2`, `chi2_dof`, `n_points`, `condition_number`, `n_iter`,
  `model_name`, `reference`, `units` (the model's note),
  `data_digest` (the sha256 of the settings, readings and reading
  errors) and, since 0.5.0, `x_adjusted` (the fitted true settings
  of `fit_xy`; `None` for `fit`) and, since 0.7.0, `xy_correlation`
  (the correlations a `fit_xy` was given; `None` otherwise), and since
  0.11.0 `fixed`, `at_bound` (names) and `loss`.
- `fit_xy(model, x, y, theta0, sigmas, x_sigmas, max_iter=200,
  tol=1e-12, xy_correlation=None)` (new in 0.5.0): the fit when the
  settings have error bars too. `x_sigmas` is one number, one per measurement, or an
  `(n, d)` array; 0 marks an exact setting. It minimizes the sum of
  the squared reading residuals and the squared setting adjustments,
  each in units of its error bar, over the parameters and the true
  settings (the maximum-likelihood fit for independent Gaussian
  errors). For a straight line this is the line of D. York et al.,
  Am. J. Phys. 72, 367 (2004). The covariance is first order, as for
  `fit`; with the true settings eliminated it is the inverse of
  `sum a_i a_i^T / (sigma_y,i^2 + sum_k s_ik^2 sigma_x,ik^2)`, with
  `a_i` the slopes with respect to the parameters and `s_ik` those with
  respect to the settings ("effective variance"). chi2 is the minimum
  sum, for `n - p` degrees of freedom. The slopes with respect to the
  settings are central differences with a step of 1e-6 of the
  setting; where that step is zero or does not change the predictions
  by more than 1e-8 of their size, 1e-6 of the larger of the setting
  and the largest setting in its column (since 0.6.0; before, the
  second step was used for every setting, see Corrections). Since
  0.7.0 that second step is checked against a step 10 times smaller
  and reduced while the two disagree, as `Model.numeric_jacobian`
  does for a parameter at zero. `xy_correlation` (new in 0.7.0) is
  the correlation between the error of each setting and the error of
  its reading: one number, one per measurement, or an `(n, d)` array,
  0 where a setting is exact; the squares of one measurement's
  correlations must add up to less than 1 (the errors of different
  settings stay independent of each other). The fit then minimizes
  the sum with the full covariance of each measurement's errors; for
  a straight line that is York's line with his correlation `r_i`.
  See examples 15 and 17 and the third tutorial.
- `goodness_of_fit(result)` or `goodness_of_fit(chi2=..., dof=...)`
  (new in 0.3.0): the chi-squared test. It returns `chi2`, `dof`,
  `reduced_chi2` (chi2 / dof), `p_value` (probability of a chi2 at
  least this large if the model and the stated errors are right),
  `p_value_low` (probability of one at most this large) and
  `birge_ratio` (`sqrt(chi2 / dof)`; R. T. Birge, Phys. Rev. 40, 207
  (1932)). The probabilities are the regularized incomplete gamma
  functions `Q(dof/2, chi2/2)` and `P(dof/2, chi2/2)`, computed by
  the series and continued fraction of Press et al., Numerical
  Recipes, 3rd ed. (2007), section 6.2, so that small values keep
  their full relative precision. See example 11.
- `runs_test(residuals, order=None)` (new in 0.4.0): the runs test of
  Wald and Wolfowitz on the signs of the residuals, sorted by `order`
  (normally the settings). Returns `runs`, `n_positive`, `n_negative`,
  `n_zero` (zero residuals have no sign and are left out),
  `expected_runs`, `sigma_runs`, `p_value` (probability of this few
  runs or fewer when the signs are in random order) and `p_value_high`
  (this many or more). See example 14.

**Telling models apart** (new in 0.8.0)

- `rejection_chance(true_model, true_theta, fit_model, theta0, x,
  sigmas, level=0.01, target=0.9, simulations=0, seed=0)`: the chance
  that a planned measurement rejects `fit_model` by the chi-squared
  test of its fit when `true_model` is true. Returns `chance`, `miss`
  (1 - chance, kept precise near 1), `noncentrality` (the chi-squared
  of `fit_model` fitted to the noise-free readings), `dof`,
  `threshold`, `best_fit`, `noncentrality_for_target`,
  `error_factor_for_target` (multiply every error by at most this to
  reach `target`) and, with `simulations`, `simulated` and
  `simulated_error` (example 19). Exact for a `fit_model` that is a
  straight line in its parameters; the large-sample value otherwise.
- `labplan.discriminate.chi2_upper_quantile(level, dof)` and
  `noncentral_chi2_tail(t, dof, noncentrality)`: the chi-squared value
  at a level, and both tails of the noncentral chi-squared
  distribution, with NumPy only.

**Several data sets at once** (new in 0.9.0)

- `fit_groups(f, groups, shared0, own0, *, shared_names, group_names,
  reference, name="grouped model", sigmas=None, max_iter=200,
  jac_group=None)`: fit
  several groups of readings at once, with `f(shared, own, x)` the
  prediction for one group's settings. Returns a `GroupFit`: `result`
  (the `FitResult` of the combined model, parameters named `name[i]` for
  group i), `shared`, `shared_sigma`, `own`, `own_sigma` (one dictionary
  per group), the combined `model`, `x` (column 0 is the group index),
  `y` and `sigmas`. `GroupFit.leave_one_out()` refits without each
  group and gives the shared parameters, their errors and their shift
  in units of the full fit's errors (example 20). Since 0.10.0 the
  slopes are computed group by group (each group only for the shared
  parameters and its own), and `jac_group(shared, own, x)` can give
  them exactly, shared columns first.

**Reading a calibration backwards**

- `inverse_predict(model, result, reading, bracket, reading_sigma=0.0,
  theta=None, cov=None, n_scan=1001, max_slope_change=0.1,
  full_cov=True)` (new in 0.4.0): the setting `x0` at which the model
  predicts `reading`,
  searched in `bracket = (low, high)` (scanned at `n_scan` points, then
  refined by bisection), with its error bar from the reading's own
  error `reading_sigma` and from the parameter covariance (of `result`,
  or `theta=` and `cov=`). Returns `value`, `sigma`, `cov` (for several
  readings), `slope` (`df/dx` at `x0`), `sigma_from_reading`,
  `sigma_from_parameters` and `slope_change`. The settings must be one
  number per measurement. See example 13. Since 0.5.0 all readings
  are solved together (the model is evaluated for all of them in one
  call at each step), 54 to 63 times faster for 100 to 1000 readings
  than 0.4.0 (medians of 5 to 7 interleaved runs on a shared 2-CPU
  machine); `full_cov=False` skips the covariance between readings
  (`cov` is then `None`), so that a series of 10000 readings needs
  memory for 10000 numbers, not for 10000 x 10000.

**When the model may be wrong** (split conformal prediction)

- `conformal_quantile(scores, alpha=0.1)`: the half-width `q` from
  held-out absolute errors.
- `conformal_interval(prediction, q)`: `prediction - q` and
  `prediction + q`.
- `coverage_exact(n, alpha)`: the exact coverage `k / (n + 1)` for
  scores without ties; it always lies between `1 - alpha` and
  `1 - alpha + 1/(n + 1)`.
- `alpha` is read as the decimal number you typed: `k` is computed so
  that `alpha=0.7` means exactly 7/10 (see Corrections below). Since
  0.5.0 a decimal of up to 8 significant digits (or a value that
  differs from one only by floating-point rounding, such as
  `1 - 0.9`) is read exactly at every `n`. Since 0.7.0 every alpha
  is read as an exact number and `k` is computed in whole numbers: a
  decimal of up to 8 significant digits as before; otherwise a
  fraction with a denominator of at most 10^6, if alpha is that
  fraction up to rounding (`1/3`, `2/7`); otherwise the decimal that
  Python prints for it (`repr`), which is the number as typed for a
  decimal of up to 15 significant digits (`0.099999999999`).

**Records**

- `audit_record(result, operator="", note="")`: a JSON-ready
  dictionary describing one fit (see example 5), including the
  model's units note under `model_units`. For a fit by `fit_xy` it
  has one more key, `fit_method` (since 0.5.0), and its digest also
  covers `x_sigmas`.
- `report_text(record)`: the same record as readable text. Records
  written by 0.1.x, which have no `model_units`, still render.
- `save_measurements_csv(path, x, y, sigmas=None)` and
  `load_measurements_csv(path)`: a plain CSV file of measurements;
  loading returns `(x, y, sigmas)`, with `sigmas` `None` when the file
  has no sigma column.
- `load_columns(path, x, y, sigma=None, delimiter=None, decimal=".",
  comment="#", skip_rows=0, header=True, encoding="utf-8-sig")` (new
  in 0.3.0): reads the named columns (header names, or positions
  counted from 0) of any delimited text table, such as an
  instrument's or a spreadsheet's export, and returns `(x, y, sigmas)`
  like `load_measurements_csv`. `x` can be one column or a list of
  columns. `skip_rows` must be a whole number (since 0.6.0). The
  default `encoding` also removes the byte-order mark that some
  spreadsheet programs write. See example 12.
- `__version__`: the package version.

Each function's docstring (`help(labplan.fit)`, for example) gives
its inputs and conventions.
