# Changelog

Every statistical claim added in any release is pinned by a test
against a closed form, an exact identity, or seeded simulation
against an exact formula; the release notes on GitHub carry the full
anchor lists.

## 0.11.0 (2026-12-06)

### Added

- `fit(..., reading_cov=C)`: reading errors that are correlated
  between readings (generalized least squares; `information` takes it
  too, and `profile_interval`).
- `fit(..., bounds=...)` and `fit(..., fixed=...)`: bounds on the
  parameters (active-set projected Levenberg-Marquardt; parameters on a
  bound are listed in `FitResult.at_bound`) and parameters held fixed.
- `fit(..., loss=..., f_scale=...)`: robust losses "soft_l1", "huber",
  "cauchy" and "arctan", defined as in `scipy.optimize.least_squares`,
  with sandwich error bars.
- `profile_interval`: profile-likelihood intervals, by chi2 with known
  errors and by the F-test without them; a side that stays open is
  reported as open.
- `design_weights` and `design_efficiency` with `criterion="A"`,
  `"c"`, `"I"` or `"L"`, each with a proven efficiency bound; the
  c-optimal design may use fewer settings than there are parameters.
- `labplan.stats.beta_regularized` and `student_t_quantile`.
- Examples 21 to 24.

### Unchanged

- Without the new options every fit, plan and design gives exactly the
  numbers of 0.10.0.

## 0.10.0 (2026-12-06)

### Added

- `fit_groups(..., jac_group=...)`: exact slopes of one group,
  `jac_group(shared, own, x)`, shared columns first.

### Changed

- `fit_groups` computes the slopes group by group: a group's own
  parameters move only that group, so each group is evaluated only for
  the shared parameters and its own. With 10 groups, 2 shared and 1 own
  parameter, a slope matrix takes about 60 calls of the law instead of
  240. The slopes equal those of the whole model (1e-7 in the tests) and
  example 20 prints the same; a fit can differ from 0.9.0 only within
  the fit's stopping tolerance.

## 0.9.0 (2026-12-05)

### Added

- `fit_groups`: fit several data sets at once, with some parameters
  shared by all and some each set's own, from a law written for one
  set, `f(shared, own, x)`. The combined model is an ordinary `Model`
  fitted by `fit`, so its error bars include the correlations between
  shared and own parameters. `GroupFit.leave_one_out()` refits without
  each set in turn and reports how far the shared parameters move.
  Written for the joint fits of the letter "Mg-capped GaN hole gases sit
  among neutral Mg at the two-dimensional metal-insulator crossover"
  (manuscript, 2026), whose Supplemental Material cites labplan.
- Example 20 in `docs/examples.md`.
- Anchors (`tests/test_groups.py`): the same fit written by hand as one
  `Model`, the pooled-regression closed form for lines with a shared
  slope, a single group as a plain fit, leave-one-out against refits by
  hand, and seeded recovery of a scaling law.

## 0.8.0 (2026-12-04)

### Added

- `rejection_chance`: before measuring, the chance that a planned
  measurement rejects a wrong model by the chi-squared test of its fit
  (`goodness_of_fit`), from the noncentral chi-squared distribution;
  exact for a fitted model that is a straight line in its parameters,
  the large-sample value otherwise, with an optional check by fitting
  simulated data sets. It also says how small the reading errors must
  be for a target chance. NumPy only: the distribution is computed as
  a Poisson mixture of the existing incomplete gamma functions, with
  `labplan.discriminate.chi2_upper_quantile` and
  `noncentral_chi2_tail` available on their own.
- Example 19 in `docs/examples.md`: the detuning-scan test of T. M.
  Mahim, M. M. Rahman and A. S. M. Mohsin (manuscript, 2026),
  Supplement Section S14, whose fit and test used labplan.
- Anchors (`tests/test_rejection_chance.py`): closed forms for one and
  two degrees of freedom, SciPy's `chi2` and `ncx2` when SciPy is
  installed (to 1e-9; far in the lower tail, where SciPy returns 0,
  the closed form), seeded simulations for linear and nonlinear
  models, and the paper's numbers.

### Changed

- `docs/checks.md` gives the current number of tests (179) and of
  example tests (20).

## 0.7.1 (2026-12-03)

Documentation only: no code, results or printed output changed.

### Changed

- The README is now a short overview: what the package does, how to
  install it, a first example and where to read on. The rest moved
  into `docs/`, with the same text apart from the wording changes
  below: `examples.md` and `tutorials.md` (the examples keep their
  numbers), `guide.md` (the words used, units and conventions),
  `reference.md` (every function), `checks.md` (how the results are
  checked, and the corrections of earlier versions) and `limits.md`
  (when the package refuses an input, and what it does not do). The
  "What changed" summaries left the README; the full notes stay in
  this file. `docs/` ships in the source distribution, and the tests
  that compare printed output with the documentation now read the
  README and `docs/` together.
- Plainer wording: the double hyphen used as a dash is replaced by a
  colon, a comma or parentheses, and units use American spelling.
- `tests/test_readme_examples.py` now runs the Python examples of the
  `docs/` pages too, and checks each prints exactly what is shown.

## 0.7.0 (2026-11-25)

Two new features close limits that earlier versions listed: `fit_xy`
takes a correlation between the error of a setting and that of its
reading, and `propagate_mc` propagates a covariance without the
straight-line approximation. Three wrong answers are fixed, one of
them an error bar 40 % too small. Every test of earlier versions
still passes (one was changed on purpose, see Changed), and the
printed output of README examples 1 to 16 and of the scripts in
`examples/` is unchanged.

### Added

- `fit_xy(..., xy_correlation=None)`: the correlation between the
  error of each setting and the error of its reading, one number, one
  per measurement or an `(n, d)` array. The fit minimizes the sum with
  the full covariance of each measurement's errors. It is done by an
  exact change of variables: with `c = r sigma_y / sigma_x`, the error
  of `y - c x` is independent of the error of `x` and has size
  `sigma_y sqrt(1 - r^2)`, so the solver of 0.5.0 is used unchanged.
  For a straight line the result is York's line with his correlation
  `r_i` (D. York et al., Am. J. Phys. 72, 367-375 (2004), eqs. (13),
  as listed by C. M. Wehr and S. R. Saleska, Biogeosciences 14, 17-29
  (2017), Appendix A). The new field `FitResult.xy_correlation` holds
  the correlations, the data digest covers them, and the audit record
  says "correlated with each other" in `fit_method`. Correlation 0
  gives exactly the fit without it, digest included. README example
  17.
- `propagate_mc(func, theta, cov, n_draws=100000, seed=0, level=0.95)`:
  the Monte Carlo method of JCGM 101:2008 (Supplement 1 to the GUM)
  with a multivariate Gaussian input (its clause 6.4.8). Returns the
  mean, the standard deviation, the covariance and the interval
  between the `(1 - level)/2` and `(1 + level)/2` quantiles (its
  clauses 3.15 and 5.3.3). For a gain of 20 +/- 3 dB turned into a
  voltage ratio it gives 10.61 +/- 3.78 and 5.08 to 19.68, the exact
  lognormal values to the printed digits, where `propagate` gives
  10.00 +/- 3.45. 100000 draws of a cheap function take about 0.1 s.
  README example 18.
- `labplan.fit.data_digest(..., xy_correlation=None)`, a keyword used
  by `fit_xy`; digests without it are unchanged.

### Changed

- `Model.numeric_jacobian`: when the step finally used changes the
  predictions so little that rounding could make up more than 1e-4 of
  the slopes, the step is now multiplied by 10 (at most 16 times)
  until it changes them by more than 1e-8 of their size, and those
  slopes are used if a step 10 times larger gives the same slopes
  within 1e-6. Slopes with less rounding than that are unchanged, bit
  for bit. See Fixed.
- `fit_xy`: the fallback step for `df/dx` at settings near zero is now
  checked against smaller steps (see Fixed). On data with a setting at
  zero this costs one more pair of model calls per step: the
  Pearson-York fit of README example 15 took 3.6 ms instead of 3.1 ms
  (median of 7 runs of 20, on a shared 2-CPU machine), with the same
  result.
- Conformal rank: every alpha is now read as an exact number (see
  Fixed). In `tests/test_fixes_050.py`, the test
  `test_conformal_rank_unchanged_where_it_was_right` no longer expects
  the 0.4.0 rank for `alpha = 0.099999999999` and `0.0999999999`;
  it now checks the exact rank there, which is never below the old
  one and differs from it at 200 of the 2000 values of `n`. All other
  alphas of that test keep their check.
- `propagate` and `propagate_mc` share their input checks; the
  messages of `propagate` are unchanged.
- Version 0.7.0 in `pyproject.toml`, `labplan.__version__` and
  `CITATION.cff` (dated 2026-11-25). README: the new functions,
  refusals, tests, corrections, limits and sources, word guide entries
  for correlation and Monte Carlo propagation, and examples 17 and 18.
  The printed output of README examples 1 to 16 and of the scripts in
  `examples/` is unchanged (apart from the version and the timestamp
  in the record that example 01 prints).

### Fixed

- Slopes for a parameter at zero whose natural size is large were
  swamped by rounding. For a fringe `A cos(2 pi df t + 0.3) + 0.5` at
  `df = 0` Hz with times in seconds (41 samples, reading error 0.01),
  the fallback step 1e-9 Hz hardly moves the phase. Before: over 1 ms
  the slope of `df` was 1.1e-4 wrong; over 10 us 1.2 % wrong, with a
  planned error bar on `df` of 709.16 Hz instead of 710.85 Hz; over
  0.1 us the slope was rounding only, `information` reported the plan
  not identifiable, and `fit` returned an error bar on `df` of 42751 Hz
  instead of 71085 Hz (40 % too small) and on `A` of 0.00190 instead
  of 0.00321. After: slopes within 1e-8 of the exact ones and the
  exact error bars at all four spans (test
  `test_zero_detuning_in_hertz_with_times_in_seconds`).
- `fit_xy` used the fallback step for `df/dx` (1e-6 of the largest
  setting in the column) unchecked at settings near zero. For
  `a + b x / (x + 0.01)` with settings from 0 to 1000 (the data of the
  new test) that step is a tenth of the bend. Before:
  a = 1.02852766 +/- 0.01717228, b = 1.97405205 +/- 0.01803276,
  chi2 = 12.816825, where the gradient of the minimized sum, computed
  with exact derivatives, is 0.003 of an error bar. After:
  a = 1.02850360 +/- 0.01714371, b = 1.97407688 +/- 0.01800382,
  chi2 = 12.816822, gradient 3e-9 (test
  `test_fit_xy_slopes_near_zero_settings`).
- The conformal rank of an alpha with more than 8 significant digits
  used the 1e-9 tolerance of 0.4.0, which read 0.099999999999 as 0.1.
  Before: `coverage_exact(9, 0.099999999999)` = 0.9, below the
  promised 1 - alpha = 0.900000000001, and the same at every `n + 1`
  that is a multiple of 10; for alpha = 1/3 the rank was one too small
  from `n` of about 5e8 (`coverage_exact(600000001, 1/3)` =
  0.6666666661, below 2/3). After: alpha is read as a decimal of up to
  8 digits as before, else as a fraction with a denominator of at most
  10^6 (1/3), else as the decimal Python prints for it, and the rank
  is computed in whole numbers; `n = 9` is refused for 0.099999999999,
  `coverage_exact(19, 0.099999999999)` = 0.95 and
  `coverage_exact(600000001, 1/3)` = 0.6666666678 (tests
  `test_long_decimal_alpha_is_read_as_typed`,
  `test_random_long_decimals_get_the_exact_rank`,
  `test_fractions_are_read_exactly_at_large_n`). The smallest `n`
  named in a refusal is now computed exactly instead of by a search.

### Not included

- A covariance matrix for the readings (errors correlated from one
  reading to the next). `sigmas` stays one error bar per reading:
  allowing a matrix changes the rules for `sigmas` in planning,
  design, fitting and the measurement files at once, and is left for
  a release of its own.
- A full covariance between the settings of one measurement in
  `fit_xy`: only the correlation of each setting with its own reading
  is taken.
- Designs that are best for one parameter or one predicted reading
  (instead of the determinant). Such a design can use fewer settings
  than parameters, where the information matrix cannot be inverted,
  so the search and its proof of optimality need a different method.
- `inverse_predict` still cannot see two crossings closer together
  than its scan spacing: no scan can rule them out without a bound on
  how fast the model can turn back.
- Rows with line breaks inside quoted cells, and spreadsheet files
  (`.xlsx`), in `load_columns`. Instruments export one row per line,
  and reading `.xlsx` needs a dependency or a reader that could not be
  checked against an independent one here.
- `propagate_mc` calls `func` once per draw; there is no option for a
  `func` that takes all draws at once.

### Checks (tests)

- 25 new tests (170 in all): `tests/test_fixes_070.py` (9; all but the
  one that checks an unchanged case fail on 0.6.0),
  `tests/test_fitxy_correlated.py` (9: York's iteration with
  correlation written out in the test, slope and intercept within
  1e-6 of an error bar, measured 2e-9; closed-form chi2 and fitted
  settings for one and two setting columns, measured 5e-15 and 3e-10;
  stationarity and covariance of a nonlinear fit with exact
  derivatives, measured 6e-10 and 1.7e-9; 200 seeded data sets with
  correlated errors, slope scatter 1.046 times the error bar, mean
  chi2 12.83 for 13; correlation 0 equal to the plain fit; every
  refusal) and `tests/test_propagate_mc.py` (5: linear functions, the
  exact mean and variance of a product of correlated Gaussians, the
  exact lognormal mean, standard deviation and quantiles, all within
  4.5 standard errors of the draws, measured at most 1.25; fixed
  parameters, seeds and refusals), and the tests of README examples
  17 and 18 (18 README example tests in all).
- The suite was also run with Python 3.9, NumPy 1.22.0 and pytest
  7.0.0 (the CI oldest-dependencies job).

## 0.6.0 (2026-11-10)

### Added

- `design_weights(model, theta, candidates, sigmas=None, n_total=None,
  tol=1e-6, max_iter=10000)`: the best share of the measurements for
  each candidate setting, repeats allowed (D-optimal weights). It
  returns the weights, the largest value `max_variance` of the
  variance function `d_i = J_i^T M^-1 J_i / sigma_i^2` (with `M` the
  information per measurement), the proven lower bound
  `efficiency_bound = p / max_variance` on the D-efficiency of the
  weights, and the plan of `M` (`fisher`, `identifiable`,
  `condition_number`, `sigma`, `cov`), which `repeats_for` accepts (its
  `r` is then the number of measurements in all). With `n_total` it
  also returns whole numbers of measurements per candidate, `counts`,
  with bounds on their efficiency. The search alternates the
  multiplicative update `w_i <- w_i d_i / p` and a vertex-exchange step
  with the exact best step length, and stops when the largest `d_i` is
  at most `p (1 + tol)`. On a 2-CPU machine, 2001 candidates for a
  quartic took 0.6 s (median of 3 runs).
- `design_efficiency(model, theta, candidates, counts, sigmas=None,
  tol=1e-6, max_iter=10000)`: proven lower and upper bounds on the
  D-efficiency of any design (for example the picks of `design`)
  against the best weights on the same candidates. The lower bound
  `p / max_i d_i` follows from the inequality of the arithmetic and
  geometric means; at the best weights the largest `d_i` equals `p`
  (J. Kiefer and J. Wolfowitz, "The equivalence of two extremum
  problems", Canadian Journal of Mathematics 12, 363-366 (1960)).
  For README example 9 the greedy triple has D-efficiency 0.97134 to
  0.97135 and the swapped one 0.99991 to 0.99992.
- README example 16 (sharing measurements, rating designs), and a test
  that runs every README example and compares its output with the one
  printed in the README.

### Fixed

- `fit_xy` took the slope `df/dx` of every setting with a step of
  1e-6 of the largest setting in its column. For settings spread over
  many decades that step is close to the smallest settings, so the
  slopes there were wrong and the fit stopped away from the minimum.
  Before: a response `a + b log(x)` with 13 settings from 2e-3 to 1e3
  (each with a 5 % error; the data of the new test) gave
  a = 0.99719970 +/- 0.00896739, b = 0.49912153 +/- 0.00221872,
  chi2 = 10.286626; with settings from 1e-3 to 1e3 the step reached
  zero and the fit was refused as "non-finite". After:
  a = 0.99716394 +/- 0.00890988, b = 0.49913337 +/- 0.00219089,
  chi2 = 10.286532, equal to an independent fit with exact
  derivatives (SciPy's `least_squares`, run outside the test suite)
  to 3e-10 of an error bar; the second set is fitted. The step is now
  1e-6 of each setting, and the old step is used only where that does
  not resolve the change, as in `Model.numeric_jacobian`. On the
  Pearson-York data, 20 seeded decays with errors in the times and a
  two-setting model, the results change by at most 7e-8 of an error
  bar (values) and 1.5e-9 (relative, error bars); README example 15
  and the third tutorial print the same (test
  `test_fit_xy_settings_over_many_decades`, which fails on 0.5.0).
- The refusal of `conformal_quantile` printed the level with 3
  digits. Before: alpha = 0.0001 gave "cannot certify level 1". After:
  "cannot certify level 0.9999" (10 digits; README example 6 prints
  the same as before; test `test_conformal_refusal_names_the_level`).
- `load_columns(skip_rows=2.7)` skipped 2 lines without a word, and
  `skip_rows=True` skipped 1. Both are now refused; whole numbers,
  also `2.0` or `"2"`, work as before (test
  `test_skip_rows_must_be_a_whole_number`).

### Changed

- Version 0.6.0 in `pyproject.toml`, `labplan.__version__` and
  `CITATION.cff` (released 2026-11-10). README: the new functions,
  refusals, tests, correction and limits; word guide entries for
  weights and D-efficiency; the `load_columns` signature now shows
  `encoding`. The printed output of README examples 1 to 15 and of
  the scripts in `examples/` is unchanged (apart from the version and
  the timestamp in the record that example 01 prints).

### Tests

- 34 new tests (145 in total): `tests/test_design_weights.py` (15:
  polynomials of degree 1 to 5 against the classical design at the
  roots of `(1 - x^2) P_m'(x)`, proven best in the test by the
  equivalence theorem on a fine grid; an exponential decay and a decay
  on a background against designs worked out by hand; the identity
  `sum_i w_i d_i = p`; the efficiency bounds against the exact optimum
  of a quadratic for 300 random designs; the counts against every
  multiset of measurements in 24 small problems; `repeats_for`, units,
  reading errors and every refusal), `tests/test_fixes_060.py` (3, each
  failing on 0.5.0) and `tests/test_readme_examples.py` (16, one per
  README example).
- The suite was also run with Python 3.9, NumPy 1.22.0 and pytest
  7.0.0 (the CI oldest-dependencies job).

## 0.5.0 (2026-10-18)

### Added

- `fit_xy(model, x, y, theta0, sigmas, x_sigmas, max_iter=200,
  tol=1e-12)`: the fit when the settings have error bars too (errors
  in variables), for any `Model` whose prediction for a measurement
  depends only on its own settings. It minimizes the sum of squared
  reading residuals and squared setting adjustments, each in units of
  its error bar, over the parameters and the true settings
  (Levenberg-Marquardt on the joint problem, with the settings
  eliminated by a Schur complement at each step). `x_sigmas` is one
  number, one per measurement, or an `(n, d)` array; 0 marks an exact
  setting. Returns a `FitResult` with the first-order covariance (with
  the settings eliminated, the inverse of
  `sum a_i a_i^T / (sigma_y,i^2 + sum_k s_ik^2 sigma_x,ik^2)`), chi2 for
  `n - p` degrees of freedom, and the fitted true settings in the new
  field `FitResult.x_adjusted`. For a straight line it is the line of
  D. York et al., "Unified equations for the slope, intercept, and
  standard errors of the best straight line", Am. J. Phys. 72,
  367-375 (2004), doi:10.1119/1.1632486. On Pearson's data with
  York's weights (C. A. Cantrell, Atmos. Chem. Phys. 8, 5477-5487
  (2008), Table 1) it gives intercept 5.47991 +/- 0.29497 and slope
  -0.48053 +/- 0.05799, chi2 = 11.87 for 8 degrees of freedom. The
  slope and intercept are the values of the "Williamson-York" row of
  Cantrell's Table 2; the error bars and chi2 agree with York's
  equations and with the output of the R package bfsl. Refuses a fit
  without `sigmas`, `x_sigmas` of the wrong shape or negative, and a
  model whose prediction for one measurement depends on the settings
  of another.
- `inverse_predict(..., full_cov=False)`: only the error bars, no
  covariance between readings, so memory grows with the number of
  readings and not with its square (10000 readings took 0.49 s).
- `audit_record` of a `fit_xy` result has the key `fit_method` and
  `report_text` prints it; the data digest then also covers
  `x_sigmas`. Records of `fit` are unchanged.
- Tutorial `examples/tutorial_errors_in_both.py` and README example 15
  (see Tutorials below).

### Fixed

- The conformal rank `k = ceil((n + 1)(1 - alpha))` (used by
  `conformal_quantile` and `coverage_exact`) was one too small for
  some alphas at large `n`. Any product within 1e-9 (relative) above
  an integer was taken to be that integer, and for large `n` that
  swallows a true fraction. Before: alpha = 0.0001, n = 109998:
  `k` = 109988, `coverage_exact` = 0.99989999909, below the promised
  1 - alpha = 0.9999 (alpha = 0.001: first at n = 1001998, coverage
  0.998999999). After: `k` = 109989 and coverage 0.99990909, from
  exact integer arithmetic. A decimal alpha of up to 8 significant
  digits, also one computed as `1 - 0.9`, is now read exactly; other
  alphas (1/3, 0.099999999999) keep the earlier rule. For every alpha
  and `n` of the earlier tests the rank is unchanged (test
  `test_conformal_rank_exact_at_large_n`, which fails on 0.4.0, and
  `test_conformal_rank_unchanged_where_it_was_right`).
- The test suite failed when run from the source distribution
  (sdist), which left out `CITATION.cff` and `examples/`. Before
  (a clean copy of the 0.5.0 sources without `MANIFEST.in`, tests run
  from the unpacked sdist): 1 failed (`test_version_metadata`,
  `FileNotFoundError` for `CITATION.cff`), 107 passed, 3 tutorial
  tests skipped. After: a new `MANIFEST.in` adds `CHANGELOG.md`,
  `CITATION.cff`, `CONTRIBUTING.md` and `examples/*.py` to the
  sdist, and all 111 tests pass there. The wheel is unchanged.

### Changed

- The test that compares the batched `design` with the 0.3.0 loops
  compares the information matrices to 1e-12 of their largest entry
  instead of with `==`, and would accept different picks only for a
  tie within 1e-9 in the log-determinant: batched and single LAPACK
  calls are not guaranteed to round alike on every processor. The
  README no longer says "bit for bit" for the batched `design`.
- Version 0.5.0 in `pyproject.toml`, `labplan.__version__` and
  `CITATION.cff` (released 2026-10-18). README: the new function,
  option, refusals, tests, correction, limits and sources; a word
  guide entry for errors in both coordinates; the printed output of
  README examples 1 to 14 and of the scripts in `examples/` is
  unchanged (apart from the version and the timestamp in the record
  that example 01 prints).

### Performance

- `inverse_predict` solves all readings together: the scan, the
  bisection, the slopes and the slope-change check evaluate the model
  for all readings in one call per step (one reading takes the same
  steps as before). Measured speedup, median of 7 interleaved runs (5
  for 1000 readings) of 0.4.0 and 0.5.0 on a shared 2-CPU machine:
  quadratic calibration, 10 / 100 / 1000 readings: 8.3x / 62.0x /
  53.7x (1000 readings: 6.59 s before, 0.123 s after); exponential
  decay: 8.3x / 55.5x / 63.3x; one reading: 1.1x to 1.2x. Equality
  with the 0.4.0 loop, kept in the tests as the reference, is checked
  with tolerances derived from the rounding of the model (test
  `test_inverse_many_readings_equal_the_040_loop`), and every refusal
  gives the 0.4.0 message (`test_inverse_refusals_keep_the_040_messages`).

### Tutorials

- `examples/tutorial_errors_in_both.py`: calibrates an illustrative
  temperature sensor against a reference thermometer whose readings
  have error bars of 0.05 K: `fit` (reference taken as exact) gives
  error bars too small by about 1.4, `fit_xy` counts both errors, and
  an unknown is read off the calibration with `inverse_predict`.
  Runs in about 0.2 s.

### Tests

- 15 new tests (111 in total; the new ones take about 8 s, most of it
  300 seeded `fit_xy` fits): `tests/test_fitxy.py` (the Pearson-York
  benchmark against Cantrell's tables, York's iteration written out in
  the test and the values printed by the R package bfsl; the
  closed-form chi2 and adjusted settings of a straight line;
  stationarity and the effective-variance covariance of a nonlinear
  fit from exact derivatives; seeded simulation; exact settings,
  exact columns, units, downstream use and every refusal),
  `tests/test_fixes_050.py` (the conformal rank against exact
  rational arithmetic and against the 0.4.0 rule; `inverse_predict`
  against the 0.4.0 loop, its messages and `full_cov=False`) and one
  more tutorial test.
- The suite was also run with Python 3.9, NumPy 1.22.0 and pytest
  7.0.0 (the CI oldest-dependencies job): 111 passed.

## 0.4.0 (2026-10-17)

### Added

- `inverse_predict(model, result, reading, bracket, reading_sigma=0.0,
  theta=None, cov=None, n_scan=1001, max_slope_change=0.1)`: reads a
  calibration curve backwards. It finds the setting `x0` at which the
  model predicts a new reading inside the given bracket (a scan of
  `n_scan` points for sign changes, then bisection) and its error bar
  by first-order propagation through the implicit function,
  `u(x0)^2 = (u(y0)^2 + a^T C a) / s^2` (JCGM 100:2008, section 5.2),
  split into the part from the reading and the part from the
  calibration. Several readings give the full covariance (they share
  the calibration). For a straight line it is the propagation-of-error
  formula of the NIST/SEMATECH e-Handbook of Statistical Methods,
  section 2.3.6.7.3
  (https://itl.nist.gov/div898/handbook/mpc/section3/mpc3673.htm).
  Refuses a reading the model does not reach in the bracket or reaches
  more than once, a model that is flat at the solution, and a
  solution where the slope changes by more than `max_slope_change`
  (10 %) within one error bar, where a first-order error bar is not
  reliable.
- `runs_test(residuals, order=None)`: the runs test of A. Wald and
  J. Wolfowitz, Ann. Math. Statist. 11, 147-162 (1940),
  doi:10.1214/aoms/1177731909, on the signs of the residuals ordered
  by the setting. Finds a systematic misfit (a bend, a drift) that
  chi-squared misses when the reading errors are overstated. Exact
  tail probabilities of the number of runs, `p_value` (too few runs)
  and `p_value_high` (too many), with the mean and standard deviation
  of the number of runs.
- Tutorials `examples/tutorial_calibration_curve.py` and
  `examples/tutorial_decay_on_background.py` (see Tutorials below).
- README examples 13 (`inverse_predict`) and 14 (`runs_test`), and a
  Tutorials section, each with output obtained by running it.

### Fixed

- `Model.numeric_jacobian` (and so `information`, `design`, `fit` and
  `propagate`) refused a valid model at a valid parameter as
  "non-finite". A parameter whose relative step does not change the
  predictions by 1e-8 of their largest value falls back to the 0.1.0
  step `1e-6 * max(|theta|, 1e-3)`, which is 1e-9 for a parameter
  below 1e-3: for a time constant of 1e-9 s it is the parameter
  itself. A decay of amplitude 10 on a background of 1000 (any
  amplitude below about 1/73 of the background), `tau = 1e-9` s,
  samples from t = 0: `tau - h = 0`, the model divided 0 by 0, and
  before the fix `information`, `design` and `fit` from that guess
  raised "the forward function returned non-finite predictions".
  After: the step is divided by 10 until the model is finite (at most
  8 times) and then checked as before; the planned error bar on `tau`
  (reading error 1) is 1.4189183e-10 s, the exact value from the
  analytic slopes to 6e-9 relative, and the fit equals the fit with
  exact slopes to 1e-4 of an error bar. Steps that already gave finite
  predictions are used as before, so every result 0.3.0 could compute
  is unchanged (test `test_fallback_step_that_reaches_zero_is_cut`,
  which fails on 0.3.0, and
  `test_fallback_cut_does_not_touch_working_steps`).

### Changed

- Clearer refusals: `Model.numeric_jacobian` (which `Model.jacobian`
  uses when the model has no `jac`) refuses a `rel_step` that is not a finite positive number (0.3.0
  raised `UnboundLocalError` for 0 or a negative step);
  `coverage_exact` refuses an `n` that is not a whole number (0.3.0
  returned 0.9 for `coverage_exact(29.9, 0.1)`, the answer for
  n = 29).
- Packaging (from the unreleased notes after 0.3.0): the license is
  given as the SPDX expression `license = "Apache-2.0"` with
  `license-files = ["LICENSE"]`; the old license table and license
  classifier are gone. Building no longer prints setuptools'
  deprecation warnings (their support ends on 2027-02-18). Building
  from source needs setuptools 77 or newer; installing the package is
  unchanged.
- README: the new functions, refusals, tests, the 0.4.0 correction,
  limits and sources; a word guide entry for residuals and runs and
  one for inverse prediction. The printed output of README examples 1
  to 12 and of `examples/01_plan_then_fit.py` and
  `examples/02_conformal_certificate.py` is unchanged (apart from the
  version and the timestamp in the record that example 01 prints).
- Version 0.4.0 in `pyproject.toml`, `labplan.__version__` and
  `CITATION.cff` (released 2026-10-17).

### Performance

- `design` scores all candidates of a greedy step, and all swaps of
  one chosen setting in `exchange=True`, with one batched call of
  `np.linalg.slogdet` (in batches of at most 8 MB) instead of one
  call per candidate. Each matrix is formed by the same floating-point
  operations and factorized by the same LAPACK routine, and the scan
  for the best one keeps the 0.3.0 order and thresholds, so picks and
  information matrices are identical bit for bit (test
  `test_batched_design_equals_the_030_loops`, which keeps the 0.3.0
  loops as the reference, on 21 problems including exact ties).
  Measured speedup, median of 7 interleaved runs of each version on a
  shared 2-CPU machine: decay model, 400 candidates, 10 picks: 12.6x
  (greedy) and 17.1x (exchange); Gaussian peak with sloped background,
  1000 candidates, 12 picks: 13.0x and 16.7x; decay model, 3000
  candidates, 6 picks: 19.1x and 14.9x (a second run on the loaded
  machine gave 8.7x to 24.1x for the same six cases). For example,
  the 1000-candidate exchange design took 1.56 s in 0.3.0 and 0.094 s
  in 0.4.0.

### Tutorials

- `examples/tutorial_calibration_curve.py`: plans, calibrates and
  checks an illustrative quadratic pressure-sensor curve (11 reference
  pressures), then reads an unknown (5 readings) off the curve with
  `inverse_predict`, its error bar split into reading noise and
  calibration. Runs in about 0.2 s.
- `examples/tutorial_decay_on_background.py`: a 10 mV decay with a
  time constant near 1 ns on a 1 V level, in seconds and volts (the
  case 0.3.0 refused): planning the number of averaged traces, fit,
  chi-squared and runs checks, and the decay rate `1/tau` with
  `propagate`. Runs in about 0.2 s.

### Tests

- 27 new tests (96 in total, about 6 s; the new ones about 3 s):
  `tests/test_fixes_040.py` (the fix against exact slopes and the
  exact information matrix, the clearer refusals, and `design` against
  the 0.3.0 loops), `tests/test_inverse_runs.py` (`inverse_predict`
  against the NIST handbook formula, the closed-form inverse of an
  exponential decay, the closed-form covariance of several readings,
  20000 seeded replicate calibrations and simulation of the
  slope-change refusal; `runs_test` against enumeration of all sign
  arrangements, exact integer arithmetic, seeded false-alarm rates
  and a bend that chi-squared misses) and `tests/test_tutorials.py`
  (both tutorials print exactly the output in their docstrings and the
  README, and their numbers agree with the simulated truth and with
  each other).
- The suite was also run with Python 3.9, NumPy 1.22.0 and pytest
  7.0.0 (the CI oldest-dependencies job): 96 passed.

## 0.3.0 (2026-10-10)

### Added

- `goodness_of_fit(result)` or `goodness_of_fit(chi2=..., dof=...)`:
  the chi-squared test of a fit made with `sigmas`. Returns `chi2`,
  `dof`, `reduced_chi2`, `p_value` (probability of a chi2 at least
  this large if the model and the stated errors are right, the
  regularized upper incomplete gamma function `Q(dof/2, chi2/2)`),
  `p_value_low` (`P(dof/2, chi2/2)`, the opposite tail) and
  `birge_ratio` (`sqrt(chi2/dof)`; R. T. Birge, Phys. Rev. 40, 207
  (1932)). The incomplete gamma functions are computed in pure Python
  by the series and continued fraction of Press, Teukolsky,
  Vetterling and Flannery, Numerical Recipes, 3rd ed., Cambridge
  University Press (2007), section 6.2, as
  `labplan.stats.gamma_regularized`; small tail probabilities keep
  their full relative precision. Refuses a fit without `sigmas`, zero
  degrees of freedom, and a negative or non-finite chi2.
- `load_columns(path, x, y, sigma=None, ...)`: reads the named
  columns (header names, or positions) of a delimited text table such
  as an instrument or spreadsheet export: comma, tab, semicolon or
  space separated (detected from the header, or `delimiter=`),
  decimal point or decimal comma, `#` comment lines, blank lines, a
  preamble (`skip_rows=`), files with or without a header row, and
  the byte-order mark some spreadsheet programs write. Returns
  `(x, y, sigmas)` for `fit`. Refuses, naming the line and column,
  every cell it would otherwise have to guess at: empty cells, text,
  NaN and infinity, rows of the wrong length, ambiguous delimiters,
  unknown or repeated column names, and reading errors that are not
  positive. This lifts the listed limit that files with other column
  names had to be converted first.
- README examples 11 (goodness of fit) and 12 (reading an exported
  table), each with output obtained by running it.

### Fixed

- `fit` without `sigmas` stopped too early when the readings are
  small numbers in their own units. The stopping test compared the
  change of the sum of squared residuals, which has the readings'
  units squared, with `tol * (1 + sum)`; for readings of order 1e-12
  every change was below it and the fit returned its first, still
  damped, Levenberg-Marquardt step. Straight line through 12
  readings of order 1e-12 (gain 2e-12, offset 1e-13, noise 5e-14):
  before, gain 1.99116e-12 and offset 1.35943e-13 after 1 step,
  1.30 and 1.15 standard errors from least squares, with the gain
  error bar 7.18e-15; after, gain 2.00051e-12 and offset
  1.10355e-13, equal to `np.linalg.lstsq` within 1e-6 of a standard
  error, gain error bar 6.54e-15. Readings of order 1e-9 with relative
  noise 1e-5: before, 0.60 standard errors off; after, within 1e-6.
  The unit in the test is now the residual variance `cost / (n - p)`,
  capped at 1, so no fit stops earlier than before. Fits with
  `sigmas` are unchanged bit for bit (test
  `test_unweighted_fit_does_not_depend_on_reading_units`, and
  `test_unweighted_fit_of_small_readings_with_tiny_noise`).
- `propagate` accepted a covariance that is not positive
  semidefinite and returned an error bar of 0 with a negative
  variance in `cov`. Example: the covariance of a straight-line fit
  at settings 100 to 101 (slope and offset correlated at -0.999995)
  copied to 3 significant digits; the error bar of the prediction at
  100.5 was 0.0 before (0.0144 with the full covariance), and a
  covariance with a correlation of 2 gave 0.0 for the difference of
  the two parameters. Such a matrix is now refused; the test is made
  on the eigenvalues of the correlation matrix (tolerance -1e-10), so
  it does not depend on the units of the parameters, and it accepts
  every covariance labplan produces, including a planned one with
  condition number 4e9 (test
  `test_propagate_refuses_a_covariance_that_is_not_positive`).

### Changed

- Fits without `sigmas` whose residual variance is below 1 may take
  a step or two more than in 0.2.0. In 300 random straight-line fits
  with readings from 1e-3 to 1e3, 253 gave identical results and the
  largest change was 3.4e-6 of a standard error. The printed output of
  every README example and of `examples/` is unchanged.
- Clearer refusals: `design` refuses an `n_pick` that is not a whole
  number (0.2.0 silently cut 2.5 to 2); `repeats_for({})` says the
  dictionary of targets is empty (0.2.0 raised the bare error of
  Python's `max()` on an empty sequence); `fit` refuses `max_iter` below 1 (0.2.0 raised
  "did not converge") and a negative or non-finite `tol`.
- Type hints on the public functions and `Model` methods.
- README: American spelling in the prose that was touched ("center",
  "color"); a p-value entry in the word guide; the new functions,
  refusals, tests, corrections, limits and sources.
- Version 0.3.0 in `pyproject.toml`, `labplan.__version__` and
  `CITATION.cff` (released 2026-10-10).

### Tests

- 26 new tests (69 in total, about 4 s): `tests/test_fixes_030.py`
  (the two fixes, against `np.linalg.lstsq` and the closed form
  `a C a^T`, and the clearer refusals) and `tests/test_lab_data.py`
  (`goodness_of_fit` against closed forms of the chi-squared tail,
  numerical integration of its density, seeded chi-squared draws and
  the uniform distribution of p-values of correct fits; `load_columns`
  against the typed numbers and `np.genfromtxt`, and every refusal).
  The fix tests fail on 0.2.0.

## v0.2.0 - 2026-09-30

### Added

- `propagate(func, theta, cov)`: value, 1-sigma error bar and
  covariance of any quantity computed from the parameters (a
  predicted reading, a ratio, a time constant), by first-order
  propagation `J C J^T` (JCGM 100:2008, sections 5.1.2 and 5.2).
  Works with a fit's covariance or with a plan's, for expected error
  bars before measuring. Exact for quantities linear in the
  parameters; first-order approximation otherwise. A `func` that
  returns an array with more than one dimension is refused.
- `Model(..., jac=...)`: optional exact slopes `jac(theta, x) -> (n,
  p)`, used by `information`, `design` and `fit` instead of finite
  differences; shape and finiteness are checked.
  `Model.numeric_jacobian` always returns the finite-difference
  slopes, so a hand-written `jac` can be compared with them.
- `design(..., exchange=True)`: after the greedy picks, swaps one
  chosen candidate for one unused candidate while that increases the
  information determinant (Fedorov's exchange idea, V. V. Fedorov,
  Theory of Optimal Experiments, Academic Press (1972)). The default
  (`exchange=False`) gives the same picks as before.
- The model's `units` note (text or a dictionary) is now carried into
  `FitResult.units`, the audit record (`model_units`) and
  `report_text` (a `units:` line). This lifts a listed limit.
- `design` now also returns `identifiable` and `cov`.

### Fixed

- Finite-difference slopes for a parameter that is exactly zero (or
  too small for its relative step to show) used a fixed step of 1e-9
  in the parameter's units, which can be as large as the parameter's
  natural scale. That step is now compared with a 10 times smaller
  one and reduced while the two disagree by more than 1e-6 of the
  column's largest slope plus a rounding allowance (at most 8 times;
  the estimate with the smallest disagreement is kept if rounding or
  noise in the model takes over). Where the old step was accurate the
  slopes are bit-for-bit unchanged.
- `repeats_for(target, design(...))` was refused with "the plan is
  not identifiable" because `design` did not report `identifiable`.
- The conformal rank `k = ceil((n + 1)(1 - alpha))` was computed in
  floating point, where `1 - 0.7` is slightly above 0.3; it came out
  one too large for 255 of the alphas 0.001, 0.002, ..., 0.999 at some
  n up to 3000 (3595 alpha/n pairs; none at alpha 0.01, 0.02, 0.05,
  0.1, 0.2 or 0.25). A product within 1e-9 (relative) above an
  integer is now taken to be that integer, which matches exact
  rational arithmetic for all 999 alphas and every n up to 3000.
- A `sigmas` array of the wrong length now raises a `ValueError` that
  says a single value or one per reading is needed, instead of
  NumPy's broadcasting message.
- A `Model` with a dictionary `units` note (as in `examples/01`)
  raised `TypeError: unhashable type: 'dict'` when hashed, because
  `Model` is a frozen dataclass. `units` is now left out of the hash
  (it still counts for `==`).

### Behavior changes

- Gaussian pulse in seconds (center 0, width 1 ns, 25 samples from -3
  to 3 ns, reading error 0.01): planned and fitted error bar on the
  center 6.686976e-12 s in 0.1.1, 5.311778e-12 s in 0.2.0 (exact
  value from the analytic slopes: 5.311777e-12 s).
- `conformal_quantile(scores, 0.7)` with 9 scores: 4th smallest score
  in 0.1.1, 3rd smallest in 0.2.0; `coverage_exact(9, 0.7)`: 0.4 in
  0.1.1, 0.3 in 0.2.0. Results for alpha 0.01, 0.02, 0.05, 0.1, 0.2
  and 0.25 do not change.
- `audit_record` has one more key, `model_units` (empty string when
  the model has no units note); `report_text` prints a `units:` line
  when it is not empty.
- `design` returns two more keys (`identifiable`, `cov`).
- `sigmas` given as any array with exactly one element (for example
  shape `(1, 1)`) is now read as one value for all readings; in 0.1.1
  only shapes that NumPy could broadcast were accepted.

### Tests

- 27 new tests (43 in total, 2 to 4 s). New files
  `tests/test_derivatives_design.py` (zero-parameter slopes against
  analytic derivatives and against the same model in nanoseconds;
  bit-identical slopes where the old step was accurate; exact `jac`;
  exchange against exhaustive search over all subsets, including
  README example 9; `design`
  output in `repeats_for`), `tests/test_propagate_records.py`
  (`propagate` against closed forms, the first-order product formula
  and seeded simulation; units in records; the conformal rank against
  Python `fractions` for 999 alphas and n up to 120) and
  `tests/test_documented_claims.py` (claims the README already made
  without a test: the covariance of a fit without `sigmas` against
  `np.linalg.lstsq` and `s^2 (X^T X)^-1`, per-unit planning, the
  closed form of `repeats_for`, slopes of a nonlinear model against
  exact derivatives, coverage bounds over many n and alpha, every
  documented refusal including non-convergence and a parameter no
  reading responds to, and hashing a model with dictionary units).
- The suite was also run with Python 3.9, NumPy 1.22.0 and pytest
  7.0.0 (the CI oldest-dependencies job): 43 passed.

### Changed

- README: new examples 8 to 10 (propagation, exchange design, exact
  slopes), each with output obtained by running it; example 5 output
  shows the new `model_units` key; "Corrections", "Limits" and the
  test descriptions updated.

## v0.1.1 - 2026-09-22

### Fixed

- `Model.jacobian` (used by `information`, `design` and `fit`) took
  its finite-difference step as `1e-6 * max(|theta|, 1e-3)`. For a
  parameter smaller than 1e-3 in its own units the step, 1e-9, was
  too coarse; for a time constant of 1e-9 s it was the size of the
  parameter itself. The planned error bars then depended on the
  units the parameter was written in, a noiseless fit could stop
  away from the truth (V0 = 0.987 and tau = 0.938 ns instead of 1
  and 1 ns in the new test's RC model), and a model that divides by
  such a parameter was refused as "non-finite". The step is now
  `1e-6 * |theta|`. When that step changes the predictions by less
  than 1e-8 of their size (always for a parameter that is exactly
  zero, and for one that is tiny next to the rest of the prediction,
  such as a slope of 1e-12 beside an offset of 1), the 0.1.0 step
  `1e-6 * max(|theta|, 1e-3)` is used instead: a purely relative step
  would there be lost in floating-point rounding and give wrong
  slopes, wrong error bars and false "cannot tell the parameters
  apart" refusals. Results for parameters of size 1e-3 or more are
  unchanged.

### Tests

- New `test_small_parameters_unit_invariant`: the same RC model with
  tau in seconds and in nanoseconds gives the same planned error bars
  (to 1 part in 10^6) and the same noiseless fit, and the slopes of a
  model that divides by a 1e-9 parameter are finite and exact to
  1 part in 10^6. It fails on 0.1.0.
- New `test_near_zero_parameter_keeps_a_resolvable_step`: for a
  straight line with slope 1e-12, 1e-300 or 0, the slopes match the
  exact ones to 1 part in 10^6, and a noiseless fit of a flat line
  returns the textbook covariance. It guards the fallback above.
- The CI matrix now includes Python 3.10, which the classifiers
  claim but CI did not run, and a new `oldest-dependencies` job runs
  the suite on Python 3.9 with NumPy 1.22.0 and pytest 7.0.0, the
  lowest versions `pyproject.toml` allows.

### Changed

- README rewritten in plain language, with worked examples whose
  printed output is checked, a list of the actual refusals, and each
  test described with the tolerance it really uses.

### Corrections to the v0.1.0 notes

- "the recomputed greedy rule": no test recomputes the greedy
  selection step by step. The tests check that the picks are
  distinct, that they beat 30 random subsets, and that the two-point
  pick equals the best pair found by exhaustion.
- "linear-model covariance equals the textbook closed form exactly,
  planner and fit agree as one matrix": the tests assert this to a
  relative tolerance of 1e-6, not exactly.

## v0.1.0 - 2026-09-18

First release: the measurement-planning, calibration and audit-trail
loop that nine physics packages of this organization each grew for
their own instrument, extracted and generalized to ANY forward model
a lab can write as a Python function.

- `model`: the `Model` container -- a named forward function with
  named parameters and a mandatory `reference`.
- `plan`: `information` (predicted error bars from the design alone
  -- the same (J^T W J)^-1 matrix the fit reports), `design` (greedy
  D-optimal selection; Pukelsheim, SIAM (2006)), `repeats_for` (the
  exact 1/sqrt(r) law inverted in closed form).
- `fit`: pure-NumPy Levenberg-Marquardt weighted least squares with
  exact known-noise covariance, chi-squared checks, and
  scale-invariant identifiability refusals.
- `conformal`: split conformal prediction -- distribution-free
  intervals with the exact finite-sample guarantee (Vovk et al.
  (2005); Lei et al., JASA 113, 1094 (2018); Angelopoulos & Bates,
  arXiv:2107.07511), with the exact coverage formula exposed.
- `report`: JSON-serializable audit records (values, error bars,
  goodness of fit, identifiability, sha256 of the exact data,
  software versions, UTC timestamp, operator) and their
  human-readable rendering.
- `records`: a checked CSV contract with bit-exact round trips.
- Anchors: linear-model covariance equals the textbook closed form
  exactly, planner and fit agree as one matrix; 400 seeded
  Monte-Carlo runs match reported error bars; exact-degeneracy
  refusals; the rank-one determinant identity and the recomputed
  greedy rule; the two-point line design matched to the classical
  optimum by exhaustion; exact conformal coverage
  ceil((n+1)(1-alpha))/(n+1) verified by seeded simulation inside
  the published two-sided bound; audit-record JSON round trip and
  data-digest pinning; bit-exact file round trips.
