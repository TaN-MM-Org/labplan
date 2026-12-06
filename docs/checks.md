# How the results are checked

215 automated tests run on every push and pull request, on Python 3.9,
3.10, 3.11, 3.12, 3.13 and 3.14, and once more on Python 3.9 with the
oldest NumPy the package allows (1.22.0, with pytest 7.0.0). Since
0.5.0 the source distribution includes the files the tests read
(`CITATION.cff`, `examples/`), so the suite also runs from it. The
numerical checks compare against a formula, an identity or seeded
simulation computed in the test itself, not against numbers stored
from an earlier run. What the tests assert:

**Correlated errors, bounds, robust losses, profile intervals and
other design criteria (new in 0.11.0)**
- `fit(..., reading_cov=C)` equals the closed-form generalized least
  squares estimate and covariance of a straight line (1e-10, 1e-9) and
  its chi2; `information(..., reading_cov=C)` promises the fit's
  covariance; a diagonal `C` gives the ordinary weighted fit; and, with
  SciPy installed, a curved model agrees with `curve_fit` with a 2-D
  `sigma` (1e-5 of an error bar).
- `fixed` equals the fit of the reduced model (1e-12); an active bound
  equals the fit with that parameter fixed on it, an inactive one
  changes nothing, and with SciPy a bounded fit equals
  `least_squares` with the same bounds (1e-7).
- Every robust loss reaches the minimum of `least_squares` with the
  same loss and `f_scale` (1e-5 of an error bar); Huber with a scale
  far beyond every residual is least squares; and in 500 seeded
  simulations of a line with 10 % of the readings ten times noisier,
  the sandwich error bars of Huber and soft_l1 match the scatter of the
  estimates within 8 % while the scatter is less than half that of
  least squares.
- The incomplete beta function against I_x(1, 1) = x, I_x(a, 1) = x^a,
  1 - I_x(1, b) = (1 - x)^b and its symmetry; the t quantile against
  the closed forms for 1 and 2 degrees of freedom and the normal
  quantile; with SciPy, 500 random beta values (1e-11) and t
  quantiles (1e-9).
- `profile_interval` of a straight line is value -+ z sigma (known
  errors) and -+ t sigma with 10 degrees of freedom (unknown), to
  1e-5 of sigma; for a decay rate from a short record it matches a
  brute-force profile of 1601 fixed fits to the grid spacing and is
  asymmetric; for a rise seen only at its start the upper side is open
  and at the lower end chi2 has risen by exactly the threshold.
- Design criteria: A-optimal weights 1/4, 1/2, 1/4 and trace 8 for a
  quadratic, and 1/2, 1/2 for a line; the c-optimal design for the
  leading coefficient of degrees 3 and 5 is the Chebyshev design
  (weights 1/(2n) at the ends, 1/n inside, variance 4^(n-1); 1e-5);
  the intercept of a quadratic puts all counts at 0 with efficiency 1;
  the I-optimal value matches a direct search over three-point designs
  (1e-8); and for 20 random designs the efficiency bounds of
  `design_efficiency` contain the true efficiency.
- Without the new options a fit is bit for bit that of 0.10.0 (checked
  on 80 fits while developing; the existing tests are unchanged).

**Several data sets at once (new in 0.9.0)**

- `fit_groups` gives the same parameters (1e-9), covariance (1e-6) and
  chi-squared (1e-9) as the same fit written out by hand as one `Model`
  with a group column.
- Straight lines with a shared slope and their own offsets: the slope
  equals the pooled within-group regression and its error the closed
  form (1e-10, 1e-6); each offset equals its group's mean less the
  slope times the mean setting (1e-9).
- One group is a plain fit (1e-9).
- Since 0.10.0: the group-by-group slopes equal the central-difference
  slopes of the whole model (1e-7) with 10 groups, from at most 66
  calls of the law instead of 240, and the fit matches the one made with
  the whole model's slopes (within 1e-4 of an error bar, the fit's
  stopping tolerance; covariance 1e-5); exact group slopes give the
  same fit (1e-8) and a wrong-shaped one is refused.
- `leave_one_out` equals refitting the remaining groups by hand (1e-9),
  and its shift is the change over the full fit's error (to the fit
  tolerance, 1e-6).
- A scaling law with a shared critical value and exponent and one
  amplitude per curve, from seeded simulated curves: every parameter
  within four of its error bars of the truth, and a chi-squared
  consistent with the errors.

**Telling models apart (new in 0.8.0)**

- The chi-squared value at a level equals the closed forms for one
  degree of freedom (the square of the normal value) and two (`-2 ln
  level`) to 1e-12, and SciPy's `chi2.isf` to 1e-10 for 1, 4, 6 and 25
  degrees of freedom.
- The noncentral tail equals the closed form for one degree of freedom
  (`Phi(-s - m) + Phi(-s + m)`, written with `math.erfc`) to 1e-10, the
  two tails add to 1 within 1e-14, and SciPy's `ncx2` agrees to 1e-9
  for 1, 4, 6 and 25 degrees of freedom and noncentralities up to 400.
  Far in the lower tail, where SciPy returns 0, the result still equals
  the closed form (8.5e-81, to 1e-9). The SciPy comparisons run when
  SciPy is installed; the package itself needs only NumPy.
- The detuning-scan numbers of Section S14 of Mahim, Rahman and
  Mohsin (2026): noncentrality 50.7 to 52.7 (printed 51 to 53) and
  more than 99.99 % with five readings and 10 % error; 63.2 to 65.7 %
  with 20 % error and 83.7 to 95.4 % with seven readings, against the
  paper's 64 to 67 % and 84 to 96 % from 1000 simulated data sets
  each, inside their sampling error. The same chance results whichever
  model is true (1e-9), and the noncentrality equals the hand formula
  (1e-8).
- For models that are not straight lines (an exponential decay and a
  line, each fitted to the other at 12 settings) the chance agrees
  with fitting 3000 simulated data sets within four standard errors.
- Scaling every error by `error_factor_for_target` gives the target
  chance to 1e-8; identical models are rejected only at the level
  (1e-6).

**Planning and fitting**

- On noiseless straight-line data with reading error 0.05, the fit
  recovers both parameters to 1e-8, chi2 is below 1e-12 with 10
  degrees of freedom, the covariance matches the textbook formula
  `sigma^2 (X^T X)^-1` (NumPy `allclose` with relative tolerance 1e-6
  and absolute 1e-15), and the planned error bars from `information`
  equal the fitted ones to 1 part in 10^6.
- In 400 seeded simulated experiments (reading error 0.2), the
  spread of the fitted parameters matches the reported error bars
  within 15 %.
- A nonlinear model (exponential decay) is fitted from a poor start
  and recovers both parameters to 1e-6 on noiseless data.
- A model whose two parameters only appear as a sum is reported not
  identifiable by `information` (the smallest singular value of the
  rescaled matrix is below 1e-10 of the largest), and is refused by
  `fit` and by `design`.
- The same RC charging model written with its time constant in
  seconds (1e-9) and in nanoseconds (1) gives the same planned error
  bars to 1 part in 10^6 and the same noiseless fit (values to
  1 part in 10^6), and the slopes of a model that divides by a
  1e-9 parameter are finite and match the exact derivative to 1 part
  in 10^6 (added in 0.1.1; see below).
- A parameter near zero still gets usable slopes: for the straight
  line with slope 1e-12, 1e-300 or 0 (intercept 1), `Model.jacobian`
  matches the exact slopes to 1 part in 10^6, and a noiseless fit of
  a flat line (true slope 0) recovers both parameters to 1e-8 with
  the textbook covariance (relative tolerance 1e-6; added in 0.1.1).
- Repeating a design 9 times divides every planned error bar by 3, to
  1 part in 10^9; the `r` that `repeats_for` returns meets the target
  and `r - 1` repeats would not, and equals `ceil((sigma / target)^2)`
  for the largest ratio, with the predicted error bars `sigma /
  sqrt(r)` (relative 1e-12).
- Without `sigmas`, the fitted covariance equals the ordinary
  least-squares formula `s^2 (X^T X)^-1` with `s^2` = residual sum of
  squares / (n - p), and the values equal `np.linalg.lstsq` (relative
  tolerances 1e-6 and 1e-8). `information` without `sigmas` gives
  error bars exactly 1/0.05 of those with `sigmas=0.05` (relative
  1e-12), and fewer settings than parameters are reported not
  identifiable.
- Slopes of an exponential decay match the exact derivatives to
  relative 1e-6 (added in 0.2.0).

**Slopes: parameters at zero and exact slopes** (added in 0.2.0)

- A Gaussian pulse written in seconds with center `t0 = 0` and width
  1 ns: every column of the numerical slopes matches the exact
  derivative to 1e-5 of the column's largest value; the planned error
  bars match the exact `(J^T W J)^-1` to relative 1e-5, and equal
  those of the same model written in nanoseconds to relative 1e-5; a
  noiseless fit in seconds reports the exact error bar on `t0` to
  relative 1e-5. (With 0.1.1 the slope of `t0` was 31 % off and its
  planned error bar 26 % too large; this test fails on 0.1.1.)
- Where the 0.1.0 fallback step was already accurate (a slope of 0 or
  1e-300 beside an intercept of 1, a phase of 0 in a sine, a rate of
  0 in an exponential), the slopes are bit-for-bit the central
  difference with step 1e-9, recomputed by hand in the test; and a
  model that loses digits in its own arithmetic does not get worse
  slopes than that step gave.
- With `jac=`, `jacobian` returns exactly the supplied array, the
  numerical slopes agree with it to 1e-5 of the largest slope, the
  planned covariance equals the exact `(J^T W J)^-1` to relative
  1e-9 (entries compared on the scale `sqrt(C_ii C_jj)`), and a
  noiseless fit recovers the amplitude to 1e-9 and the width to 1
  part in 10^9. Wrong shapes, non-finite values and a non-callable
  `jac` are refused.

**Error bars of derived numbers** (added in 0.2.0)

- `propagate` of straight-line predictions at three settings equals
  the closed form `A C A^T` (relative 1e-6); at setting 0 it equals
  the offset's own error bar.
- For a product `a b` it equals the textbook first-order formula
  `b^2 C_aa + a^2 C_bb + 2 a b C_ab` (relative 1e-6).
- In 300 seeded simulated fits (reading error 0.2) the scatter of
  `4 gain + offset` matches the propagated error bar within 15 %.
- Propagating with the planned covariance equals propagating with the
  covariance of a noiseless fit (relative 1e-6).

**Design**

- `design` returns 5 distinct picks from 15 candidates, and their
  information determinant is at least that of each of 30 random
  5-point subsets.
- Asked for 2 picks on the straight line, it returns the pair with
  the largest determinant among all 105 pairs, found by checking each
  one; asked for 4 of 12 settings on a line, its first two picks are
  the two ends.
- With `exchange=True`, on 24 seeded problems (a decay with
  background, 3 to 5 picks from 12 candidates) the result has the
  largest determinant of all subsets, found by checking each one, in
  all 24 cases, while the greedy picks alone miss it in 6; the result
  is never worse than the greedy one, no single swap improves it, and
  the returned information matrix belongs to the returned indices;
  for example 9 above, the exchange triple is the best of all 4495
  triples and the greedy triple is not (added in 0.2.0).
- A `design` result gives the same error bars and covariance as
  `information` on the chosen settings (relative 1e-9), and
  `repeats_for` returns the same `r` for either (added in 0.2.0; it
  was refused in 0.1.1).
- The identity `det(A + g g^T) = det(A) (1 + g^T A^-1 g)`, which
  explains why each greedy pick can only add information, holds to
  1 part in 10^9 on 20 random matrices. (This checks the identity,
  not the `design` function.)

**Conformal prediction**

- `conformal_quantile` equals the `k`-th smallest score, compared with
  `==`, for alpha 0.05, 0.1 and 0.25.
- `coverage_exact(29, 0.1)` lies between `1 - alpha` and
  `1 - alpha + 1/(n + 1)`, and 4000 seeded simulated trials hit it
  within 4 binomial standard deviations.
- Too few scores, alpha outside 0 to 1 and negative scores are
  refused; `conformal_interval` gives `prediction -/+ q`.
- For every alpha from 0.001 to 0.999 in steps of 0.001 and every n
  from 1 to 120, `coverage_exact` equals `k / (n + 1)` with `k`
  computed in exact fractions from the decimal alpha, and refuses
  exactly when that `k` exceeds n; for alpha 0.01, 0.05, 0.1, 0.2,
  0.3 and 0.45 the minimum number of scores named in the refusal is
  the exact one (added in 0.2.0).
- For n from 1 to 199 and six levels of alpha, `coverage_exact` lies
  between `1 - alpha` and `1 - alpha + 1/(n + 1)`.

**Records and files**

- An audit record is unchanged, compared with `==`, after
  `json.dumps` and `json.loads`; its digest is the fit's; changing one
  reading by 1e-9 changes the digest; `report_text` contains the
  expected lines and refuses a non-record.
- The model's units note (text or a dictionary) reaches the fit
  result and the audit record, survives the JSON round trip and
  appears in `report_text`; a record without it (as written by 0.1.x)
  still renders (added in 0.2.0).
- Saving and loading a CSV file with 3 setting columns and sigmas
  gives back identical arrays (`np.array_equal`); a file with 1
  setting column and no sigmas loads back with the right shape and
  `sigmas` `None`; a wrong header is refused. Awkward values (1/3,
  1e-300, -2.5e17, pi) come back identical, and an empty file, a file
  with no data rows, a row of the wrong length, a non-number, a
  negative sigma and a non-finite reading are each refused.
- The version in the package matches `pyproject.toml` and
  `CITATION.cff`, and every name in `__all__` exists.

**Added in 0.3.0**

- A straight line fitted without `sigmas` to readings scaled by 1,
  1e-3, 1e-6, 1e-9, 1e-12 and 1e-15 gives the values of
  `np.linalg.lstsq` to 1e-6 of their standard errors and the error
  bars of `s^2 (X^T X)^-1` to relative 1e-6, at every scale (0.2.0
  was 1.3 standard errors off at 1e-12; this test fails on 0.2.0).
  Noiseless lines and exponential decays at scales 1, 1e-6 and 1e-12
  still converge to the truth (relative 1e-12 and 1e-9). A weighted
  fit of the same small readings equals weighted least squares from
  `np.linalg.lstsq`.
- `propagate` accepts a fitted covariance and gives the closed form
  `a C a^T` (relative 1e-6), but refuses the same covariance copied to
  3 significant digits (it has a negative eigenvalue; 0.2.0 returned
  an error bar of 0) and a covariance with a correlation of 2. It
  accepts a parameter held fixed (zero variance and covariances) and
  a planned covariance with condition number 4e9, just inside the
  limit.
- `goodness_of_fit`: for every number of degrees of freedom from 1 to
  80 and twelve values of chi2 from 1e-8 to 1200, `p_value` equals
  the closed form computed in the test with the standard library (the
  finite Poisson sum for even degrees of freedom; `erfc` plus the
  recurrence `Q(a + 1, x) = Q(a, x) + x^a e^-x / Gamma(a + 1)` for odd
  ones) to relative 1e-12, and `p_value + p_value_low = 1`. Small
  lower tails match `-expm1(-chi2/2)` (2 degrees of freedom) and
  `erf(sqrt(chi2/2))` (1 degree of freedom) to relative 1e-13.
  `p_value_low` equals Simpson's-rule integration of the chi-squared
  density to 1e-10 for 20 cases, and `p_value` matches the fraction
  of 20000 seeded chi-squared draws above three quantiles within 4.5
  binomial standard errors. For 400 seeded straight-line fits with
  correct Gaussian errors the p-values are uniform: each tenth of
  (0, 1) holds 40 of them within 4.5 binomial standard deviations,
  and their mean is 1/2 within 4.5 standard errors.
- `load_columns` reads a commented, comma-separated export with a
  quoted text column and a blank line back to the numbers typed into
  it (`np.array_equal`), and agrees exactly with `np.genfromtxt` on
  the same file; tab, semicolon and space separated tables agree with
  the written numbers and with `np.genfromtxt`; a semicolon file with
  decimal commas and a byte-order mark is read correctly; a file
  written by `save_measurements_csv` reads back identically; a
  preamble is skipped with `skip_rows`, and a file without a header
  is read by column positions. Each refusal in the list above fires
  with the expected message.

**Added in 0.4.0**

- A decay of 10 on a background of 1000, with its time constant
  `tau = 1e-9` written in seconds (samples from `t = 0`): the slopes
  match the exact derivatives to 1e-5 of each column's largest value,
  the planned error bars match the exact `(J^T W J)^-1` to relative
  1e-5, and a fit from that guess equals the fit with exact slopes to
  1e-4 of an error bar (0.3.0 refused all three; this test fails on
  0.3.0). Where the fallback step already gave finite values the
  slopes are unchanged bit for bit. A `rel_step` of 0, a negative,
  NaN, infinite or non-numeric one, and a fractional `n` in
  `coverage_exact` are refused.
- `design` (greedy, and with `exchange=True`) returns the same
  indices and the same information matrix (compared with `==` in
  0.4.0, to 1e-12 of the largest entry since 0.5.0) as the
  0.3.0 loops, kept in the test as the reference, on 21 problems (a
  decay, a Gaussian peak with a sloped background and a plane in two
  settings, with 2 to 8 picks from 9 to 60 candidates, including
  exact ties from repeated candidates), also when the batches are cut
  to 7 candidates.
- `inverse_predict` on a straight line equals the NIST/SEMATECH
  e-Handbook formula (section 2.3.6.7.3), typed into the test, for
  the value (relative 1e-12) and the error bar (relative 1e-7), and
  the covariance of three readings equals the closed form. On an
  exponential decay with background it equals the closed-form inverse
  `-tau ln((y - B) / A)` and the error bar from its partial
  derivatives (relative 1e-6). For 20000 seeded replicate
  calibrations (least squares done in the test with NumPy) followed
  by a new reading, the scatter of the inverse values matches the
  planned error bar within 3 %. On a saturating response the
  first-order error bar matches seeded simulation within 2 % where it
  is accepted; where it is refused (the slope changes by 65 % within
  one error bar) the simulated scatter is more than 25 % larger. Each
  refusal fires.
- `runs_test`: for every n1 and n2 from 1 to 7 the tail probabilities,
  the mean and the variance of the number of runs equal the counts
  over all arrangements of the signs (relative 1e-12); for n1, n2 up
  to 900 and 700 the tails equal exact integer arithmetic (relative
  1e-9). On 4000 seeded sets of random signs and of residuals of
  correct straight-line fits the false-alarm rate at the 5 % level is
  at most 5 % plus 4.5 binomial standard errors; on curved readings
  fitted with a line and errors stated 3 times too large, chi-squared
  gives p = 0.994 while the runs test gives p = 0.001.
- The two tutorials run and print exactly the output shown in their
  docstrings and in this README; their results agree with the values
  used to simulate the data within 3 error bars, and their printed
  numbers agree with each other (error bar parts adding in
  quadrature, the repeat count, the error bar of `1/tau`).

**Added in 0.5.0**

- `fit_xy` on Pearson's data with York's weights (as tabulated by
  Cantrell, 2008): slope and intercept equal the values Cantrell's
  Table 2 gives in its "Williamson-York" row (-0.48053 and 5.4799,
  to the printed digits), and equal York's iteration, written out in
  the test from the equations as Cantrell gives them, to 1e-6 of an
  error bar (measured: 4e-10); the error bars equal York's standard
  errors at the adjusted points (relative 1e-7) and, rounded, the
  values printed by the R package bfsl (0.29497 and 0.05799, chi2
  11.87 on 8 degrees of freedom, p = 0.1573). The ordinary weighted
  fit of the same data gives Cantrell's "Std Lst-Sqrs w/wgts" row
  (-0.61081 and 6.1001).
- For a straight line, the minimum chi2 of `fit_xy` equals the closed
  form `sum (y - a - b x)^2 / (sigma_y^2 + b^2 sigma_x^2)` (relative
  1e-10) and the fitted settings equal the hand-derived
  `x + b sigma_x^2 r / (sigma_y^2 + b^2 sigma_x^2)`. For an
  exponential decay with errors in the times, the gradient of the
  minimized sum, computed in the test with exact derivatives, is zero
  at the solution (below 1e-5 in units of the error bars), and the
  covariance equals the effective-variance formula built from exact
  derivatives (1e-6 of `sqrt(C_ii C_jj)`). In 300 seeded data sets
  the scatter of the fitted slope matches its error bar within 15 %,
  the mean slope is the truth within 4.5 standard errors and chi2
  averages `n - p`, while `fit` on the same data is biased low by more
  than 10 standard errors. Exact settings give the result of `fit`
  (1e-6 of an error bar), an exact second setting column is left as it
  is, and the fit is the same in seconds and in nanoseconds. Every
  refusal fires.
- The conformal rank at large `n`: for alpha = 0.0001 and n = 109998
  (and for the first failing `n` of alpha 0.001, 0.0001, 0.1234, 0.05
  and 0.1), `coverage_exact` and `conformal_quantile` use the rank of
  exact rational arithmetic (this test fails on 0.4.0); for 193
  alphas, including 1/3, `1 - 0.9` and alphas within 1e-9 of 0.1, and
  every `n` up to 2000, the rank equals that of 0.4.0.
- `inverse_predict` for 40 readings of four models (a quadratic, an
  exponential decay, a saturating response and a logarithm) equals
  the 0.4.0 loop, kept in the test, within tolerances derived from
  the rounding of the model (the solution within `2 x 64 eps F / |slope|`
  for predictions of size `F`; slopes, error bars and covariances
  within twice the resulting relative bound); readings exactly on a
  scan point give that point; every refusal gives the 0.4.0 message
  for the same reading; `full_cov=False` gives the same values and
  slopes and error bars within the rounding bound of the different
  summation order; scanning the readings in small blocks gives the
  same numbers, compared with `==`.
- The test of the batched `design` against the 0.3.0 loops now
  compares the information matrices to 1e-12 of their largest entry
  (and would accept different picks only for a tie within 1e-9 in
  the log-determinant), instead of digit for digit.
- The new tutorial prints exactly the output shown above and in its
  docstring; the unknown is within 3 error bars of its simulated
  value, the error bar parts add in quadrature, the reading part
  equals `0.2 / sqrt(5) / c1`, and the ratio of the two error bars on
  `c1` and the two chi2 values agree with the effective-variance
  factor `1 + (c1 u_T / u_V)^2`.

**Added in 0.6.0**

- `design_weights` for polynomials of degree 1 to 5 on [-1, 1] gives
  the classical best design, equal weights `1/(m + 1)` at -1, 1 and
  the roots of the derivative of the Legendre polynomial `P_m` (each
  weight within 1e-6, less than 1e-6 elsewhere). The test does not
  take that design on trust: it checks with its own code, on 20001
  points of [-1, 1], that the largest `d(x)` there equals the number
  of parameters, which proves it best. On a plain grid the line and
  the quadratic get 1/2 at the ends and 1/3 at -1, 0 and 1 (within
  1e-9).
- An exponential decay `A exp(-t / tau)` gets half of the
  measurements at `t = 0` and half at `t = tau`, and the decay on a
  background gets thirds at 0, at `1 - 3 e^-3 / (1 - e^-3)` and at 3
  (for `tau = 1` on [0, 3]); both are worked out by hand in the tests
  and proven best there in the same way.
- For a decay on a background, a Gaussian peak and a quadratic
  surface in two settings, `sum_i w_i d_i = p` (relative 1e-8, with
  `d_i` recomputed in the test), the largest `d_i` is at most
  `p (1 + tol)`, and `fisher`, `sigma` and `cov` are those of `M`. The
  weights do not change when the parameters and settings are written
  in seconds or nanoseconds or all reading errors are scaled
  (1e-6); with exactly `p` candidates they are `1/p` whatever the
  reading errors.
- For 300 random designs on 21 candidates for a quadratic, whose best
  design is known exactly, the bounds of `design_efficiency` contain
  the exact D-efficiency (designs that cannot identify the parameters
  get 0); the same for the picks of `design`.
- In 24 small problems (4 models, 5 to 8 candidates, `n_total` from
  `p` to `p + 5`) the `counts` are as good as the best of all
  multisets of measurements, found by checking each one. That does
  not prove the rounding is always best; its bounds are reported.
- For the line with exact slopes and reading error 0.05,
  `repeats_for` on the best weights returns 25 measurements for a
  target of 0.01, and 13 measurements at each end give error bars of
  `0.05 / sqrt(26)` (relative 1e-9).
- `fit_xy` on a logarithmic response with settings from 2e-3 to 1e3
  and from 1e-3 to 1e3: the gradient of the minimized sum, computed
  in the test with exact derivatives, is zero at the solution (below
  1e-5 in units of the error bars), and the covariance equals the
  effective-variance formula built from exact derivatives (this test
  fails on 0.5.0, which stopped at a gradient of 0.009 for the first
  set and refused the second).
- The refusal of `conformal_quantile` names the level to enough
  digits (0.9999 for alpha = 0.0001), and `load_columns` refuses a
  `skip_rows` of 2.7 (both fail on 0.5.0).
- Every Python example in this README runs and prints exactly the
  output shown below it (16 tests; before 0.6.0 only the tutorials
  were checked this way).

**Added in 0.7.0**

- `fit_xy` with `xy_correlation` on Pearson's data with York's
  weights and correlations 0.5, -0.7 and a spread from -0.9 to 0.9:
  slope and intercept equal York's iteration with correlation,
  written out in the test from the algorithm listed by Wehr and
  Saleska (2017, Appendix A), to 1e-6 of an error bar (measured:
  2e-9 at most); the error bars equal York's at the adjusted points
  (relative 1e-7; measured 6e-10), and chi2 equals the closed form
  `sum (y - a - b x)^2 / (sigma_y^2 + b^2 sigma_x^2 - 2 b r sigma_x
  sigma_y)` (relative 1e-10; measured 5e-15). For a plane in two
  settings, each with its own correlation, chi2 and the fitted
  settings equal the closed form worked out by hand in the test. For
  an exponential decay with errors in the times, the gradient of the
  correlated sum, computed in the test with exact derivatives and the
  inverse 2 x 2 covariance of each measurement, is zero at the
  solution (below 1e-5 of an error bar; measured 6e-10), and the
  covariance equals the effective-variance formula with the
  correlation term (measured 1.7e-9). In 200 seeded data sets with
  correlation 0.6 the scatter of the slope is 1.046 times its error
  bar and chi2 averages 12.83 for 13 degrees of freedom; leaving the
  correlation out gives 5.59. Correlation 0 gives the earlier fit
  exactly, digest included, and every refusal fires.
- `propagate_mc`: for linear functions the result is the linear map
  of the result for the parameters themselves (relative 1e-12) and
  agrees with `propagate` within the random error; for the product of
  two correlated Gaussian parameters the mean and variance are the
  exact ones from the moments of a Gaussian, and for `exp` of a
  Gaussian the mean, standard deviation and both interval ends are
  the exact lognormal ones, each within 4.5 standard errors of the
  draws (measured: at most 1.25). A parameter with zero variance
  stays fixed, the same seed repeats the result, and every refusal
  fires.
- The three corrections below, each with a test that fails on 0.6.0:
  the conformal rank for long decimals and fractions (against exact
  rational arithmetic, for 400 random decimals of 9 to 15 digits at
  `n` up to 1e7, and for 1/3 at `n` = 600000001); the slopes of a
  fringe `A cos(2 pi df t + 0.3) + 0.5` at `df = 0` Hz with times in
  seconds over 1 ms, 10 us, 0.1 us and 1 ns (slopes within 1e-6 of
  the exact ones, measured 1e-8; planned and fitted covariances
  within 1e-6, measured 6e-9); and `fit_xy` for a saturating response
  with settings at zero (gradient below 1e-5 of an error bar,
  measured 3e-9). A parameter whose first derivative is really zero
  (it enters as `th^3`) keeps its zero slopes and is still refused.
- Every example in the README and in the `docs/` pages prints exactly
  what is shown (25 example tests in all, examples 19 to 24 of
  `docs/examples.md` included).

Every refusal listed in "When it refuses, and why" is checked to
fire, including a fit that does not converge within `max_iter` steps
(a `RuntimeError`) and a parameter that no reading responds to (an
all-zero slope column: `information` reports it not identifiable,
`fit` and `design` refuse). A `Model` whose `units` note is a
dictionary can be hashed (used as a dictionary key or in a set), and
equal models hash equally.

## Corrections in earlier versions

**0.7.0 fixed three wrong answers.**

- *Slopes for a parameter at zero whose natural size is large.* For
  a parameter at zero the numerical slopes use a step of 1e-9 in the
  parameter's own units. Since 0.2.0 that step was checked against
  smaller ones, but never against larger ones. For a detuning `df`
  of 0 Hz in a fringe `A cos(2 pi df t + 0.3) + 0.5` with times in
  seconds, a step of 1e-9 Hz moves the phase by about 6e-14 over
  10 us, close to rounding. Over 1 ms the slope was 1e-4 wrong and
  over 10 us 1.2 % wrong (planned error bar on `df` 709.16 Hz instead
  of 710.85 Hz). Over 0.1 us the slope was rounding only: the plan
  was refused as not identifiable, and `fit` returned an error bar on
  `df` of 42751 Hz instead of 71085 Hz (40 % too small) and one on `A`
  of 0.00190 instead of 0.00321. 0.7.0 enlarges the step in such cases
  (see `Model.numeric_jacobian` above) and gives the exact values to
  1e-8. Slopes whose rounding error stays below 1e-4 are unchanged,
  bit for bit (the tests of earlier versions check this), and so is
  every README example and tutorial.
- *`fit_xy` slopes at settings near zero.* Where a setting is at or
  near zero, the slope `df/dx` used a step of 1e-6 of the largest
  setting in its column, unchecked. For a response
  `a + b x / (x + 0.01)` with settings from 0 to 1000 that step is a
  tenth of the bend. On the data of the new test 0.6.0 gave
  a = 1.02852766 +/- 0.01717228 and b = 1.97405205 +/- 0.01803276,
  chi2 = 12.816825; 0.7.0 gives a = 1.02850360 +/- 0.01714371 and
  b = 1.97407688 +/- 0.01800382, chi2 = 12.816822, at which the
  gradient of the minimized sum, computed with exact derivatives, is
  zero to 3e-9 of an error bar (0.6.0: 0.003). The values moved by
  0.0014 of an error bar and the old error bars were 0.16 % and
  0.17 % too large.
  The step is now checked against smaller ones, as for parameters.
- *The conformal rank for an alpha with more than 8 significant
  digits.* Such an alpha used the rule of 0.4.0, which read
  `alpha = 0.099999999999` as 0.1: for `n = 9` it returned `k = 9`
  and `coverage_exact(9, 0.099999999999)` = 0.9, below the promised
  1 - alpha = 0.900000000001 (and the same at every `n + 1` that is a
  multiple of 10). For `alpha = 1/3` the rank was one too small from
  `n` of about 5e8. Since 0.7.0 every alpha is read as an exact
  number (see "When the model may be wrong" above), so `n = 9` is
  refused for that alpha and `coverage_exact(19, 0.099999999999)` is
  0.95. Decimals of up to 8 digits, 1/3, 2/3 and 1/7 give the same
  rank as before at every `n` up to 2000 (a test checks this).

**0.6.0 fixed one wrong answer.**

- *`fit_xy` used too large a step for the slopes with respect to
  settings spread over many decades.* The slope `df/dx` of every
  setting was taken with a step of 1e-6 of the largest setting in its
  column. For settings from 2e-3 to 1e3 that step is 1e-3, half the
  smallest setting, so the slopes there were wrong and the fit
  stopped where the minimized sum is not at its minimum. For a
  response `a + b log(x)` with 13 such settings, each with a 5 % error
  (the data of the new test), 0.5.0 returned a = 0.99719970 +/-
  0.00896739 and b = 0.49912153 +/- 0.00221872, chi2 = 10.286626;
  0.6.0 returns a = 0.99716394 +/- 0.00890988 and b = 0.49913337 +/-
  0.00219089, chi2 = 10.286532. The values moved by 0.004 and 0.005 of
  an error bar, the fitted settings by up to 0.006 of theirs, and the
  old error bars were 0.6 % and 1.3 % too large. An independent fit of
  the same sum with exact derivatives (SciPy's `least_squares`, run
  outside the test suite) agrees with 0.6.0 to 3e-10 of an error bar.
  With settings from 1e-3 the step reached zero, `log(0)` is not
  finite, and 0.5.0 refused the fit. Since 0.6.0 the step is 1e-6 of
  each setting, and the old step is kept only where that does not
  resolve the change, as `Model.numeric_jacobian` does for
  parameters. Other fits change only at the level of the search's
  stopping rule: on the Pearson-York data, 20 seeded decays with
  errors in the times and a two-setting model, by at most 7e-8 of an
  error bar (values) and 1.5e-9 (relative, error bars).

Also in 0.6.0: the refusal of `conformal_quantile` printed the level
to 3 digits, so any alpha below 0.0005 said "cannot certify level 1"
(alpha = 0.0001 now says 0.9999); and `load_columns(skip_rows=2.7)`
silently skipped 2 lines, and now refuses, as `design` has refused
`n_pick=2.5` since 0.3.0.

**0.5.0 fixed one wrong answer.**

- *The conformal rank was one too small for some alphas at large n.*
  The rank `k = ceil((n + 1)(1 - alpha))` took any product within
  1e-9 (relative) above an integer to be that integer, to undo the
  binary rounding of a decimal alpha. For large `n` that tolerance
  is larger than the true fraction: for alpha = 0.0001 (a 99.99 %
  band) and n = 109998 calibration scores, (n + 1)(1 - alpha) is
  109988.0001, so `k` should be 109989, but 0.4.0 used 109988.
  `coverage_exact` then returned 0.99989999909, below the promised
  1 - alpha = 0.9999, and `conformal_quantile` returned the score one
  rank too low. With alpha = 0.001 the first such `n` is 1001998.
  Since 0.5.0 a decimal alpha of up to 8 significant digits (also when
  it was computed, as `1 - 0.9`) is read exactly and `k` is computed
  in integer arithmetic; `coverage_exact(109998, 0.0001)` is now
  0.99990909. For every alpha and `n` the earlier tests covered
  (alpha 0.001 to 0.999, `n` up to 3000) the rank is unchanged. The
  error was at most one rank, so the coverage was too low by at most
  1/(n + 1), but the guarantee is stated exactly, so it was wrong.

Also in 0.5.0: the source distribution left out `CITATION.cff` and
`examples/`, so one test failed and three were skipped when the suite
was run from it; it now includes them.

**0.4.0 fixed one wrong refusal.**

- *A small parameter whose effect is small next to the largest
  reading could be refused as "non-finite".* For a parameter whose
  relative step is too small to show next to the largest prediction,
  the slopes fall back to the 0.1.0 step `1e-6 * max(|theta|, 1e-3)`,
  which is 1e-9 for any parameter below 1e-3. For a time constant of
  1e-9 s that step is the parameter itself: `tau - h = 0`. A decay of
  10 on a background of 1000 (any amplitude below about 1/73 of the
  background) with `tau = 1e-9` and samples from `t = 0` then divided
  0 by 0, and `information`, `design` and `fit` stopped with "the
  forward function returned non-finite predictions; check theta and
  x", although the model is finite at that `tau`. 0.4.0 divides such
  a step by 10 until the model is finite and then checks it as
  before: the planned error bar on `tau` is 1.4189183e-10 s, equal to
  the exact value from the analytic slopes to 6e-9 relative. Results
  that 0.3.0 could compute are unchanged.

Also in 0.4.0: `Model.numeric_jacobian(rel_step=0)` (or a negative
step) failed with an `UnboundLocalError` and now explains the
problem; `coverage_exact(29.9, 0.1)` returned the answer for n = 29
and now refuses.

**0.3.0 fixed two wrong answers.**

- *A fit without `sigmas` could stop too early when the readings are
  small numbers in their own units.* Without `sigmas` the quantity
  being minimized is the sum of squared residuals, in the readings'
  units squared. The search stopped once a step changed it by less
  than `tol * (1 + sum)`, and that fixed 1 is enormous for readings
  of order 1e-12 (a current of a few picoamperes written in
  amperes): every change was below it, and the fit stopped after its
  first, still damped, step. For a straight line through 12 such
  readings (gain 2e-12 A/V, noise 5e-14 A) 0.2.0 returned gain
  1.99116e-12 and offset 1.35943e-13 after 1 step, 1.30 and 1.15
  standard errors away from the least-squares answer (2.00051e-12
  and 1.10355e-13), with error bars about 10 % too large (7.18e-15
  instead of 6.54e-15 on the gain). With readings of order 1e-9 and
  relative noise 1e-5 it stopped 0.60 standard errors off. 0.3.0
  measures the change in units of the residual variance (at most 1)
  and gives the least-squares answer to 1e-6 of a standard error at
  every scale tested. Fits with `sigmas` are unchanged bit for bit;
  fits without them whose residual variance is below 1 may take a
  step or two more and then change far below their error bars (in
  300 random straight-line fits with readings from 1e-3 to 1e3, 253
  gave identical results and the largest change was 3.4e-6 of a
  standard error, the size of the rounding differences between
  `fit` and `np.linalg.lstsq` themselves). If you used 0.2.0
  or earlier without `sigmas` on readings much smaller than 1, please
  re-run those fits.
- *`propagate` returned an error bar of 0 for an invalid covariance.*
  A covariance that is not positive semidefinite gives some
  combination of parameters a negative variance. That happens, for
  example, when the covariance of a strongly correlated fit is copied
  to a few digits: a line measured at settings 100 to 101 has slope
  and offset correlated at -0.999995, and its covariance rounded to
  3 significant digits has a negative eigenvalue. With it, the error
  bar of the predicted reading at 100.5 came out as 0.0 (the right
  value is 0.0144), with a negative variance in the returned `cov`.
  Such a matrix is now refused with an explanation.

**0.2.0 fixed three wrong answers.**

- *Slopes for a parameter at zero.* When a parameter was exactly zero
  (or too small for its relative step to show), 0.1.1 used a fixed
  step of 1e-9 in the parameter's own units, which can be far too
  large. For a Gaussian pulse written in seconds, with center 0 and
  width 1 ns, that step equals the width: the slope with respect to
  the center was 31 % wrong, and both the planned and the fitted
  error bar on the center came out as 6.687e-12 s instead of the
  exact 5.312e-12 s (26 % too large). The step is now checked
  against a 10 times smaller one and reduced while they disagree;
  0.2.0 gives 5.312e-12 s. Where the fixed step was already accurate
  the slopes are unchanged, bit for bit. If you used 0.1.x with a
  parameter at or near zero whose natural size is far from 1 in its
  units, please re-run those results.
- *`repeats_for` refused the output of `design`* with the message
  "the plan is not identifiable", because `design` did not report
  `identifiable`. It now does (and also returns `cov`).
- *Conformal rank for some alpha.* In binary floating point
  `1 - 0.7` is slightly more than 0.3, so for alpha = 0.7 and n = 9
  the rank `ceil(10 * 0.3)` came out as 4 instead of 3:
  `conformal_quantile` returned the 4th smallest score and
  `coverage_exact(9, 0.7)` returned 0.4 instead of 0.3. In a scan of
  all alphas 0.001 to 0.999 (steps of 0.001) and n up to 3000 this
  happened for 255 of the 999 alphas (3595 alpha/n pairs), none of
  them 0.01, 0.02, 0.05, 0.1, 0.2 or 0.25. In every case the rank was
  one too large, so the band was slightly wider than needed, never
  narrower.

**0.1.1 fixed a unit-dependence in the derivative step.** In 0.1.0,
`Model.jacobian` (used by `information`, `design` and `fit`) never
used a step smaller than 1e-9 in absolute terms. For a parameter
smaller than 1e-3 in its own units that step was too coarse, and for
a time constant of 1e-9 s it was as large as the parameter itself.
The planned error bars then depended on the units the parameter was
written in, a noiseless fit could stop away from the truth (0.987 and
0.938 ns instead of 1 and 1 ns in the new test's model), and a model
that divides by such a parameter was refused as non-finite. The step
is now 1e-6 times the parameter's size, falling back to the 0.1.0
step only when that relative step is too small to change the
predictions measurably (a parameter that is exactly zero, or one that
is tiny next to the rest of the prediction, such as a slope of 1e-12
beside an offset of 1). Results for parameters of size 1e-3 or more
do not change. If you used 0.1.0 with parameters smaller than 1e-3
in their own units, please re-run those results.

Also in 0.1.1: CI now runs Python 3.10 (claimed but not tested
before) and the oldest allowed NumPy. The 0.1.0 release notes said
the tests recompute the greedy rule (they do not; the checks are the
ones listed above) and that planner and fit agree exactly (the tests
assert 1 part in 10^6).

The full history is in [CHANGELOG.md](../CHANGELOG.md).
