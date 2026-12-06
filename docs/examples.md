# Examples

Each example below runs as written, and the output shown is what it
printed with labplan 0.7.0 (a test checks this). The model, the
numbers and the noise are illustrative; the random numbers come from
fixed seeds, so the output is repeatable.

## 1. Before measuring: will this design work, and how well?

```python
import numpy as np
from labplan import Model, information

# A sensor whose reading is a straight line in the setting x:
# reading = gain * x + offset. All numbers here are illustrative.
line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")

x_planned = np.linspace(0.5, 5.0, 12)     # 12 planned settings
plan = information(line, theta=[2.0, 0.0], x=x_planned, sigmas=0.05)
print("identifiable:", plan["identifiable"])
for name, s in plan["sigma"].items():
    print(f"expected error bar on {name}: {s:.5f}")
```

```
identifiable: True
expected error bar on gain: 0.01022
expected error bar on offset: 0.03160
```

`theta` is your best guess of the parameters (from a datasheet or a
previous calibration); the answer is computed there. `sigmas=0.05`
says each reading will have an error bar of 0.05. Every `Model`
needs a `reference` string saying where the model comes from.

## 2. Choose the settings, and count the repeats

```python
import numpy as np
from labplan import Model, design, information, repeats_for

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
candidates = np.linspace(0.5, 5.0, 12)

pick = design(line, [2.0, 0.0], candidates, n_pick=4, sigmas=0.05)
print("chosen settings:", candidates[pick["indices"]])

plan = information(line, [2.0, 0.0], candidates, sigmas=0.05)
r, predicted = repeats_for({"gain": 0.002}, plan)
print("repeats of the 12-point sweep needed:", r)
print(f"predicted error bar on gain: {predicted['gain']:.5f}")
```

```
chosen settings: [5.         0.5        0.90909091 4.59090909]
repeats of the 12-point sweep needed: 27
predicted error bar on gain: 0.00197
```

`design` picks settings one at a time, each time the candidate that
adds the most information, and lists them in the order picked. For a
straight line the ends of the range are the most informative, so it
takes those first. `repeats_for` uses the rule that repeating a
whole design `r` times divides every error bar by `sqrt(r)`: here
0.01022 / 0.002 = 5.1, squared 26.1, rounded up to 27.

## 3. After measuring: fit the model

```python
import numpy as np
from labplan import Model, fit

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 12)

# Simulated measurements: true gain 2.0, offset 0.1, noise 0.05.
rng = np.random.default_rng(1)
y = 2.0 * x + 0.1 + 0.05 * rng.standard_normal(x.size)

res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=0.05)
for name in line.param_names:
    print(f"{name} = {res.values[name]:.4f} +/- {res.sigma[name]:.4f}")
print(f"chi2 = {res.chi2:.2f} for {res.chi2_dof} degrees of freedom")
```

```
gain = 2.0005 +/- 0.0102
offset = 0.1104 +/- 0.0316
chi2 = 4.10 for 10 degrees of freedom
```

The fitted error bars are the ones example 1 planned for the same
settings (0.0102 and 0.0316). `theta0` is the starting guess. If you
leave out `sigmas`, the error bars are estimated from the scatter of
the residuals (the differences between the readings and the fitted
predictions) instead, and `chi2` is `None`.

## 4. A design that cannot work is refused

```python
import numpy as np
from labplan import Model, information, fit

# Two parameters that only ever appear as their sum: no measurement
# can tell them apart.
bad = Model("sum only", lambda th, x: (th[0] + th[1]) * x[:, 0],
            param_names=("a", "b"),
            reference="illustrative degenerate model")
x = np.linspace(0.5, 5.0, 12)

plan = information(bad, [1.0, 2.0], x, sigmas=0.1)
print("identifiable:", plan["identifiable"], "| error bars:", plan["sigma"])
try:
    fit(bad, x, 3.0 * x, [1.0, 2.0], sigmas=0.1)
except ValueError as err:
    print("fit refused:", err)
```

```
identifiable: False | error bars: None
fit refused: these measurements cannot tell the parameters apart (singular or near-singular information matrix): some combination of parameters changes nothing the design can see. Measure settings that respond differently to each parameter -- `information` shows which designs work before you spend the instrument time
```

## 5. Keep a record of the fit

```python
import json
import numpy as np
from labplan import Model, fit, audit_record

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 12)
rng = np.random.default_rng(1)
y = 2.0 * x + 0.1 + 0.05 * rng.standard_normal(x.size)
res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=0.05)

rec = audit_record(res, operator="bench 2", note="illustrative run")
print(sorted(rec))
print(rec["data_sha256"][:16], "...")
print("survives JSON round trip:", json.loads(json.dumps(rec)) == rec)
```

```
['chi2', 'chi2_dof', 'condition_number', 'covariance', 'data_sha256', 'model', 'model_reference', 'model_units', 'n_points', 'note', 'operator', 'parameters', 'record', 'software', 'timestamp_utc']
dbf50525b0aff6ea ...
survives JSON round trip: True
```

The record is a plain dictionary: model name, reference and units
note (the model's `units`, empty here), each value with its error bar, the covariance, chi2, the number of points,
the condition number, the sha256 digest of the fitted data (settings,
readings and reading errors), the labplan and NumPy versions, a UTC
timestamp, the operator and a note. `report_text(rec)` turns it into
readable lines for a logbook. (The example prints only part of the
record because the timestamp changes on every run.)

## 6. A band that holds even if the model is wrong

```python
import numpy as np
from labplan import conformal_quantile, conformal_interval, coverage_exact

# Absolute errors |measured - predicted| on 39 held-out measurements
# (simulated here; in practice they come from your own data).
rng = np.random.default_rng(3)
scores = np.abs(0.1 * rng.standard_normal(39))

q = conformal_quantile(scores, alpha=0.1)          # aim: 90 % coverage
lo, hi = conformal_interval(np.array([4.2, 5.0]), q)
print(f"half-width q = {q:.4f}")
print("intervals:", np.round(lo, 4), "to", np.round(hi, 4))
print("exact coverage for n = 39:", coverage_exact(39, 0.1))

try:
    conformal_quantile(scores[:5], alpha=0.1)
except ValueError as err:
    print("refused:", err)
```

```
half-width q = 0.2041
intervals: [3.9959 4.7959] to [4.4041 5.2041]
exact coverage for n = 39: 0.9
refused: 5 calibration scores cannot certify level 0.9: the required rank 6 exceeds n. Collect at least 9 calibration measurements, or lower the confidence
```

`q` is the `k`-th smallest score, with `k = ceil((n + 1)(1 - alpha))`.
A new measurement that is exchangeable with the calibration
measurements then lands within `q` of its prediction with probability
at least `1 - alpha`, whatever the model and whatever the noise. For
scores without ties that probability is exactly
`k / (n + 1)`, which `coverage_exact` returns. The guarantee is an
average over many calibration sets and new points, not a promise for
each single setting.

## 7. Save and load measurements

```python
import os, tempfile
import numpy as np
from labplan import save_measurements_csv, load_measurements_csv

x = np.array([[0.5], [1.0], [1.5]])
y = np.array([1.1, 2.1, 3.1])
path = os.path.join(tempfile.mkdtemp(), "run.csv")
save_measurements_csv(path, x, y, sigmas=0.05)
print(open(path).read())
x2, y2, s2 = load_measurements_csv(path)
print(np.array_equal(x, x2), np.array_equal(y, y2), s2)
```

```
x1,y,sigma
0.5,1.1,0.05
1.0,2.1,0.05
1.5,3.1,0.05

True True [0.05 0.05 0.05]
```

Columns are the settings `x1, x2, ...`, the reading `y` and, if
given, the reading error `sigma`. Values are written in full
precision (`repr`), so they read back as the identical numbers.

## 8. Error bars of predictions and derived numbers

```python
import numpy as np
from labplan import Model, fit, propagate

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 12)
rng = np.random.default_rng(1)
y = 2.0 * x + 0.1 + 0.05 * rng.standard_normal(x.size)
res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=0.05)

# The predicted reading at settings 2.5 and 7.0 (7.0 is outside the
# measured range, so its error bar is larger).
pred = propagate(lambda th: line.predict(th, [2.5, 7.0]),
                 res.theta, res.cov)
print("predictions:", np.round(pred["value"], 4),
      "+/-", np.round(pred["sigma"], 4))

# The setting at which the sensor reads 5.0: x = (5.0 - offset) / gain.
x5 = propagate(lambda th: (5.0 - th[1]) / th[0], res.theta, res.cov)
print(f"setting for a reading of 5.0: {x5['value']:.4f} +/- {x5['sigma']:.4f}")
```

```
predictions: [ 5.1116 14.114 ] +/- [0.0147 0.0458]
setting for a reading of 5.0: 2.4442 +/- 0.0074
```

`propagate(func, theta, cov)` takes any function of the parameters
and returns its value, error bar and covariance, using the
parameter covariance (and so the correlation between gain and
offset, which a simple "add the error bars" rule would miss). The
predictions are straight-line functions of the parameters, so their
error bars are exact; the setting `(5.0 - offset) / gain` is not, so
its error bar is the usual first-order approximation. Pass
`information(...)["cov"]` instead of `res.cov` to get the planned
error bar of a derived number before measuring.

## 9. Better picks by swapping, and repeats of a chosen design

```python
import numpy as np
from labplan import Model, design, repeats_for

decay = Model("decay with background",
              lambda th, x: th[0] * np.exp(-x[:, 0] / th[1]) + th[2],
              param_names=("amplitude", "tau", "background"),
              reference="illustrative exponential decay with background")
guess = [1.0, 1.0, 0.2]
candidates = np.linspace(0.0, 3.0, 31)       # 0.0, 0.1, ..., 3.0

greedy = design(decay, guess, candidates, n_pick=3, sigmas=0.01)
swapped = design(decay, guess, candidates, n_pick=3, sigmas=0.01,
                 exchange=True)
for name, out in (("greedy", greedy), ("exchange", swapped)):
    print(f"{name:8s} settings {np.sort(candidates[out['indices']])}"
          f"  error bar on tau {out['sigma']['tau']:.4f}")

r, predicted = repeats_for({"tau": 0.01}, swapped)
print("repeats of the 3-point exchange design for tau +/- 0.01:", r)
```

```
greedy   settings [0.  1.1 3. ]  error bar on tau 0.0481
exchange settings [0.  0.8 3. ]  error bar on tau 0.0451
repeats of the 3-point exchange design for tau +/- 0.01: 21
```

The greedy picks are made one at a time and never revisited.
`exchange=True` then tries replacing each chosen setting by each
unused one and keeps the best swap, until no swap increases the
information determinant. Here it moves the middle setting from 1.1
to 0.8; for this example, checking all 4495 possible triples one
by one finds the same best triple (a test asserts this). The output of `design` can be
passed straight to `repeats_for`.

## 10. Exact slopes, and a parameter that starts at zero

```python
import numpy as np
from labplan import Model, information

# A Gaussian pulse, with times written in seconds: center t0, width w.
def pulse(th, x):
    return th[0] * np.exp(-0.5 * ((x[:, 0] - th[1]) / th[2]) ** 2)

def pulse_slopes(th, x):              # d(pulse)/d(A, t0, w), by hand
    u = (x[:, 0] - th[1]) / th[2]
    e = np.exp(-0.5 * u ** 2)
    return np.column_stack([e, th[0] * e * u / th[2],
                            th[0] * e * u ** 2 / th[2]])

numeric = Model("pulse", pulse, ("A", "t0", "w"),
                reference="illustrative Gaussian pulse")
exact = Model("pulse", pulse, ("A", "t0", "w"),
              reference="illustrative Gaussian pulse", jac=pulse_slopes)

t = np.linspace(-3e-9, 3e-9, 25)        # 25 samples from -3 ns to 3 ns
guess = [1.0, 0.0, 1e-9]                # center exactly zero, width 1 ns
diff = np.abs(exact.jacobian(guess, t) - numeric.numeric_jacobian(guess, t))
print("largest slope difference / largest slope:",
      f"{diff.max() / np.abs(exact.jacobian(guess, t)).max():.1e}")
for m in (numeric, exact):
    s = information(m, guess, t, sigmas=0.01)["sigma"]["t0"]
    print(f"planned error bar on t0 ({'exact' if m.jac else 'numeric'} slopes): {s:.6e} s")
```

```
largest slope difference / largest slope: 3.1e-07
planned error bar on t0 (numeric slopes): 5.311778e-12 s
planned error bar on t0 (exact slopes): 5.311777e-12 s
```

`jac=` gives the model exact slopes, which `information`, `design`
and `fit` then use; `numeric_jacobian` always computes the numerical
ones, so you can compare the two once, as here, to catch a mistake
in the hand-written slopes. The numerical slopes are also good here,
although the center `t0` is exactly zero and there is no natural
step size for it (see "Corrections" below: version 0.1.1 printed
6.686976e-12 s, 26 % too large, for the numeric line).

## 11. Are the readings consistent with the model?

```python
import numpy as np
from labplan import Model, fit, goodness_of_fit

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 12)
rng = np.random.default_rng(1)
y = 2.0 * x + 0.1 + 0.05 * rng.standard_normal(x.size)   # true error 0.05

for stated in (0.05, 0.02):            # the second is understated
    res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=stated)
    g = goodness_of_fit(res)
    print(f"sigmas={stated}: chi2 = {g['chi2']:.2f} for {g['dof']} "
          f"degrees of freedom, p = {g['p_value']:.3g}, "
          f"Birge ratio = {g['birge_ratio']:.2f}")

# A curved response fitted with a straight line, with the right errors:
y_curved = 2.0 * x + 0.1 + 0.05 * x ** 2 + 0.05 * rng.standard_normal(x.size)
g = goodness_of_fit(fit(line, x, y_curved, [1.0, 0.0], sigmas=0.05))
print(f"curved data: chi2 = {g['chi2']:.1f}, p = {g['p_value']:.2g}")
```

```
sigmas=0.05: chi2 = 4.10 for 10 degrees of freedom, p = 0.943, Birge ratio = 0.64
sigmas=0.02: chi2 = 25.62 for 10 degrees of freedom, p = 0.00429, Birge ratio = 1.60
curved data: chi2 = 49.0, p = 4e-07
```

`goodness_of_fit` needs a fit made with `sigmas`. Its `p_value` is
the probability of a chi2 at least this large if the model and the
stated errors are both right. With the true reading error (0.05) the
fit is unremarkable. With an error stated 2.5 times too small, chi2 is
6.25 times larger and p falls to 0.4 %. A straight line fitted to
readings that bend gives p = 4e-07 although the errors are right. The
test cannot say which of the two is wrong, only that something is.
`p_value_low` (also returned) is the opposite tail: a tiny value
means the readings agree better than their errors allow, so the
errors are probably overstated. The Birge ratio `sqrt(chi2 / dof)` is
the factor by which the stated errors would have to change for chi2
to equal its degrees of freedom. You can also call
`goodness_of_fit(chi2=..., dof=...)` with numbers from any other fit.

## 12. Read an instrument's exported table

```python
import os, tempfile
from labplan import Model, fit, load_columns

# A sweep as an instrument might export it (illustrative numbers):
# a comment line, a header, semicolons, decimal commas, extra columns.
export = """# leakage sweep, bench 2
Time (s);Bias (V);Current (A);Current error (A);Status
0;0,5;1,04E-12;5E-14;OK
2;1,0;2,01E-12;5E-14;OK
4;1,5;3,05E-12;5E-14;OK
6;2,0;3,98E-12;5E-14;OK
8;2,5;5,02E-12;5E-14;OK
"""
path = os.path.join(tempfile.mkdtemp(), "sweep.csv")
with open(path, "w") as fh:
    fh.write(export)

x, y, s = load_columns(path, x="Bias (V)", y="Current (A)",
                       sigma="Current error (A)", decimal=",")
print("bias:", x[:, 0], " current:", y)

leak = Model("leakage", lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("G", "I0"),
             reference="illustrative ohmic leakage with an offset current",
             units={"G": "S", "I0": "A"})
res = fit(leak, x, y, theta0=[0.0, 0.0], sigmas=s)
print(f"G = {res.values['G']:.4e} +/- {res.sigma['G']:.1e} S")

# A cell the instrument marked as overload is refused, not skipped:
with open(path, "a") as fh:
    fh.write("10;3,0;OVLD;5E-14;OVERLOAD\n")
try:
    load_columns(path, x="Bias (V)", y="Current (A)", decimal=",")
except ValueError as err:
    print("refused:", err)
```

```
bias: [0.5 1.  1.5 2.  2.5]  current: [1.04e-12 2.01e-12 3.05e-12 3.98e-12 5.02e-12]
G = 1.9860e-12 +/- 3.2e-14 S
refused: line 8, column 'Current (A)': 'OVLD' is not a number
```

`load_columns` reads the columns you name from a delimited text file
with a header row: comma, tab, semicolon or space separated (found
from the header, or given with `delimiter=`), with `.` or `,` as the
decimal mark. Comment lines (starting with `#`) and blank lines are
skipped, and `skip_rows=` skips a preamble that is not marked as
comment. Other columns may hold anything and are not read. Every
value it returns was read as a finite number from the cell you named.
An empty cell, text such as `OVLD`, `nan` or `inf`, or a row with
the wrong number of fields stops it with the line number, because
skipping such rows silently would change the data you fit. The
result `(x, y, sigmas)` goes straight into `fit`.

## 13. Read the calibration backwards: which setting gave this reading?

```python
import numpy as np
from labplan import Model, fit, inverse_predict

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 12)
rng = np.random.default_rng(1)
y = 2.0 * x + 0.1 + 0.05 * rng.standard_normal(x.size)
res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=0.05)

# An unknown gives the reading 5.0 (error bar 0.05): which setting?
out = inverse_predict(line, res, reading=5.0, bracket=(0.5, 5.0),
                      reading_sigma=0.05)
print(f"setting = {out['value']:.4f} +/- {out['sigma']:.4f}")
print(f"  from the reading: {out['sigma_from_reading']:.4f}, "
      f"from the calibration: {out['sigma_from_parameters']:.4f}")

# A reading the calibrated range does not reach is refused:
try:
    inverse_predict(line, res, reading=12.0, bracket=(0.5, 5.0))
except ValueError as err:
    print("refused:", err)
```

```
setting = 2.4442 +/- 0.0261
  from the reading: 0.0250, from the calibration: 0.0074
refused: the model does not reach the reading 12 for settings between 0.5 and 5 (there it runs from 1.11061 to 10.1129); widen the bracket, or check the reading
```

`inverse_predict` (new in 0.4.0) solves `f(theta, x0) = reading` for
`x0` inside the `bracket` you give, normally the calibrated range. The
error bar is first order: `u(x0)^2 = (u(y0)^2 + a^T C a) / s^2`, with
`s` the slope of the curve at `x0` and `a` the slopes with respect to
the parameters. For a straight line this is the propagation-of-error
formula of the NIST/SEMATECH e-Handbook of Statistical Methods,
section 2.3.6.7.3. The two parts show what limits the result: here the
reading (0.0250) far more than the calibration (0.0074), so repeating
the reading of the unknown would help, and recalibrating would not.
The value is the setting example 8 found with `propagate`; the error
bar is larger because it now includes the reading's own error. Pass
an array of readings to get the covariance of several unknowns (they
share the calibration, so their errors are correlated), or
`theta=` and `cov=` from `information` to plan before calibrating. A
reading that the model reaches twice in the bracket (a peak), a curve
that is flat there, and a curve that bends so much within one error
bar that the first-order error bar is unreliable are refused.

## 14. Do the residuals wander? The runs test

```python
import numpy as np
from labplan import Model, fit, goodness_of_fit, runs_test

line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")
x = np.linspace(0.5, 5.0, 24)
rng = np.random.default_rng(2)
# Readings that bend a little, with errors stated 3 times too large:
y = 2.0 * x + 0.1 + 0.05 * x ** 2 + 0.05 * rng.standard_normal(x.size)
res = fit(line, x, y, theta0=[1.0, 0.0], sigmas=0.15)
print(f"chi2 test: p = {goodness_of_fit(res)['p_value']:.3f}")

r = runs_test(y - line.predict(res.theta, x), order=x)
print(f"signs: {r['n_positive']} +, {r['n_negative']} -, "
      f"{r['runs']} runs (expected {r['expected_runs']:.2f} "
      f"+/- {r['sigma_runs']:.2f}), p = {r['p_value']:.4f}")
```

```
chi2 test: p = 0.994
signs: 9 +, 15 -, 5 runs (expected 12.25 +/- 2.24), p = 0.0010
```

The readings bend a little, and their stated errors are 3 times too
large, so chi2 is small and its test sees nothing wrong (p = 0.994).
The residuals of the straight line, ordered by `x`, tell another
story: positive at both ends and negative in the middle, they form
only 5 runs where about 12 are expected. `runs_test` (new in 0.4.0)
gives the probability of so few runs if the signs were in random order
(the runs test of A. Wald and J. Wolfowitz, Ann. Math. Statist. 11,
147 (1940)), computed exactly. `p_value_high` is the opposite tail
(signs that alternate too often). For residuals of a fit the signs are
not exactly independent; in the tests this made the test more
cautious, not less: on 4000 seeded correct straight-line fits each
with 12 and with 30 readings it raised a false alarm at the 5 % level
in 0.7 % and 2.8 % of them (3.6 % for 30 independent random signs,
where the exact test, whose runs come in whole numbers, stays at or
below 5 %).

## 15. Settings with error bars too: fit both coordinates

```python
import numpy as np
from labplan import Model, fit, fit_xy, goodness_of_fit

# Pearson's data with York's weights (1 / error bar squared), as
# tabulated by C. A. Cantrell, Atmos. Chem. Phys. 8, 5477 (2008).
x = np.array([0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4])
y = np.array([5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5])
wx = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1.0])
wy = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500.0])

line = Model("line", lambda th, x: th[0] + th[1] * x[:, 0],
             param_names=("intercept", "slope"),
             reference="straight line; Pearson-York test data")
res = fit_xy(line, x, y, theta0=[5.0, -0.5], sigmas=1 / np.sqrt(wy),
             x_sigmas=1 / np.sqrt(wx))
for name in line.param_names:
    print(f"{name} = {res.values[name]:.5f} +/- {res.sigma[name]:.5f}")
g = goodness_of_fit(res)
print(f"chi2 = {g['chi2']:.2f} for {g['dof']} degrees of freedom, "
      f"p = {g['p_value']:.3f}")

# The same data with x taken as exact:
naive = fit(line, x, y, theta0=[5.0, -0.5], sigmas=1 / np.sqrt(wy))
print(f"x taken as exact: slope = {naive.values['slope']:.5f}")
```

```
intercept = 5.47991 +/- 0.29497
slope = -0.48053 +/- 0.05799
chi2 = 11.87 for 8 degrees of freedom, p = 0.157
x taken as exact: slope = -0.61081
```

`fit_xy` (new in 0.5.0) fits the model and, at the same time, the true
settings, each allowed to move within its error bar `x_sigmas`. This is
a classic test case: the slope and intercept are the values Cantrell's
review lists in its "Williamson-York" row (-0.48053 and
5.4799), and the error bars and chi2 are those of York's formulas
(the tests repeat York's iteration step by step). Taking `x` as exact
gives a slope of -0.61081 (also in Cantrell's table), far outside the
error bar. The result goes into `goodness_of_fit`, `propagate`,
`inverse_predict` and `audit_record` like any fit; `res.x_adjusted`
holds the fitted true settings. A setting whose error bar is 0 is
taken as exact.

## 16. Share the measurements, and rate any design

```python
import numpy as np
from labplan import (Model, design, design_efficiency, design_weights,
                     repeats_for)

decay = Model("decay with background",
              lambda th, x: th[0] * np.exp(-x[:, 0] / th[1]) + th[2],
              param_names=("amplitude", "tau", "background"),
              reference="illustrative exponential decay with background")
guess = [1.0, 1.0, 0.2]
candidates = np.linspace(0.0, 3.0, 31)       # 0.0, 0.1, ..., 3.0

def between(low, high):          # rounds each bound outward, never inward
    return (f"{np.floor(low * 1e5) / 1e5:.5f} to "
            f"{np.ceil(high * 1e5) / 1e5:.5f}")

best = design_weights(decay, guess, candidates, sigmas=0.01, n_total=12)
used = best["weights"] > 0.001
print("best shares:", np.round(best["weights"][used], 3),
      "at", candidates[used])
c = best["counts"]
print("12 measurements:", c[c > 0], "at", candidates[c > 0],
      "| D-efficiency",
      between(best["counts_efficiency_low"], best["counts_efficiency_high"]))

for exchange in (False, True):
    pick = design(decay, guess, candidates, n_pick=3, sigmas=0.01,
                  exchange=exchange)
    counts = np.bincount(pick["indices"], minlength=candidates.size)
    eff = design_efficiency(decay, guess, candidates, counts, sigmas=0.01)
    print(f"design(exchange={exchange}):".ljust(23),
          candidates[counts > 0], "| D-efficiency",
          between(eff["efficiency_low"], eff["efficiency_high"]))

r, predicted = repeats_for({"tau": 0.01}, best)
print("measurements in all for tau +/- 0.01:", r)
```

```
best shares: [0.333 0.248 0.085 0.333] at [0.  0.8 0.9 3. ]
12 measurements: [4 3 1 4] at [0.  0.8 0.9 3. ] | D-efficiency 0.99999 to 1.00000
design(exchange=False): [0.  1.1 3. ] | D-efficiency 0.97134 to 0.97135
design(exchange=True):  [0.  0.8 3. ] | D-efficiency 0.99991 to 0.99992
measurements in all for tau +/- 0.01: 62
```

`design_weights` (new in 0.6.0) finds the best share of the
measurements for each candidate setting, repeats allowed. For this
decay the best design spends a third of the measurements at 0, a
third at 3 and a third near 0.843: with settings 0, t and 3 the
determinant is largest at t = 1 - 3 e^-3 / (1 - e^-3) = 0.8428 (a test
works this out and checks it). On a grid in steps of 0.1 that third is
shared by 0.8 and 0.9. `n_total=12` turns the shares into whole
numbers of measurements.

`design_efficiency` rates any design against the best shares on the
same candidates, with proven lower and upper bounds. The three
settings that `design` picks one at a time (example 9) reach 0.97134,
so they need about 1.03 times as many measurements as the best design
for the same determinant; after the swaps, 0.99991. The lower bound
needs no search: for any design, the largest variance of the
predicted reading over the candidates (in units of its error, times
the number of measurements) is at least the number of parameters `p`,
equals `p` only for a best design, and `p` divided by it is a lower
bound on the D-efficiency. The output of `design_weights` goes into
`repeats_for` like a plan, and `r` is then the number of measurements
in all: 62 here, against 3 x 21 = 63 for the repeated three-point
design of example 9.

## 17. Errors of settings and readings that move together

```python
import numpy as np
from labplan import Model, fit_xy, goodness_of_fit

# Pearson's data with York's weights, as in example 15, now with the
# error of each setting correlated with the error of its reading
# (correlation 0.5 for every point; illustrative).
x = np.array([0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4])
y = np.array([5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5])
wx = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1.0])
wy = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500.0])

line = Model("line", lambda th, x: th[0] + th[1] * x[:, 0],
             param_names=("intercept", "slope"),
             reference="straight line; Pearson-York test data")
for r in (0.0, 0.5):
    res = fit_xy(line, x, y, theta0=[5.0, -0.5], sigmas=1 / np.sqrt(wy),
                 x_sigmas=1 / np.sqrt(wx), xy_correlation=r)
    g = goodness_of_fit(res)
    print(f"r = {r}: slope = {res.values['slope']:.5f} "
          f"+/- {res.sigma['slope']:.5f}, intercept = "
          f"{res.values['intercept']:.5f}, chi2 = {g['chi2']:.2f}")
```

```
r = 0.0: slope = -0.48053 +/- 0.05799, intercept = 5.47991, chi2 = 11.87
r = 0.5: slope = -0.49288 +/- 0.06297, intercept = 5.53437, chi2 = 9.57
```

`xy_correlation` (new in 0.7.0) is the correlation between the error
of each setting and the error of its reading. It arises, for example,
when both coordinates are computed from one shared measured number,
such as two signals divided by the same reference signal. It is one
number for all measurements, one per measurement, or one per setting
column and measurement; 0 (the default) gives the fit of example 15
exactly. For a straight line the result is York's line with his
correlation `r_i`: the tests run York's iteration with correlation
(D. York et al., Am. J. Phys. 72, 367 (2004), in the form listed by
C. M. Wehr and S. R. Saleska, Biogeosciences 14, 17 (2017), Appendix
A) on these data and agree with the line above to 3e-11 of an error
bar. Inside, the fit subtracts `c x` from each reading, with
`c = r sigma_y / sigma_x`; that removes the correlation exactly
(the error of `y - c x` is independent of the error of `x`), so the
fit is otherwise the one of example 15.

## 18. Error bars without the straight-line approximation

```python
import numpy as np
from labplan import propagate, propagate_mc

# An amplifier gain measured as 20 dB +/- 3 dB (illustrative numbers),
# and the same gain as a plain voltage ratio, 10^(g / 20).
ratio = lambda th: 10 ** (th[0] / 20)

first = propagate(ratio, [20.0], [[3.0 ** 2]])
mc = propagate_mc(ratio, [20.0], [[3.0 ** 2]])
print(f"first order: {first['value']:.2f} +/- {first['sigma']:.2f}")
print(f"Monte Carlo: {mc['value']:.2f} +/- {mc['sigma']:.2f}, "
      f"95 % interval {mc['low']:.2f} to {mc['high']:.2f}")
print(f"({mc['n_draws']} draws, seed {mc['seed']})")
```

```
first order: 10.00 +/- 3.45
Monte Carlo: 10.61 +/- 3.78, 95 % interval 5.08 to 19.68
(100000 draws, seed 0)
```

`propagate_mc` (new in 0.7.0) takes the same `func`, `theta` and
`cov` as `propagate`, draws 100000 parameter sets (by default) from
the Gaussian distribution with that mean and covariance, and reports
the mean, the standard deviation and the interval that holds the
computed number with 95 % probability, 2.5 % on each side (the Monte
Carlo method of JCGM 101:2008, the first supplement to the GUM). The
ratio here is a lognormal quantity, so the exact answers are known:
mean 10.61, standard deviation 3.78 and interval 5.08 to 19.68. The
first-order error bar of `propagate`, 3.45, is 8.6 % too small and
says nothing about the lopsided interval. The value has a random
error of about `sigma / sqrt(n_draws)` (0.012 here). `seed=0` (the
default) makes the result repeatable; `seed=None` draws fresh random
numbers.

## 19. Will the measurement tell two models apart?

```python
import numpy as np
from labplan import Model, rejection_chance

# Two predictions for five readings of a detuning scan (Mahim et al.,
# 2026, Supplement S14, device B at 2.49 fs): the logarithm of the
# timing noise with and without the Raman part. Only the ratio between
# the models matters; the vacuum-only shape below is illustrative.
ratio = np.array([2.86, 3.59, 4.57, 5.80, 7.09])    # full / vacuum-only
vac = np.log([1.0, 1.25, 1.55, 1.95, 2.4])
ref = "Mahim et al. 2026, Supplement S14"
pick = lambda x: x[:, 0].astype(int)
full = Model("with Raman noise",
             lambda th, x: vac[pick(x)] + np.log(ratio)[pick(x)] + th[0],
             ("log scale",), ref)
vacuum = Model("vacuum only", lambda th, x: vac[pick(x)] + th[0],
               ("log scale",), ref)
x = np.arange(5.0)

for err in (0.10, 0.20):
    r = rejection_chance(full, [0.0], vacuum, [0.0], x, err)
    print(f"error {err:.0%}: chance {r['chance']:.4f}, "
          f"lambda {r['noncentrality']:.1f}, "
          f"largest error for a 90 % chance "
          f"{err * r['error_factor_for_target']:.1%}")
r = rejection_chance(full, [0.0], vacuum, [0.0], x, 0.20,
                     simulations=2000, seed=2)
print(f"check by simulation: {r['simulated']:.3f} +/- "
      f"{r['simulated_error']:.3f}")
```

```
error 10%: chance 1.0000, lambda 52.7, largest error for a 90 % chance 15.9%
error 20%: chance 0.6572, lambda 13.2, largest error for a 90 % chance 15.9%
check by simulation: 0.657 +/- 0.011
```

`rejection_chance` (new in 0.8.0) answers a planning question that
error bars alone do not: if the first model is true, how likely is it
that fitting the second one and testing it with `goodness_of_fit`
gives a p-value below 0.01? It fits the second model to the noise-free
readings of the first; the chi-squared of that fit (`lambda`) says how
far apart the models are in units of the reading errors. With
independent Gaussian errors the chi-squared of a real fit then follows
the noncentral chi-squared distribution, which gives the chance
exactly when the fitted model is a straight line in its parameters (as
here, where each model has one free overall scale) and approximately
otherwise; `simulations` checks it by fitting simulated data sets. The
numbers are those of Section S14 of the paper named in the code: with
10 % error per reading the wrong model is rejected essentially always,
with 20 % only two times in three, and errors of 15.9 % would give
90 %. Since `lambda` grows as one over the error squared, averaging
four repeats of every reading halves the errors and multiplies it by
four.

## 20. Several curves, one law: shared and own parameters

```python
import numpy as np
from labplan import fit_groups

# Four sheet-resistance curves (simulated: ln R with 1 % errors) that
# follow one scaling law, ln R = ln Rc + A_i T^(-1/znu): Rc and znu are
# shared, each curve has its own amplitude A_i. True values: Rc = 17.2,
# znu = 1.52, A = 2.0, 0.8, -0.5, -1.2.
rng = np.random.default_rng(7)
curves = []
for a in (2.0, 0.8, -0.5, -1.2):
    T = np.linspace(20, 70, 11)
    lnR = np.log(17.2) + a * T ** (-1 / 1.52) + 0.01 * rng.standard_normal(11)
    curves.append((T, lnR))

def law(shared, own, T):
    return shared[0] + own[0] * T[:, 0] ** (-1.0 / shared[1])

r = fit_groups(law, curves, [np.log(15.0), 1.4], [0.0],
               shared_names=["lnRc", "znu"], group_names=["A"],
               reference="2D metal-insulator scaling (Kravchenko 1995)",
               sigmas=[0.01] * 4)
print(f"Rc = {np.exp(r.shared['lnRc']):.2f}, znu = {r.shared['znu']:.3f} "
      f"+/- {r.shared_sigma['znu']:.3f}")
print("A =", ", ".join(f"{o['A']:+.3f}" for o in r.own))
for item in r.leave_one_out():
    print(f"without curve {item['left_out']}: znu = "
          f"{item['shared']['znu']:.3f} (moved {item['shift']['znu']:+.2f} sigma)")
```

```
Rc = 17.05, znu = 1.504 +/- 0.075
A = +2.127, +0.861, -0.484, -1.148
without curve 0: znu = 1.347 (moved -2.09 sigma)
without curve 1: znu = 1.533 (moved +0.38 sigma)
without curve 2: znu = 1.503 (moved -0.02 sigma)
without curve 3: znu = 1.563 (moved +0.78 sigma)
```

`fit_groups` (new in 0.9.0) fits all four curves at once. `law` is
written for one curve, with the shared parameters and that curve's own
ones; labplan builds the combined model, with a column that says which
curve each reading came from, and fits it with `fit`, so the error bars
include the correlation between the shared exponent and the amplitudes.
`leave_one_out` refits without each curve in turn. Here curve 0, the
one that bends most, carries most of the information on `znu`: without
it the exponent moves by two of its error bars and its error grows,
which is worth knowing before quoting the exponent. The values come
back within their error bars of the truth.

## 21. Readings whose errors move together

```python
import numpy as np
from labplan import Model, fit

# A sensor reading drifts slowly: every reading shares part of one wandering
# baseline (0.02 with a 1 s memory) on top of 0.01 of independent noise.
# Simulated readings of y = a + b t; true a = 1, b = 2.
rng = np.random.default_rng(1)
t = np.linspace(0.0, 3.0, 20)
C = 0.01**2 * np.eye(20) + 0.02**2 * np.exp(-np.abs(t[:, None] - t[None, :]) / 1.0)
y = 1.0 + 2.0 * t + np.linalg.cholesky(C) @ rng.standard_normal(20)

line = Model("line", lambda th, x: th[0] + th[1] * x[:, 0], ("a", "b"),
             "straight line y = a + b t")
r = fit(line, t, y, [0.0, 0.0], reading_cov=C)
naive = fit(line, t, y, [0.0, 0.0], sigmas=np.sqrt(np.diag(C)))
print(f"with the covariance:  b = {r.values['b']:.4f} +/- {r.sigma['b']:.4f}, "
      f"chi2 = {r.chi2:.1f} for {r.chi2_dof}")
print(f"as if independent:    b = {naive.values['b']:.4f} +/- {naive.sigma['b']:.4f}, "
      f"chi2 = {naive.chi2:.1f} for {naive.chi2_dof}")
```

```
with the covariance:  b = 1.9933 +/- 0.0096, chi2 = 6.1 for 18
as if independent:    b = 1.9940 +/- 0.0055, chi2 = 2.4 for 18
```

A drifting baseline makes neighboring readings err together. With the
covariance of the reading errors (`reading_cov`, new in 0.11.0) the fit
weighs the readings by generalized least squares and its error bar on
the slope is 0.0096. Treating the same readings as independent with the
same individual error bars gives an error bar of 0.0055: almost half,
and wrong, because a shared drift is not averaged away by more
readings. `information(..., reading_cov=C)` gives the same answer
before measuring.

## 22. A bound, and readings with glitches

```python
import numpy as np
from labplan import Model, fit

# A decay with an offset that cannot be negative, and three readings
# spoiled by glitches of 12 to 20 error bars. Simulated; true A = 2,
# k = 1.3, c = 0.5.
rng = np.random.default_rng(3)
t = np.linspace(0.0, 3.0, 25)
clean = 2 * np.exp(-1.3 * t) + 0.5 + rng.normal(0, 0.05, 25)
y = clean.copy()
y[[3, 10, 17]] += [0.8, -0.6, 1.0]
decay = Model("decay", lambda th, x: th[0] * np.exp(-th[1] * x[:, 0]) + th[2],
              ("A", "k", "c"), "exponential decay with an offset")
for label, data, loss in (("no glitches, least squares", clean, "linear"),
                          ("glitches, least squares   ", y, "linear"),
                          ("glitches, huber           ", y, "huber")):
    r = fit(decay, t, data, [1.0, 1.0, 0.1], sigmas=0.05, loss=loss,
            f_scale=1.345, bounds={"c": (0.0, np.inf)})
    print(label + ": " + ", ".join(f"{n} = {r.values[n]:.3f} +/- {r.sigma[n]:.3f}"
                                   for n in ("A", "k", "c")))
```

```
no glitches, least squares: A = 1.988 +/- 0.037, k = 1.380 +/- 0.065, c = 0.527 +/- 0.023
glitches, least squares   : A = 2.064 +/- 0.037, k = 1.474 +/- 0.065, c = 0.584 +/- 0.021
glitches, huber           : A = 2.041 +/- 0.047, k = 1.456 +/- 0.072, c = 0.538 +/- 0.020
```

The offset is bounded below by zero (`bounds`), and three readings
carry glitches. Least squares lets them pull the offset up by nearly
three of its error bars; Huber's loss (`loss="huber"`, with the usual
`f_scale = 1.345` in units of the error bar) caps the pull of each
reading and brings the offset back near its glitch-free value, while
the decay rate improves only a little (1.456 against 1.474, and 1.380
without the glitches). A robust loss bounds the harm an
outlier can do; it does not remove it, so look at the residuals too.
The error bars of a robust fit are the sandwich estimate of
M-estimation (new in 0.11.0).

## 23. An honest interval when the model bends

```python
import numpy as np
from labplan import Model, fit, profile_interval

# A saturating rise A (1 - exp(-x / tau)) measured only at its start
# (simulated readings with 2e-5 errors; true A = 1, tau = 5).
x = np.linspace(0.01, 0.05, 5)
y = 1 - np.exp(-x / 5) + np.array([1, -1, 0.5, -0.5, 1]) * 4e-6
rise = Model("rise", lambda th, x: th[0] * (1 - np.exp(-x[:, 0] / th[1])),
             ("A", "tau"), "saturating rise A (1 - exp(-x / tau))")
r = fit(rise, x, y, [1.0, 5.0], sigmas=2e-5)
p = profile_interval(rise, x, y, r, "tau", sigmas=2e-5, max_sigmas=50)
print(f"tau = {r.values['tau']:.2f} +/- {r.sigma['tau']:.2f} "
      f"(straight line: {p['straight_low']:.2f} to {p['straight_high']:.2f})")
print(f"profile: {p['low']:.2f} to {p['high']}  ({p['n_fits']} fits)")
```

```
tau = 5.84 +/- 8.95 (straight line: -3.12 to 14.79)
profile: 2.30 to None  (28 fits)
```

The readings fix the initial slope A / tau well but say little about
when the rise levels off. The straight-line error bar, 5.84 -+ 8.95,
even allows negative time constants. The profile interval
(`profile_interval`, new in 0.11.0) holds tau at trial values and
refits A each time: tau above 2.30 stays within one standard deviation
of the best fit however large it gets, so the upper side is open
(`None`), which is the true statement about these data.

## 24. What "best" means: four design criteria

```python
import numpy as np
from labplan import Model, design_weights

# Where to measure a quadratic on [-1, 1], judged four ways.
x = np.linspace(-1, 1, 201)
quad = Model("quadratic", lambda th, x: th[0] + th[1] * x[:, 0] + th[2] * x[:, 0] ** 2,
             ("a", "b", "c"), "quadratic response")
for crit, kw in (("D", {}), ("A", {}), ("I", {}), ("c", {"c": [0, 1, 0]})):
    r = design_weights(quad, [1, 1, 1], x, criterion=crit, n_total=8, **kw)
    used = np.flatnonzero(r["weights"] > 1e-3)
    share = ", ".join(f"{x[i]:+.0f}: {r['weights'][i]:.3f}" for i in used)
    print(f"{crit}: {share}  counts {r['counts'][used].tolist()}  "
          f"efficiency >= {r['efficiency_bound']:.6f}")
```

```
D: -1: 0.333, +0: 0.333, +1: 0.333  counts [3, 2, 3]  efficiency >= 1.000000
A: -1: 0.250, +0: 0.500, +1: 0.250  counts [2, 4, 2]  efficiency >= 1.000000
I: -1: 0.251, +0: 0.498, +1: 0.251  counts [2, 4, 2]  efficiency >= 1.000000
c: -1: 0.500, +1: 0.500  counts [4, 4]  efficiency >= 1.000000
```

The best settings depend on the question (new in 0.11.0 for all but
D). D makes the joint uncertainty of all three coefficients smallest
(thirds on -1, 0, 1); A the sum of their variances (1/4, 1/2, 1/4, as
the closed form 2 / (m (1 - m)) says); I the average variance of the
predicted reading over the range; c the variance of one coefficient,
here the slope b, for which the middle setting is useless. Each comes
with a proven lower bound on its efficiency.
