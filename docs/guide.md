# Words, units and conventions

## A short guide to the words used here

- **Model**: your prediction function `f(theta, x)`. It takes the
  **parameters** `theta` (the unknown numbers, such as a gain and an
  offset) and the **settings** `x` (what you set on the instrument,
  one row per measurement), and returns the predicted **readings**.
- **Error bar**: the one-standard-deviation ("1-sigma")
  uncertainty of a number. `sigmas` are the error bars of the
  individual readings; `sigma` in results are the error bars of the
  fitted parameters.
- **Design**: the list of settings you plan to measure at.
- **Information matrix**: a table that measures how strongly the
  readings of a design respond to each parameter, weighted by the
  reading error bars. In formula form it is `J^T W J`, where `J` holds
  the slopes of each prediction with respect to each parameter and
  `W = diag(1/sigma^2)`. Its inverse is the **covariance** of the
  parameters: the diagonal holds the squared error bars, the rest says
  how the parameter errors move together. The planner and the fit use
  this same formula, which is why the planned error bars and the
  fitted ones agree when the model describes the data (see the
  checks below).
- **Slopes (Jacobian)**: how much each prediction changes per unit
  change of each parameter. `labplan` computes them numerically by
  default, or uses exact ones you supply.
- **Propagation of uncertainty**: turning the error bars (and
  covariance) of the parameters into the error bar of something
  computed from them, to first order: exact when that quantity is a
  straight-line function of the parameters, approximate otherwise.
- **Identifiable**: the design can tell the parameters apart. It
  cannot when some combination of parameters changes nothing the
  design can see (for example, two parameters that only ever appear
  added together).
- **Condition number**: how close the information matrix is to
  "cannot tell apart"; large means barely identifiable. `labplan`
  computes it after rescaling the matrix so that the units of the
  parameters do not matter, and treats a design as not identifiable
  above 1e10.
- **D-optimal design**: choosing the settings that make the
  determinant of the information matrix largest, which shrinks the
  joint uncertainty of all parameters.
- **Weights**: the share of all measurements spent at each
  candidate setting (0.25 means a quarter of them). A design with
  repeats is a set of weights.
- **D-efficiency**: how good a design is next to the best weights
  on the same candidates, as a number from 0 to 1. A design with
  D-efficiency 0.9 needs 1/0.9 = 1.11 times as many measurements as
  the best one to make the determinant of the information matrix as
  large.
- **Chi-squared (chi2)**: the sum over all readings of
  ((reading - prediction) / sigma) squared. Divided by the **degrees
  of freedom** (number of readings
  minus number of parameters) it should be near 1 when the model and
  the stated reading errors agree.
- **p-value**: here, the probability that chi2 would come out at
  least as large as it did if the model and the stated reading errors
  were right. A very small p-value means one of them is wrong.
- **Residuals and runs**: the residuals are the differences
  `reading - prediction`. Ordered by the setting, a **run** is a block
  of residuals with the same sign. A model that misses a bend or a
  drift leaves long runs, so too few runs is a warning sign.
- **Inverse prediction**: reading a calibration curve backwards. A
  new reading `y0` is turned into the setting `x0` at which the model
  predicts `y0`; its error bar counts both the error of the new
  reading and the uncertainty of the calibration.
- **Errors in both coordinates** ("errors in variables"): the
  settings are not known exactly either, for example because they
  are the readings of a reference instrument. The fit then also
  estimates the true settings, each within its own error bar.
- **Correlation** (of two errors): a number from -1 to 1 that says
  how much two errors tend to move together. 0 means they are
  independent; 0.5 means that when one error is positive, the other
  tends to be positive too.
- **Monte Carlo propagation**: finding the error bar of a computed
  number by drawing many random sets of parameters with the right
  error bars and correlations, computing the number for each set, and
  looking at how the results spread. It needs no straight-line
  approximation, only enough draws.
- **Conformal prediction**: a way to put a band around predictions
  from held-out data alone, without trusting the model. The
  **calibration scores** are the absolute errors
  `|measured - predicted|` on measurements not used in the fit.
  **alpha** is the allowed miss rate (0.1 means a 90 % band). The
  guarantee needs the calibration data and the new measurement to be
  **exchangeable**: drawn the same way, in any order.
- **sha256 digest**: a 64-character fingerprint of the exact data
  arrays. Any change to the data changes it.

## Install

```
pip install labplan
```

It needs Python 3.9 or newer and NumPy 1.22 or newer, and nothing
else. The package has no built-in units: settings, readings, error
bars and parameters are in whatever units your model uses, and
results come back in those units. Settings `x` are an `(n, d)` array,
one row per measurement; a 1-D array is read as one setting per
measurement. Parameters are in the order of `param_names`.

Runnable worked examples live in [`examples/`](../examples/):
`01_plan_then_fit.py` plans, simulates, fits and records a
calibration of a first-order low-pass filter (it picks 6 of 25
candidate frequencies and asks for 14 repeats of that sweep to reach
an error bar of 5 Hz on the corner frequency), and
`02_conformal_certificate.py` wraps a conformal band around a
deliberately wrong straight-line model and measures its coverage
over 300 simulated rounds (0.899, against the exact 0.9000 for its
79 calibration points). Three longer tutorials, also in `examples/`,
are described in [Tutorials](tutorials.md) below.
