"""Profile-likelihood confidence intervals (new in 0.11.0).

The error bars of `fit` come from a straight-line approximation of the
model around the best fit. When the model bends within an error bar (an
exponential decay rate measured over too short a time, say), the true
confidence region is not symmetric and the straight-line error bar can
be too small on one side and too large on the other. The profile
interval does not use that approximation: it holds one parameter at a
trial value, fits all the others again, and asks how much worse the best
fit got.

With known reading errors (`sigmas` or `reading_cov`), the cost is
chi-squared and the interval at level L is the set of values where it
rises by at most the L quantile of the chi-squared distribution with one
degree of freedom, z^2 with z the two-sided normal quantile (Wilks'
theorem; for example W. T. Eadie et al., Statistical Methods in
Experimental Physics (1971), or the Review of Particle Physics,
"Statistics" chapter, which tabulates Delta chi2 = 1 for 68.27 %).
Without them the scale of the errors is estimated from the scatter as
well, and the interval is where S(v) / S_min - 1 <= t^2 / (n - p), with
S the sum of squared residuals and t the two-sided quantile of
Student's t with n - p degrees of freedom: the F-test with one
constrained parameter, the rule lmfit's `conf_interval` uses (its
documentation gives F = (chi2_f / chi2_0 - 1)(N - P) / P_fix, and
F(1, nu) = t(nu)^2).

For a model that is a straight-line function of its parameters both
rules give exactly the usual interval, value -+ z sigma and value -+ t
sigma (checked in the tests); for other models they follow the curve.
"""
from __future__ import annotations

import math

import numpy as np

from .fit import FitResult, fit
from .model import Model, _settings
from .stats import check_sigmas, student_t_quantile

__all__ = ["profile_interval"]


def _sum_squares(model, theta, x, y, sig, linv):
    r = model.predict(theta, x) - y
    if linv is not None:
        r = linv @ r
    elif sig is not None:
        r = r / sig
    return float(r @ r)


def profile_interval(model: Model, x, y, result: FitResult, name: str, *,
                     level: float = 0.6826894921370859, sigmas=None,
                     reading_cov=None, bounds=None, fixed=None,
                     max_sigmas: float = 100.0, rtol: float = 1e-6,
                     max_iter: int = 200) -> dict:
    """The profile-likelihood interval of one parameter (see the module
    docstring).

    model, x, y, sigmas / reading_cov, bounds, fixed : exactly as passed
        to the `fit` that gave `result` (the data digest is checked).
    result : the least-squares `FitResult` (loss "linear").
    name : the parameter.
    level : confidence level (default 0.6827, one standard deviation).
    max_sigmas : how far, in units of the straight-line error bar, to
        look for each end before declaring that side open.
    rtol : each end is located to rtol times the straight-line error
        bar.

    Returns a dictionary: low, high (None for a side that stays open
    within max_sigmas or ends on a bound without crossing), value,
    sigma (the straight-line error bar), straight_low/straight_high
    (value -+ z sigma or -+ t sigma, the interval the straight-line
    approximation gives at the same level), threshold (the allowed rise
    of chi2, or of S / S_min - 1), level, and n_fits.
    """
    if not isinstance(model, Model):
        raise ValueError("model must be a labplan Model")
    if not isinstance(result, FitResult):
        raise ValueError("result must be a FitResult from `fit`")
    if result.loss != "linear":
        raise ValueError("profile intervals need a least-squares fit "
                         "(loss='linear')")
    if result.model_name != model.name:
        raise ValueError("result is a fit of another model")
    names = list(model.param_names)
    if name not in names:
        raise ValueError(f"unknown parameter {name!r}; the parameters "
                         f"are {names}")
    if name in result.fixed or name in result.at_bound:
        raise ValueError(f"{name!r} was fixed or ended on a bound in this "
                         "fit; it has no interval of its own here")
    lev = float(level)
    if not (math.isfinite(lev) and 0.0 < lev < 1.0):
        raise ValueError("level must lie strictly between 0 and 1")
    if not (math.isfinite(float(max_sigmas)) and max_sigmas > 0):
        raise ValueError("max_sigmas must be finite and > 0")
    if not (math.isfinite(float(rtol)) and 0 < rtol < 1):
        raise ValueError("rtol must lie between 0 and 1")
    xs = _settings(x)
    yv = np.asarray(y, dtype=float).ravel()
    n = xs.shape[0]
    sig = check_sigmas(sigmas, n)
    linv = None
    if reading_cov is not None:
        from .fit import _reading_cov
        linv = _reading_cov(reading_cov, n)
    from .fit import data_digest
    digest = data_digest(xs, yv, sig) if reading_cov is None else \
        data_digest(xs, yv, np.asarray(reading_cov, dtype=float))
    if digest != result.data_digest:
        raise ValueError("these are not the data `result` was fitted to "
                         "(the data digest differs)")
    known = sig is not None or linv is not None
    k = names.index(name)
    th0 = result.theta.copy()
    s_min = _sum_squares(model, th0, xs, yv, sig, linv)
    sd = result.sigma[name]
    if not sd > 0:
        raise ValueError(f"{name!r} has no error bar in this fit")
    pv = n - (len(names) - len(result.fixed) - len(result.at_bound))
    if known:
        z = student_t_quantile(0.5 + 0.5 * lev, math.inf)
        thr = z * z
        half = z * sd

        def rise(s):
            return s - s_min
    else:
        if pv < 1:
            raise ValueError("no spare readings to estimate the scatter")
        tq = student_t_quantile(0.5 + 0.5 * lev, pv)
        thr = tq * tq / pv
        half = tq * sd

        def rise(s):
            return s / s_min - 1.0
    fixed0 = dict(fixed or {})
    count = [0]
    lo_b, hi_b = -np.inf, np.inf
    if bounds is not None:
        from .fit import _bounds
        lb, ub = _bounds(bounds, names)
        lo_b, hi_b = lb[k], ub[k]

    def profile(v, start):
        f = dict(fixed0)
        f[name] = v
        start = start.copy()
        start[k] = v
        r = fit(model, xs, yv, start, sigmas=sig, max_iter=max_iter,
                reading_cov=reading_cov, bounds=bounds, fixed=f)
        count[0] += 1
        return rise(_sum_squares(model, r.theta, xs, yv, sig, linv)), \
            r.theta

    def side(sign):
        inside_v, inside_th = th0[k], th0
        step = 0.5 * half
        out_v = None
        while True:
            v = th0[k] + sign * step
            at_edge = False
            if v <= lo_b or v >= hi_b:
                v = lo_b if sign < 0 else hi_b
                at_edge = True
            try:
                g, th = profile(v, inside_th)
            except (RuntimeError, ValueError):
                g, th = np.inf, None
            if g > thr:
                out_v = v
                break
            inside_v, inside_th = v, th
            if at_edge or step > max_sigmas * sd:
                return None
            step *= 2.0
        a, b = inside_v, out_v
        while abs(b - a) > rtol * sd:
            m = 0.5 * (a + b)
            try:
                g, th = profile(m, inside_th)
            except (RuntimeError, ValueError):
                g, th = np.inf, None
            if g > thr:
                b = m
            else:
                a, inside_th = m, th
        return 0.5 * (a + b)

    low = side(-1.0)
    high = side(1.0)
    return {"low": low, "high": high, "value": float(th0[k]),
            "sigma": float(sd), "straight_low": float(th0[k] - half),
            "straight_high": float(th0[k] + half), "threshold": thr,
            "level": lev, "n_fits": count[0]}
