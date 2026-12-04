"""Will the measurement tell two models apart? (new in 0.8.0)

Before measuring, a common question is not "how well will I pin down
the parameters?" (`information`, `design`) but "if model A is true,
how likely is it that my data will reject model B?". This module
answers it for the usual test: fit model B to the data by weighted
least squares and reject it when the chi-squared p-value
(`goodness_of_fit`) falls below a chosen level.

The method. Fit B to the noise-free readings that A predicts. The
chi-squared of that fit, lambda, measures how far apart the models are
in units of the reading errors. With independent Gaussian reading
errors and a B that is a straight-line function of its parameters, the
chi-squared of B fitted to real data then follows the noncentral
chi-squared distribution with n - p degrees of freedom and
noncentrality lambda (n readings, p parameters of B; N. L. Johnson,
S. Kotz and N. Balakrishnan, Continuous Univariate Distributions,
vol. 2, 2nd ed., Wiley (1995), chapter 29). The chance of rejecting B is the
probability that this exceeds the chi-squared value at the chosen
level. For a B that is not a straight line in its parameters this is
the usual large-sample approximation; `simulations` checks it by
fitting B to simulated data sets.

How it is computed, with NumPy only: the noncentral chi-squared is a
Poisson mixture of central ones (same chapter),
P(X > t) = sum_j Poisson(j; lambda/2) Q(k/2 + j, t/2), with Q the
regularized upper incomplete gamma function of
`labplan.stats.gamma_regularized`; the miss probability, the same sum
with P, is computed alongside so that a chance close to 1 keeps its
precision. The chi-squared value at the level is found by bisection
on Q.

Checked in the tests against SciPy's ncx2 (when SciPy is installed),
the closed form for one degree of freedom, seeded simulations, and
the detuning-scan numbers of T. M. Mahim, M. M. Rahman and A. S. M.
Mohsin, "The Raman self-frequency shift predicts thermal timing noise
in soliton microcombs" (manuscript, 2026), Supplement Section S14,
whose fit and test used labplan.
"""
from __future__ import annotations

import math

import numpy as np

from .fit import fit
from .model import Model, _settings
from .stats import gamma_regularized

__all__ = ["rejection_chance", "chi2_upper_quantile",
           "noncentral_chi2_tail"]


def _check_dof(dof):
    if isinstance(dof, bool) or not float(dof).is_integer() or dof < 1:
        raise ValueError("the degrees of freedom must be a whole number "
                         ">= 1")
    return int(dof)


def chi2_upper_quantile(level, dof):
    """The value t with P(chi-squared with `dof` degrees of freedom >= t)
    = level: the chi-squared value above which a fit is rejected at that
    level. Bisection on Q(dof/2, t/2) to full double precision."""
    a = float(level)
    if not (math.isfinite(a) and 0.0 < a < 1.0):
        raise ValueError("level must lie strictly between 0 and 1")
    k = _check_dof(dof)
    lo, hi = 0.0, max(1.0, 2.0 * k)
    while gamma_regularized(0.5 * k, 0.5 * hi)[1] > a:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gamma_regularized(0.5 * k, 0.5 * mid)[1] > a:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 4.0 * np.finfo(float).eps * hi:
            break
    return 0.5 * (lo + hi)


def noncentral_chi2_tail(t, dof, noncentrality):
    """(P(X > t), P(X <= t)) for X noncentral chi-squared with `dof`
    degrees of freedom and the given noncentrality (>= 0), as a Poisson
    mixture of central chi-squared tails. Both are returned so that a
    value close to 1 can be read from the other one."""
    t = float(t)
    lam = float(noncentrality)
    k = _check_dof(dof)
    if not (math.isfinite(t) and t >= 0.0):
        raise ValueError("t must be finite and >= 0")
    if not (math.isfinite(lam) and lam >= 0.0):
        raise ValueError("the noncentrality must be finite and >= 0")
    if lam == 0.0:
        p, q = gamma_regularized(0.5 * k, 0.5 * t)
        return q, p
    m = 0.5 * lam
    spread = 40.0 * math.sqrt(m) + 60.0
    j0 = max(0, int(m - spread))
    j1 = int(m + spread) + 1
    upper = lower = weight = 0.0
    for j in range(j0, j1 + 1):
        w = math.exp(-m + j * math.log(m) - math.lgamma(j + 1.0))
        if w == 0.0:
            continue
        p, q = gamma_regularized(0.5 * k + j, 0.5 * t)
        upper += w * q
        lower += w * p
        weight += w
    # the Poisson weights left out are below 1e-300 in total
    return min(upper, 1.0), min(lower, 1.0)


def rejection_chance(true_model: Model, true_theta, fit_model: Model,
                     theta0, x, sigmas, level: float = 0.01,
                     target: float = 0.9, simulations: int = 0,
                     seed=0) -> dict:
    """The chance that a planned measurement rejects a wrong model.

    true_model, true_theta : the model you assume is true, and its
        parameters. Its noise-free predictions are the readings.
    fit_model, theta0 : the model you will fit and test, and a starting
        point for its fit (in its `param_names` order).
    x : (n, d) planned settings (or (n,) for one setting).
    sigmas : 1-sigma reading errors (scalar or (n,)), independent and
        Gaussian.
    level : reject `fit_model` when the chi-squared p-value of its fit
        is below this (as in `goodness_of_fit`).
    target : a chance you would like to reach (default 0.9); the result
        says how far the errors must shrink to reach it.
    simulations : if > 0, also fit `fit_model` to this many simulated
        data sets (true readings plus Gaussian errors, from `seed`) and
        count the rejections: a check of the formula, worth running
        when `fit_model` is not a straight line in its parameters.

    Returns a dictionary:

    chance : probability of rejecting `fit_model` (exact for a
        straight-line `fit_model`, the large-sample value otherwise).
    miss : 1 - chance, kept to full precision when chance is near 1.
    noncentrality : chi-squared of `fit_model` fitted to the noise-free
        readings (lambda); 0 means the data cannot tell the models
        apart, whatever the errors.
    dof, threshold : degrees of freedom (n - p) and the chi-squared
        value above which `fit_model` is rejected.
    best_fit : the fit of `fit_model` to the noise-free readings, as a
        dictionary of parameter values (what it would settle on).
    noncentrality_for_target : the lambda that gives `target`.
    error_factor_for_target : multiply every reading error by at most
        this to reach `target` (lambda grows as 1 / factor^2); below 1
        means the errors must shrink, for example by averaging
        1 / factor^2 repeats of every reading.
    simulated, simulated_error : the fraction of simulated data sets
        rejected and its standard error, or None.

    With level = 0.01 and lambda = 0 the chance is 0.01: identical
    models are rejected only by chance.
    """
    if not isinstance(true_model, Model) or not isinstance(fit_model,
                                                           Model):
        raise ValueError("true_model and fit_model must be Models")
    a = float(level)
    if not (math.isfinite(a) and 0.0 < a < 1.0):
        raise ValueError("level must lie strictly between 0 and 1")
    g = float(target)
    if not (math.isfinite(g) and a < g < 1.0):
        raise ValueError("target must lie between level and 1")
    xs = _settings(x)
    n = xs.shape[0]
    sig = np.broadcast_to(np.asarray(sigmas, dtype=float), (n,)).copy()
    if not np.all(np.isfinite(sig) & (sig > 0)):
        raise ValueError("sigmas must be finite and positive")
    p = fit_model.n_params
    if n <= p:
        raise ValueError(
            f"{n} readings for {p} parameters: with no more readings "
            "than parameters the fit passes through any data, so "
            "nothing can be rejected. Plan more readings")
    y = true_model.predict(true_theta, xs)
    best = fit(fit_model, xs, y, theta0, sigmas=sig)
    lam = max(float(best.chi2), 0.0)
    dof = n - p
    thr = chi2_upper_quantile(a, dof)
    chance, miss = noncentral_chi2_tail(thr, dof, lam)

    # the noncentrality that reaches the target, by bisection
    lo, hi = 0.0, max(1.0, lam)
    while noncentral_chi2_tail(thr, dof, hi)[0] < g:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if noncentral_chi2_tail(thr, dof, mid)[0] < g:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    lam_t = 0.5 * (lo + hi)
    factor = math.sqrt(lam / lam_t) if lam > 0 else 0.0

    sim = sim_err = None
    count = int(simulations)
    if count < 0:
        raise ValueError("simulations must be >= 0")
    if count > 0:
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(count):
            yi = y + sig * rng.standard_normal(n)
            r = fit(fit_model, xs, yi, best.theta, sigmas=sig)
            hits += r.chi2 > thr
        sim = hits / count
        sim_err = math.sqrt(max(sim * (1.0 - sim), 1.0 / count) / count)
    return {"chance": float(chance), "miss": float(miss),
            "noncentrality": lam, "dof": int(dof), "threshold": float(thr),
            "best_fit": dict(best.values),
            "noncentrality_for_target": float(lam_t),
            "error_factor_for_target": float(factor),
            "simulated": sim, "simulated_error": sim_err,
            "level": a, "target": g}
