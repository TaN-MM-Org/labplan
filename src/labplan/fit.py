"""Fit the model to measured data, with error bars that mean it.

Levenberg-Marquardt weighted least squares in pure NumPy: no
dependency beyond the one this package already has. With measurement
errors supplied, the parameter covariance is the exact known-noise
result (J^T W J)^-1 and a chi-squared consistency check is reported;
without them, the error bars are scaled from the residual scatter,
which needs at least one spare measurement -- stated, not hidden.

A design that cannot tell the parameters apart is refused with an
explanation, never silently pseudo-inverted; a fit that does not
converge raises instead of returning the last iterate with a
well-formatted covariance.

`goodness_of_fit` (since 0.3.0) turns the chi-squared of a fit into
the probability of a value at least as large (and one at most as
large) when the model and the stated reading errors are right.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from .model import Model, _settings
from .stats import (SINGULAR_MSG, check_sigmas, gamma_regularized,
                    invert_information)

__all__ = ["FitResult", "fit", "goodness_of_fit"]


@dataclasses.dataclass
class FitResult:
    """Result of `fit`.

    values : fitted value of each parameter, by name.
    sigma : 1-sigma uncertainty of each parameter, by name.
    theta, cov : the same as arrays, in `param_names` order.
    chi2, chi2_dof : goodness of fit (chi2 is None when no
        measurement errors were given).
    condition_number : of the unit-free information matrix.
    data_digest : sha256 of the (x, y, sigma) arrays -- the exact
        data this result answers for, recorded for the audit trail.
    model_name, reference, units : carried from the model (units
        since 0.2.0).
    x_adjusted : for a fit by `fit_xy` (since 0.5.0), the fitted true
        settings, an (n, d) array; None for `fit`.
    xy_correlation : for a fit by `fit_xy` with correlated setting and
        reading errors (since 0.7.0), the (n, d) correlations; None
        otherwise.
    fixed, at_bound : names of the parameters held fixed, and of those
        that ended on a bound (since 0.11.0); their error bars are 0.
    loss : "linear", or the robust loss of the fit (since 0.11.0).
    """

    values: dict
    sigma: dict
    theta: np.ndarray
    cov: np.ndarray
    chi2: float
    chi2_dof: int
    n_points: int
    condition_number: float
    n_iter: int
    model_name: str
    reference: str
    data_digest: str
    units: object = ""
    x_adjusted: object = None
    xy_correlation: object = None
    fixed: tuple = ()
    at_bound: tuple = ()
    loss: str = "linear"


def data_digest(x, y=None, sigmas=None, x_sigmas=None, *,
                xy_correlation=None) -> str:
    """sha256 over the byte content of the data arrays, so a report
    can say exactly which data it answers for. `x_sigmas` (the errors
    of the settings, for `fit_xy`; since 0.5.0) and `xy_correlation`
    (since 0.7.0) are included only when given, so the digest of every
    other fit is unchanged."""
    h = hashlib.sha256()
    arrays = (x, y, sigmas) if x_sigmas is None \
        else (x, y, sigmas, x_sigmas)
    if xy_correlation is not None:
        arrays = arrays + (xy_correlation,)
    for a in arrays:
        if a is None:
            h.update(b"\x00none\x00")
        else:
            arr = np.ascontiguousarray(np.asarray(a, dtype=float))
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def _cost_unit(c, sig, n, p):
    """The size of one unit of the cost in the stopping test
    |c_old - c| <= tol * (unit + c).

    With reading errors the cost is chi-squared, which has no units,
    and the unit is 1 (as in every version). Without them the cost is
    the sum of squared residuals in the readings' own units, so a
    fixed 1 is a statement about those units: for readings of order
    1e-12 (a current in amperes, say) every change of the cost is
    below tol * 1 and 0.2.0 stopped after the first, still damped,
    step. Since 0.3.0 the unit is then the current residual variance
    c / (n - p), the scale the error bars are computed on, capped at
    1 so that no fit stops earlier than before."""
    if sig is not None:
        return 1.0
    return min(1.0, c / (n - p))


_LOSSES = ("linear", "soft_l1", "huber", "cauchy", "arctan")


def _rho(z, loss):
    """rho(z) and its first two derivatives for z = (r / f_scale)^2, as
    defined for scipy.optimize.least_squares (the cost is
    f_scale^2 sum rho(z_i))."""
    if loss == "soft_l1":
        t = 1.0 + z
        return 2.0 * (np.sqrt(t) - 1.0), t ** -0.5, -0.5 * t ** -1.5
    if loss == "huber":
        big = z > 1.0
        sz = np.sqrt(np.where(big, z, 1.0))
        r0 = np.where(big, 2.0 * sz - 1.0, z)
        r1 = np.where(big, 1.0 / sz, 1.0)
        r2 = np.where(big, -0.5 / (sz * np.where(big, z, 1.0)), 0.0)
        return r0, r1, r2
    if loss == "cauchy":
        t = 1.0 + z
        return np.log1p(z), 1.0 / t, -1.0 / (t * t)
    if loss == "arctan":
        t = 1.0 + z * z
        return np.arctan(z), 1.0 / t, -2.0 * z / (t * t)
    return z, np.ones_like(z), np.zeros_like(z)


def _reading_cov(reading_cov, n):
    """The inverse Cholesky factor L^-1 of a reading covariance C = L L^T
    (n x n, symmetric, positive definite), so that L^-1 (f - y) has
    independent unit errors."""
    c = np.asarray(reading_cov, dtype=float)
    if c.shape != (n, n):
        raise ValueError(f"reading_cov must be an {n} x {n} matrix (one "
                         f"row and column per reading); got shape "
                         f"{c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("reading_cov must be finite")
    scale = max(1.0, float(np.max(np.abs(c))))
    if not np.allclose(c, c.T, rtol=1e-12, atol=1e-14 * scale):
        raise ValueError("reading_cov must be symmetric")
    try:
        chol = np.linalg.cholesky(0.5 * (c + c.T))
    except np.linalg.LinAlgError:
        raise ValueError("reading_cov must be positive definite (every "
                         "combination of readings needs a nonzero "
                         "error); a reading known exactly cannot be "
                         "fitted") from None
    return np.linalg.inv(chol)


def _bounds(bounds, names):
    p = len(names)
    lo = np.full(p, -np.inf)
    hi = np.full(p, np.inf)
    if bounds is None:
        return lo, hi
    if isinstance(bounds, dict):
        for k, v in bounds.items():
            if k not in names:
                raise ValueError(f"bounds: unknown parameter {k!r}; the "
                                 f"parameters are {list(names)}")
            try:
                a, b = v
            except (TypeError, ValueError):
                raise ValueError(f"bounds[{k!r}] must be a pair (low, "
                                 "high)") from None
            i = names.index(k)
            lo[i], hi[i] = float(a), float(b)
    else:
        try:
            a, b = bounds
        except (TypeError, ValueError):
            raise ValueError("bounds must be a pair (low, high) or a "
                             "dict of pairs by parameter name") from None
        lo = np.broadcast_to(np.asarray(a, dtype=float), (p,)).copy()
        hi = np.broadcast_to(np.asarray(b, dtype=float), (p,)).copy()
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo >= hi):
        raise ValueError("every bound must have low < high (use -inf or "
                         "inf for no bound)")
    return lo, hi


def _fixed(fixed, names, th):
    free = np.ones(len(names), dtype=bool)
    if not fixed:
        return free, th
    if not isinstance(fixed, dict):
        raise ValueError("fixed must be a dict {name: value}")
    th = th.copy()
    for k, v in fixed.items():
        if k not in names:
            raise ValueError(f"fixed: unknown parameter {k!r}; the "
                             f"parameters are {list(names)}")
        v = float(v)
        if not np.isfinite(v):
            raise ValueError(f"fixed[{k!r}] must be finite")
        i = names.index(k)
        free[i] = False
        th[i] = v
    if not np.any(free):
        raise ValueError("every parameter is fixed: nothing to fit")
    return free, th


def fit(model: Model, x, y, theta0, sigmas=None, max_iter: int = 200,
        tol: float = 1e-12, *, reading_cov=None, bounds=None, fixed=None,
        loss: str = "linear", f_scale: float = 1.0) -> FitResult:
    """Weighted least-squares fit of `model` to measured data.

    model : a `Model`.
    x : (n, d) measurement settings (or (n,) for one setting).
    y : (n,) measured readings.
    theta0 : starting parameter vector, in `param_names` order.
    sigmas : optional 1-sigma measurement errors (scalar or (n,)).
    max_iter : largest number of Levenberg-Marquardt steps.
    tol : the search stops when a step changes the cost by at most
        tol * (unit + cost) and moves no parameter by more than
        1e-10 * (1 + largest |parameter|). The cost is chi-squared
        with `sigmas` (unit 1); without them it is the sum of squared
        residuals and the unit is the residual variance, at most 1,
        so the test does not depend on the units of the readings
        (since 0.3.0).

    Since 0.11.0, keyword-only:

    reading_cov : (n, n) covariance of the reading errors, in place of
        `sigmas`, for errors that are correlated between readings (a
        baseline that drifts under all of them, say). The fit then
        minimizes chi2 = r^T C^-1 r (generalized least squares, as
        `scipy.optimize.curve_fit` does with a 2-D `sigma`); the error
        bars and chi2 follow, as with `sigmas`.
    bounds : (low, high) for all parameters (numbers or one per
        parameter, -inf/inf for none) or a dict {name: (low, high)}.
        `theta0` must lie inside. A parameter that ends on a bound with
        the cost pushing it outward is listed in `at_bound`; its error
        bar is reported as 0 and the others are those with it held
        there (an error bar that crosses a bound is not a Gaussian
        error bar; use `profile_interval`).
    fixed : dict {name: value}: hold these parameters at the given
        values and fit the rest (their error bars are 0, and they do
        not count as fitted parameters in the degrees of freedom).
    loss, f_scale : "linear" (least squares, the default) or a robust
        loss that gives large residuals less say: "soft_l1", "huber",
        "cauchy" or "arctan", with the definitions of
        `scipy.optimize.least_squares`: cost = f_scale^2 sum rho(z),
        z = (r / f_scale)^2, r the residual in units of its sigma (or
        of the reading without sigmas). Solved by iteratively reweighted
        Levenberg-Marquardt steps, each accepted only if the robust cost
        falls; the error bars are the sandwich estimate H^-1 B H^-1 of
        M-estimation with the Gauss-Newton H of the robust cost and B
        from the score of each reading (times n / (n - p)). A robust
        fit has no chi2 (`goodness_of_fit` refuses it).

    Returns a `FitResult`. Refuses non-identifiable designs, too few
    points, and non-convergence, each with an explanation.
    """
    if isinstance(max_iter, bool) or int(max_iter) != max_iter \
            or max_iter < 1:
        raise ValueError("max_iter must be a whole number >= 1")
    if not (np.isfinite(tol) and tol >= 0.0):
        raise ValueError("tol must be finite and >= 0")
    if loss not in _LOSSES:
        raise ValueError(f"loss must be one of {_LOSSES}")
    f_scale = float(f_scale)
    if not (np.isfinite(f_scale) and f_scale > 0.0):
        raise ValueError("f_scale must be finite and > 0")
    x = _settings(x)
    y = np.asarray(y, dtype=float).ravel()
    n, p_all = x.shape[0], model.n_params
    names = list(model.param_names)
    if y.size != n:
        raise ValueError("need one measured reading per settings row")
    if not np.all(np.isfinite(y)):
        raise ValueError("measured readings must be finite")
    if reading_cov is not None and sigmas is not None:
        raise ValueError("give sigmas or reading_cov, not both")
    sig = check_sigmas(sigmas, n)
    linv = None if reading_cov is None else _reading_cov(reading_cov, n)
    known = sig is not None or linv is not None
    th = np.asarray(theta0, dtype=float).ravel()
    if th.size != p_all or not np.all(np.isfinite(th)):
        raise ValueError(f"theta0 must be {p_all} finite starting values")
    free, th = _fixed(fixed, names, th)
    lo, hi = _bounds(bounds, names)
    if np.any(th < lo) or np.any(th > hi):
        raise ValueError("theta0 (and every fixed value) must lie within "
                         "the bounds")
    p = int(np.sum(free))
    if not known and n < p + 1:
        raise ValueError(f"{n} measurements cannot determine {p} "
                         "parameters and an error scale; add points "
                         "or supply sigmas")
    if n < p:
        raise ValueError(f"{n} measurements cannot determine {p} "
                         "parameters")
    w = np.ones(n) if sig is None else 1.0 / sig
    robust = loss != "linear"
    bounded = bool(np.any(np.isfinite(lo)) or np.any(np.isfinite(hi)))

    def white(v):
        if linv is not None:
            return linv @ v
        return v * w if v.ndim == 1 else v * w[:, None]

    def cost(t):
        r = white(model.predict(t, x) - y)
        if not robust:
            return r, float(r @ r)
        z = (r / f_scale) ** 2
        return r, float(f_scale ** 2 * np.sum(_rho(z, loss)[0]))

    r, c = cost(th)
    mu = 1e-3
    converged = False
    it = 0
    c_old = c
    unit_c = (lambda cc: _cost_unit(cc, sig if linv is None else 1.0, n,
                                    p))
    for it in range(1, max_iter + 1):
        jac = white(model.jacobian(th, x))
        if robust:
            sw = np.sqrt(_rho((r / f_scale) ** 2, loss)[1])
            jac = jac * sw[:, None]
            rr = r * sw
        else:
            rr = r
        jf = jac[:, free]
        g_full = jac.T @ rr
        # parameters on a bound with the cost pushing outward stay
        act = free & (((th <= lo) & (g_full > 0.0))
                      | ((th >= hi) & (g_full < 0.0)))
        move = free & ~act
        jf = jac[:, move]
        jtj = jf.T @ jf
        g = g_full[move]
        stepped = False
        if not np.any(move):
            converged = True
            break
        for _ in range(60):
            try:
                dm = np.linalg.solve(
                    jtj + mu * np.diag(np.maximum(np.diag(jtj),
                                                  1e-30)), -g)
            except np.linalg.LinAlgError:
                mu *= 10.0
                continue
            dth = np.zeros(p_all)
            dth[move] = dm
            th_new = th + dth
            if bounded:
                th_new = np.clip(th_new, lo, hi)
                dth = th_new - th
            try:
                r_new, c_new = cost(th_new)
            except ValueError:
                mu *= 10.0
                continue
            if c_new <= c:
                th, r, c_old, c = th_new, r_new, c, c_new
                mu = max(mu / 10.0, 1e-15)
                stepped = True
                break
            mu *= 10.0
        if not stepped:
            converged = True
            break
        if abs(c_old - c) <= tol * (unit_c(c) + c) and \
                float(np.max(np.abs(dth))) \
                <= 1e-10 * (1.0 + float(np.max(np.abs(th)))):
            converged = True
            break
    if not converged:
        raise RuntimeError("fit did not converge; check the starting "
                           "values and that the readings actually "
                           "vary with the parameters")

    jac = white(model.jacobian(th, x))
    g_full = jac.T @ (r if not robust
                      else r * _rho((r / f_scale) ** 2, loss)[1])
    span = 1e-12 * (1.0 + np.abs(th))
    at_lo = free & (th <= lo + span) & (g_full > 0.0)
    at_hi = free & (th >= hi - span) & (g_full < 0.0)
    varied = free & ~(at_lo | at_hi)
    pv = int(np.sum(varied))
    if pv == 0:
        raise ValueError("every fitted parameter ended on a bound: "
                         "nothing is left to give error bars")
    vnames = [nm for nm, v in zip(names, varied) if v]
    jv = jac[:, varied]
    if not robust:
        fisher = jv.T @ jv
        ok, cond, cov_v, _ = invert_information(fisher, vnames)
        if not ok:
            raise ValueError(SINGULAR_MSG)
        if not known:
            cov_v = cov_v * (c / (n - pv))
            chi2, chi2_dof = None, None
        else:
            chi2, chi2_dof = c, n - pv
    else:
        z = (r / f_scale) ** 2
        _, r1, r2 = _rho(z, loss)
        # Gauss-Newton Hessian of the robust cost (as least_squares) and
        # the outer product of the scores
        hw = r1 + 2.0 * z * r2
        hmat = jv.T @ (np.maximum(hw, 0.0)[:, None] * jv)
        ok, cond, hinv, _ = invert_information(hmat, vnames)
        if not ok:
            raise ValueError(SINGULAR_MSG + " (after down-weighting "
                             "the outliers)")
        score = (r1 * r)[:, None] * jv
        bmat = score.T @ score * (n / max(n - pv, 1))
        cov_v = hinv @ bmat @ hinv
        cov_v = 0.5 * (cov_v + cov_v.T)
        chi2, chi2_dof = None, None
    cov = np.zeros((p_all, p_all))
    idx = np.flatnonzero(varied)
    cov[np.ix_(idx, idx)] = cov_v
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    digest = data_digest(x, y, sig) if linv is None else \
        data_digest(x, y, np.asarray(reading_cov, dtype=float))
    return FitResult(
        values={k: float(v) for k, v in zip(names, th)},
        sigma={k: float(s) for k, s in zip(names, err)},
        theta=th.copy(), cov=cov, chi2=chi2, chi2_dof=chi2_dof,
        n_points=n, condition_number=cond, n_iter=it,
        model_name=model.name, reference=model.reference,
        data_digest=digest, units=model.units,
        fixed=tuple(nm for nm, f in zip(names, free) if not f),
        at_bound=tuple(nm for nm, a in zip(names, at_lo | at_hi) if a),
        loss=loss)


def goodness_of_fit(result: FitResult | None = None, *,
                    chi2: float | None = None,
                    dof: int | None = None) -> dict:
    """Are the readings consistent with the model and their stated
    errors? The chi-squared test of a fit.

    Pass a `FitResult` from a fit with `sigmas`, or the numbers
    `chi2=` and `dof=` (degrees of freedom: readings minus fitted
    parameters) from anywhere else.

    Returns a dictionary:

    chi2, dof : the inputs.
    reduced_chi2 : chi2 / dof; near 1 when model and errors agree.
    p_value : probability that chi2 comes out at least this large
        when the model is right and the readings scatter with the
        stated Gaussian errors, Q(dof/2, chi2/2). A very small value
        (say below 0.001) means the model, or the stated errors, do
        not describe the data.
    p_value_low : probability that chi2 comes out at most this large,
        P(dof/2, chi2/2) = 1 - p_value. A very small value means the
        readings agree with the model better than their stated errors
        allow: the errors are probably overstated.
    birge_ratio : sqrt(chi2 / dof) (R. T. Birge, Phys. Rev. 40, 207
        (1932)): the factor by which the stated reading errors would
        have to be scaled to make chi2 equal dof.

    The chi-squared distribution with dof degrees of freedom is exact
    for a model that is a straight-line function of its parameters
    with independent Gaussian reading errors, and the usual
    approximation for other models. The probabilities are computed
    with the regularized incomplete gamma functions P and Q (see
    `labplan.stats.gamma_regularized`), with small values kept to
    full relative precision.
    """
    if result is not None:
        if chi2 is not None or dof is not None:
            raise ValueError("pass either a FitResult or chi2= and "
                             "dof=, not both")
        if not isinstance(result, FitResult):
            raise ValueError("result must be a FitResult from `fit`")
        if result.loss != "linear":
            raise ValueError(
                "this is a robust fit (loss=%r): it gives large "
                "residuals less weight on purpose, so its residuals do "
                "not follow the chi-squared distribution. Test the "
                "least-squares fit of the readings you keep" % result.loss)
        if result.chi2 is None:
            raise ValueError(
                "this fit has no chi-squared: it was made without "
                "reading errors (`sigmas`), so its error bars were "
                "scaled from the residual scatter, and the scatter "
                "cannot also test itself. Fit again with the reading "
                "errors you know, or pass chi2= and dof=")
        chi2, dof = result.chi2, result.chi2_dof
    elif chi2 is None or dof is None:
        raise ValueError("pass a FitResult, or both chi2= and dof=")
    chi2 = float(chi2)
    if not (np.isfinite(chi2) and chi2 >= 0.0):
        raise ValueError("chi2 must be finite and >= 0")
    if isinstance(dof, bool) or not float(dof).is_integer():
        raise ValueError("dof must be a whole number")
    dof = int(dof)
    if dof < 1:
        raise ValueError(
            f"dof = {dof}: with no more readings than parameters the "
            "fit passes through the data whatever the errors are, so "
            "chi-squared cannot test anything. Add readings")
    p_low, p_high = gamma_regularized(0.5 * dof, 0.5 * chi2)
    return {"chi2": chi2, "dof": dof, "reduced_chi2": chi2 / dof,
            "p_value": p_high, "p_value_low": p_low,
            "birge_ratio": float(np.sqrt(chi2 / dof))}
