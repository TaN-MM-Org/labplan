"""The shared exact statistics: weighted least squares, Fisher
information, scale-invariant identifiability.

Everything here is the standard machinery of independent Gaussian
measurement errors, stated plainly (see e.g. D. R. Cox and D. V.
Hinkley, Theoretical Statistics (1974), or any statistics text under
"Cramer-Rao bound"): the information matrix of a design is J^T W J
with J the model sensitivities and W = diag(1/sigma^2), the
covariance of the weighted-least-squares estimate is its inverse, and
both are the SAME matrix -- which is why labplan can promise, before
any data exist, exactly the error bars the fit will report.

Identifiability is judged on the correlation-scaled matrix
D^-1 F D^-1 with D = sqrt(diag F): parameters carry arbitrary units,
so the raw condition number partly measures the units, while exact
functional degeneracies of the model survive the scaling and unit
mismatches do not.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["invert_information", "gamma_regularized", "beta_regularized",
           "student_t_quantile"]

COND_MAX = 1e10

_EPS = float(np.finfo(float).eps)

SINGULAR_MSG = ("these measurements cannot tell the parameters apart "
                "(singular or near-singular information matrix): some "
                "combination of parameters changes nothing the design "
                "can see. Measure settings that respond differently "
                "to each parameter -- `information` shows which "
                "designs work before you spend the instrument time")


def invert_information(fisher, names):
    """Scale-invariant inversion of an information matrix.

    Returns (identifiable, condition_number, cov, sigma_dict); cov and
    sigma are None when the design is not identifiable.
    """
    fisher = np.asarray(fisher, dtype=float)
    d = np.sqrt(np.diag(fisher))
    if np.any(d <= 0.0) or not np.all(np.isfinite(d)):
        return False, np.inf, None, None
    fs = fisher / np.outer(d, d)
    sv = np.linalg.svd(fs, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    if not (np.isfinite(cond) and cond <= COND_MAX):
        return False, cond, None, None
    cov = np.linalg.inv(fs) / np.outer(d, d)
    err = np.sqrt(np.diag(cov))
    return True, cond, cov, {n: float(s) for n, s in zip(names, err)}


def gamma_regularized(a, x):
    """The regularized incomplete gamma functions (P(a, x), Q(a, x)),
    with P + Q = 1, for a > 0 and x >= 0.

    P(a, x) = gamma(a, x) / Gamma(a) is the lower and Q(a, x) the upper
    function (NIST Digital Library of Mathematical Functions, chapter
    8, section 8.2). The chi-squared distribution with k degrees of
    freedom has P(X <= t) = P(k/2, t/2) and P(X >= t) = Q(k/2, t/2).

    Computed as in W. H. Press, S. A. Teukolsky, W. T. Vetterling and
    B. P. Flannery, Numerical Recipes, 3rd ed., Cambridge University
    Press (2007), section 6.2: the power series of P for x < a + 1 and
    the continued fraction of Q (evaluated by the modified Lentz
    method of their section 5.2) otherwise. The function that is
    computed directly is the smaller one near the tail, so a small P
    or a small Q keeps its full relative precision; the other one is
    1 minus it."""
    a = float(a)
    x = float(x)
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError("a must be finite and positive")
    if not (math.isfinite(x) and x >= 0.0):
        raise ValueError("x must be finite and >= 0")
    if x == 0.0:
        return 0.0, 1.0
    log_front = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # P = x^a e^-x / Gamma(a + 1) * sum_n x^n / ((a+1)...(a+n))
        term = total = 1.0 / a
        ap = a
        for _ in range(100000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * _EPS:
                break
        else:                                   # pragma: no cover
            raise ArithmeticError("incomplete gamma series did not "
                                  "converge")
        p = total * math.exp(log_front)
        p = min(p, 1.0)
        return p, 1.0 - p
    # Q = x^a e^-x / Gamma(a) * 1/(x+1-a- 1(1-a)/(x+3-a- 2(2-a)/...))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 4.0 * _EPS:
            break
    else:                                       # pragma: no cover
        raise ArithmeticError("incomplete gamma continued fraction did "
                              "not converge")
    q = min(h * math.exp(log_front), 1.0)
    return 1.0 - q, q


def _betacf(a, b, x):
    # continued fraction of I_x(a, b) by the modified Lentz method
    # (Numerical Recipes, 3rd ed., section 6.4)
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 4.0 * _EPS:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not "
                          "converge")                # pragma: no cover


def beta_regularized(a, b, x):
    """The regularized incomplete beta function (I_x(a, b),
    1 - I_x(a, b)) for a, b > 0 and 0 <= x <= 1 (new in 0.11.0).

    I_x(a, b) = B(x; a, b) / B(a, b) (NIST Digital Library of
    Mathematical Functions, section 8.17). Computed as in Numerical
    Recipes, 3rd ed., section 6.4: the continued fraction 8.17.22, used
    directly for x < (a + 1)/(a + b + 2) and through the symmetry
    I_x(a, b) = 1 - I_(1-x)(b, a) otherwise, so that the smaller of the
    two returned values keeps its full relative precision."""
    a, b, x = float(a), float(b), float(x)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)
            and b > 0.0):
        raise ValueError("a and b must be finite and positive")
    if not (0.0 <= x <= 1.0):
        raise ValueError("x must lie in [0, 1]")
    if x == 0.0:
        return 0.0, 1.0
    if x == 1.0:
        return 1.0, 0.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        v = math.exp(log_front) * _betacf(a, b, x) / a
        v = min(v, 1.0)
        return v, 1.0 - v
    v = math.exp(log_front) * _betacf(b, a, 1.0 - x) / b
    v = min(v, 1.0)
    return 1.0 - v, v


def student_t_quantile(q, dof):
    """The value t with P(T <= t) = q for Student's t distribution with
    `dof` degrees of freedom (new in 0.11.0), from
    P(|T| >= t) = I_(dof/(dof + t^2))(dof/2, 1/2) (NIST DLMF 8.17,
    Abramowitz and Stegun 26.7.1), solved by bisection to full double
    precision. dof may be any positive number; `inf` gives the normal
    quantile."""
    q = float(q)
    if not (math.isfinite(q) and 0.0 < q < 1.0):
        raise ValueError("q must lie strictly between 0 and 1")
    nu = float(dof)
    if not nu > 0.0:
        raise ValueError("dof must be positive")
    if q == 0.5:
        return 0.0
    tail = 1.0 - q if q > 0.5 else q            # one-sided tail
    if math.isinf(nu):
        def two_sided(t):
            return math.erfc(t / math.sqrt(2.0))
    else:
        def two_sided(t):
            return beta_regularized(0.5 * nu, 0.5, nu / (nu + t * t))[0]
    lo, hi = 0.0, 1.0
    while two_sided(hi) > 2.0 * tail:
        hi *= 2.0
        if hi > 1e300:                           # pragma: no cover
            raise ArithmeticError("t quantile out of range")
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if two_sided(mid) > 2.0 * tail:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 2.0 * _EPS * hi:
            break
    t = 0.5 * (lo + hi)
    return t if q > 0.5 else -t


def check_sigmas(sigmas, n):
    if sigmas is None:
        return None
    arr = np.asarray(sigmas, dtype=float)
    if arr.size != 1 and arr.shape != (n,):
        raise ValueError(f"sigmas must be one number for all readings "
                         f"or {n} numbers, one per reading; got shape "
                         f"{arr.shape}")
    sig = np.broadcast_to(arr.reshape(()) if arr.size == 1 else arr,
                          (n,)).copy()
    if np.any(sig <= 0.0) or not np.all(np.isfinite(sig)):
        raise ValueError("sigmas must be finite and positive")
    return sig
