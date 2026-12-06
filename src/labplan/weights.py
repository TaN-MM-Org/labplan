"""How to share the measurements among the candidate settings, and how
close any design comes to the best one (new in 0.6.0).

`design` picks distinct settings one at a time, and its result is a
good set, not a proven best one. This module answers two questions
that `design` cannot:

- How should a number of measurements be shared among the candidate
  settings, repeats allowed, to make the determinant of the
  information matrix as large as possible? `design_weights` returns
  the share (the weight) of each candidate in that best design, and,
  for a given total number of measurements, whole numbers of
  measurements per candidate.
- How good is a given design compared with the best one over the same
  candidates? `design_efficiency` returns proven lower and upper
  bounds on its D-efficiency.

Terms, stated once. For candidate i with slopes J_i (one per parameter)
and reading error sigma_i, g_i = J_i / sigma_i. A design that puts the
fraction w_i of its N measurements at candidate i has the information
matrix N M(w), with the information per measurement

    M(w) = sum_i w_i g_i g_i^T,

and its "variance function" d_i(w) = g_i^T M(w)^-1 g_i, which is N
times the variance of the predicted reading at candidate i, in units
of that candidate's reading error squared. The D-efficiency of a design
with information per measurement M is

    eff = (det M / det M*)^(1/p),

with M* the information per measurement of the best weights and p the
number of parameters. A design of efficiency eff needs 1/eff times as
many measurements as the best one to make the determinant as large.

Facts used, each a short calculation:

- sum_i w_i d_i(w) = trace(M^-1 M) = p for every w, so max_i d_i >= p.
- At the best weights max_i d_i = p (the equivalence theorem of J.
  Kiefer and J. Wolfowitz, "The equivalence of two extremum problems",
  Canadian Journal of Mathematics 12, 363-366 (1960)).
- For any weights w, eff(w) >= p / max_i d_i(w). Proof: the
  eigenvalues l_k of M^-1 M* have det(M^-1 M*) = prod l_k and
  trace(M^-1 M*) = sum l_k = sum_i w*_i d_i(w) <= max_i d_i(w), so by
  the inequality of the arithmetic and geometric means
  (det M* / det M)^(1/p) <= max_i d_i(w) / p.

The bound needs no knowledge of the best design, so it certifies any
design, including the picks of `design`. Since every design with N
measurements on these candidates is one choice of weights (w_i = n_i
/ N), the best weights are at least as good as the best whole-number
design, so a lower bound on the efficiency also holds against the best
whole-number design (an upper bound does not).

The weights are found by alternating two steps: the multiplicative
update w_i <- w_i d_i(w) / p, and a "vertex exchange" that moves the
best amount of weight from the support point with the smallest d_i to
the candidate with the largest d_i (the determinant after the move is
a quadratic in the amount, by the matrix determinant lemma, and its
maximum over the allowed amounts, which include none, is taken). The
search stops when max_i d_i <= p (1 + tol), so the returned weights
have efficiency at least 1 / (1 + tol); the stopping test does not
rely on how the search got there.
"""
from __future__ import annotations

import numpy as np

from .model import Model, _settings
from .plan import _slogdets_with
from .stats import SINGULAR_MSG, check_sigmas, invert_information

__all__ = ["design_weights", "design_efficiency"]


def _scaled_rows(model, theta, candidates, sigmas):
    """The rows g_i = J_i / sigma_i (unscaled), the same rows divided by
    the root-mean-square of each column (unit-free; this multiplies every
    determinant by one constant and leaves every d_i unchanged), and the
    column scale. Refuses candidates that cannot identify the
    parameters, as `design` does."""
    if not isinstance(model, Model):
        raise ValueError("model must be a labplan Model")
    x = _settings(candidates)
    n, p = x.shape[0], model.n_params
    sig = check_sigmas(sigmas, n)
    w = np.ones(n) if sig is None else 1.0 / sig
    theta = np.asarray(theta, dtype=float).ravel()
    rows = model.jacobian(theta, x) * w[:, None]
    ok = n >= p and invert_information(rows.T @ rows,
                                       model.param_names)[0]
    if not ok:
        raise ValueError("even the full candidate list is not "
                         "identifiable: " + SINGULAR_MSG)
    scale = np.sqrt(np.mean(rows * rows, axis=0))
    return rows, rows / scale, scale


def _inverse_and_d(rs, w):
    m = rs.T @ (w[:, None] * rs)
    minv = np.linalg.inv(m)
    minv = 0.5 * (minv + minv.T)
    d = np.einsum("ij,jk,ik->i", rs, minv, rs)
    return minv, d


def _check_tol(tol, max_iter):
    try:
        t = float(tol)
    except (TypeError, ValueError):
        raise ValueError("tol must be a finite number > 0") from None
    if isinstance(tol, bool) or not (np.isfinite(t) and t > 0.0):
        raise ValueError("tol must be a finite number > 0")
    return t, _whole(max_iter, "max_iter", 1)


def _whole(value, name, least):
    """A whole number >= least, or a ValueError naming `name`."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = np.nan
    if isinstance(value, bool) or not np.isfinite(v) or v != int(v) \
            or v < least:
        raise ValueError(f"{name} must be a whole number of at least "
                         f"{least}; got {value!r}")
    return int(v)


def _best_weights(rs, tol, max_iter, n_exchange=50):
    """Weights with max_i d_i <= p (1 + tol); see the module docstring.
    Returns (weights, d, number of outer iterations)."""
    n, p = rs.shape
    w = np.full(n, 1.0 / n)
    for it in range(1, max_iter + 1):
        minv, d = _inverse_and_d(rs, w)
        if float(np.max(d)) <= p * (1.0 + tol):
            return w, d, it
        # multiplicative step; sum_i w_i d_i = p keeps the sum at 1
        w = w * d / p
        w = w / np.sum(w)
        minv, d = _inverse_and_d(rs, w)
        for _ in range(n_exchange):
            j = int(np.argmax(d))
            support = np.flatnonzero(w > 0.0)
            k = int(support[np.argmin(d[support])])
            if d[j] <= d[k]:
                break
            u_j = minv @ rs[j]
            d_jk = float(rs[k] @ u_j)
            # det after moving t from k to j, over det before:
            # (1 + t d_j)(1 - t d_k) + t^2 d_jk^2; its maximum
            den = 2.0 * (d[j] * d[k] - d_jk * d_jk)
            t = (d[j] - d[k]) / den if den > 0.0 else w[k]
            t = min(t, w[k])
            if not t > 0.0:
                break
            # the two rank-one updates of M^-1 and of every d_i
            c = rs @ u_j
            minv = minv - t * np.outer(u_j, u_j) / (1.0 + t * d[j])
            d = d - t * c * c / (1.0 + t * d[j])
            u_k = minv @ rs[k]
            keep = 1.0 - t * d[k]
            if not keep > 1e-12:
                break           # recomputed from scratch next round
            c = rs @ u_k
            minv = minv + t * np.outer(u_k, u_k) / keep
            d = d + t * c * c / keep
            w[j] += t
            w[k] = 0.0 if t == w[k] else w[k] - t
    minv, d = _inverse_and_d(rs, w)
    raise RuntimeError(
        f"design_weights did not reach tol = {tol:g} within max_iter = "
        f"{max_iter} rounds (the weights found have a D-efficiency of "
        f"at least {rs.shape[1] / float(np.max(d)):.6g}); raise max_iter "
        "or tol")


def _check_counts(counts, n):
    c = np.asarray(counts)
    if c.shape != (n,):
        raise ValueError(f"counts must be {n} whole numbers, one per "
                         f"candidate; got shape {c.shape}")
    if c.dtype == bool:
        raise ValueError("counts must be whole numbers, not True/False")
    cf = c.astype(float)
    if not np.all(np.isfinite(cf)) or np.any(cf != np.round(cf)) \
            or np.any(cf < 0.0):
        raise ValueError("counts must be whole numbers >= 0")
    if np.sum(cf) < 1:
        raise ValueError("counts must contain at least one measurement")
    return cf.astype(np.int64)


def _logdet(m):
    sign, val = np.linalg.slogdet(m)
    return float(val) if sign > 0 else -np.inf


def _round_to_counts(rs, w, n_total):
    """Whole numbers of measurements, summing to n_total, from the
    weights: floor(n_total w_i) first, then one measurement at a time
    where it increases the determinant most (the greedy rule of
    `design`, repeats allowed), then single moves of one measurement
    from one candidate to another while one increases the determinant
    (the exchange of `design`, repeats allowed)."""
    n, p = rs.shape
    counts = np.floor(n_total * w).astype(np.int64)
    eps = 1e-12 * float(np.max(np.sum(rs * rs, axis=1)))
    fs = eps * np.eye(p) + rs.T @ (counts[:, None] * rs)
    idx = np.arange(n)
    while int(np.sum(counts)) < n_total:
        _, logdets = _slogdets_with(fs, rs, idx)
        j = int(np.argmax(logdets))
        counts[j] += 1
        fs = fs + np.outer(rs[j], rs[j])
    f = rs.T @ (counts[:, None] * rs)
    cur = _logdet(f)
    for _ in range(100 * n_total):
        if not np.isfinite(cur):
            break
        finv = np.linalg.inv(f)
        dv = np.einsum("ij,jk,ik->i", rs, finv, rs)
        src = np.flatnonzero(counts > 0)
        cross = (rs[src] @ finv) @ rs.T           # (support, n)
        # det(F - g_i g_i^T + g_j g_j^T) / det F, by the matrix
        # determinant lemma
        ratio = (1.0 - dv[src])[:, None] * (1.0 + dv)[None, :] \
            + cross ** 2
        ratio[np.arange(src.size), src] = 1.0
        a, b = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        if not ratio[a, b] > 1.0 + 1e-10:
            break
        counts[src[a]] -= 1
        counts[b] += 1
        f = rs.T @ (counts[:, None] * rs)
        cur = _logdet(f)
    return counts


def _efficiency(rs, counts, m_best_logdet, d_best_max):
    """Bounds on the D-efficiency of the design with these counts, from
    the scaled rows; see the module docstring. A design that cannot
    identify the parameters (by the rule of `information`) gets 0."""
    p = rs.shape[1]
    total = float(np.sum(counts))
    m = rs.T @ ((counts / total)[:, None] * rs)
    ld = _logdet(m)
    if not np.isfinite(ld) or not invert_information(m, range(p))[0]:
        return 0.0, 0.0, np.inf
    ratio = float(np.exp((ld - m_best_logdet) / p))
    minv = np.linalg.inv(m)
    d_max = float(np.max(np.einsum("ij,jk,ik->i", rs, minv, rs)))
    low = max(p / d_max, ratio * p / d_best_max)
    high = min(1.0, ratio)
    return min(low, high), high, d_max


# --------------------------------------------------------------------
# criteria other than the determinant (new in 0.11.0)
# --------------------------------------------------------------------
#
# For a positive semidefinite p x p matrix L, the L-criterion of
# weights w is psi(w) = trace(L M(w)^-1): with L = I the sum of the
# parameter variances (A), with L = c c^T the variance of c^T theta (c),
# with L the average of f f^T over prediction settings the average
# variance of the predicted reading there (I), each for one measurement
# spread by the weights. Its "variance function" is
# d_i(w) = g_i^T M^-1 L M^-1 g_i, with sum_i w_i d_i = psi.
#
# Bound used, a short calculation (the general equivalence theorem in
# the form of F. Pukelsheim, Optimal Design of Experiments, SIAM (2006),
# chapter 7): psi is convex and psi(t N) = psi(N) / t, so for the best
# weights w* and any t > 0, psi(w*) / t = psi(t M*) >= psi(M) +
# trace(-M^-1 L M^-1 (t M* - M)) = 2 psi(w) - t sum_i w*_i d_i(w) >=
# 2 psi(w) - t max_i d_i(w); with t = psi(w) / max_i d_i(w) this gives
# psi(w*) >= psi(w)^2 / max_i d_i(w). The efficiency psi(w*) / psi(w) of
# w is therefore at least psi(w) / max_i d_i(w), and it is 1 exactly
# when max_i d_i = psi. The search stops when max_i d_i <= psi (1 + tol).
#
# Search: the multiplicative step w_i <- w_i sqrt(d_i / psi) (normalized),
# then vertex exchanges that move weight from the support point with the
# smallest d_i to the candidate with the largest; the change of psi for
# moving t is a ratio of two quadratics in t (Woodbury's identity for the
# rank-two change of M), so the best t in [0, w_k] is found in closed form.

_CRITERIA = ("D", "A", "c", "I", "L")


def _l_matrix(model, theta, criterion, c, L, prediction_settings,
              candidates, scale):
    p = model.n_params
    if criterion == "A":
        lm = np.eye(p)
    elif criterion == "c":
        if c is None:
            raise ValueError("criterion 'c' needs c, the coefficients of "
                             "the combination c^T theta (one per "
                             "parameter)")
        cv = np.asarray(c, dtype=float).ravel()
        if cv.size != p or not np.all(np.isfinite(cv)) or not np.any(cv):
            raise ValueError(f"c must be {p} finite numbers, not all 0")
        lm = np.outer(cv, cv)
    elif criterion == "I":
        xp = _settings(candidates if prediction_settings is None
                       else prediction_settings)
        f = model.jacobian(np.asarray(theta, dtype=float).ravel(), xp)
        lm = f.T @ f / f.shape[0]
    else:
        if L is None:
            raise ValueError("criterion 'L' needs the matrix L")
        lm = np.asarray(L, dtype=float)
        if lm.shape != (p, p) or not np.all(np.isfinite(lm)):
            raise ValueError(f"L must be a finite {p} x {p} matrix")
        if not np.allclose(lm, lm.T, rtol=1e-12,
                           atol=1e-14 * float(np.max(np.abs(lm)) or 1.0)):
            raise ValueError("L must be symmetric")
        ev = np.linalg.eigvalsh(0.5 * (lm + lm.T))
        if ev[-1] <= 0 or ev[0] < -1e-12 * ev[-1]:
            raise ValueError("L must be positive semidefinite and not 0")
    lm = 0.5 * (lm + lm.T)
    return lm, lm / np.outer(scale, scale)


def _l_state(rs, w, ls):
    m = rs.T @ (w[:, None] * rs)
    minv = np.linalg.inv(m)
    minv = 0.5 * (minv + minv.T)
    b = minv @ ls @ minv
    d = np.einsum("ij,jk,ik->i", rs, b, rs)
    return minv, b, d, float(np.trace(ls @ minv))


def _l_move(minv, b, gj, gk, wk):
    """The best amount t in (0, wk] to move from candidate k to j, and
    the change of psi it gives (0, 0 if no move lowers psi)."""
    u = minv @ gj
    v = minv @ gk
    a00, a11, a01 = float(gj @ u), float(gk @ v), float(gj @ v)
    q00, q11, q01 = float(gj @ b @ gj), float(gk @ b @ gk), \
        float(gj @ b @ gk)
    a1 = q11 - q00
    a2 = a11 * q00 + a00 * q11 - 2.0 * a01 * q01
    b1 = a11 - a00
    b2 = a00 * a11 - a01 * a01

    def den(t):                     # det(M') / det(M) > 0
        return 1.0 - b1 * t - b2 * t * t
    cands = [wk]
    qa, qb, qc = a1 * b2 - a2 * b1, 2.0 * a2, a1
    if abs(qa) > 1e-300:
        disc = qb * qb - 4.0 * qa * qc
        if disc >= 0.0:
            sd = np.sqrt(disc)
            cands += [(-qb + sd) / (2.0 * qa), (-qb - sd) / (2.0 * qa)]
    elif abs(qb) > 1e-300:
        cands.append(-qc / qb)
    best = (0.0, 0.0)
    for t in cands:
        if not (0.0 < t <= wk) or den(t) <= 1e-10:
            continue
        dh = (a1 * t + a2 * t * t) / den(t)
        if dh < best[0]:
            best = (dh, float(t))
    return best


def _best_l_weights(rs, ls, tol, max_iter):
    n, p = rs.shape
    w = np.full(n, 1.0 / n)
    best_gap, stall = np.inf, 0
    for it in range(1, max_iter + 1):
        minv, b, d, psi = _l_state(rs, w, ls)
        gap = float(np.max(d)) / psi - 1.0
        if gap <= tol:
            return w, d, psi, it
        # stop early when rounding, not the search, limits the gap
        if gap < best_gap * (1.0 - 1e-3):
            best_gap, stall = gap, 0
        else:
            stall += 1
            if stall >= 200 and gap < 1e-8:
                raise RuntimeError(
                    f"design_weights cannot reach tol = {tol:g} in "
                    f"floating point here: the weights found have an "
                    f"efficiency of at least {1.0 / (1.0 + gap):.12g}; "
                    "use tol >= 1e-8")
        w = w * np.sqrt(d / psi)
        w = w / np.sum(w)
        minv, b, d, psi = _l_state(rs, w, ls)
        for _ in range(max(50, n)):
            j = int(np.argmax(d))
            sup = np.flatnonzero(w > 0.0)
            k = int(sup[np.argmin(d[sup])])
            if not d[j] > d[k]:
                break
            dh, t = _l_move(minv, b, rs[j], rs[k], float(w[k]))
            if not dh < 0.0:
                break
            w[j] += t
            w[k] = 0.0 if t >= w[k] else w[k] - t
            minv, b, d, psi = _l_state(rs, w, ls)
    minv, b, d, psi = _l_state(rs, w, ls)
    raise RuntimeError(
        f"design_weights did not reach tol = {tol:g} within max_iter = "
        f"{max_iter} rounds (the weights found have an efficiency of at "
        f"least {psi / float(np.max(d)):.6g}); raise max_iter or tol")


def _l_value(rs, counts, ls):
    """psi of a design with these counts (per measurement), allowing a
    singular information matrix when L only needs what it measures;
    inf when the design cannot estimate what L asks for."""
    total = float(np.sum(counts))
    m = rs.T @ ((counts / total)[:, None] * rs)
    mp = np.linalg.pinv(m, rcond=1e-12, hermitian=True)
    scale = max(1.0, float(np.max(np.abs(ls))))
    if not np.allclose(m @ mp @ ls, ls, rtol=1e-8, atol=1e-8 * scale):
        return np.inf
    return float(np.trace(ls @ mp))


def _round_l(rs, w, ls, n_total):
    n, p = rs.shape
    counts = np.floor(n_total * w).astype(np.int64)
    ridge = 1e-10 * float(np.max(np.sum(rs * rs, axis=1)))
    while int(np.sum(counts)) < n_total:
        m = ridge * np.eye(p) + rs.T @ (counts[:, None] * rs)
        minv = np.linalg.inv(m)
        b = minv @ ls @ minv
        # the decrease of trace(L M^-1) from adding one reading at i
        gain = np.einsum("ij,jk,ik->i", rs, b, rs) / \
            (1.0 + np.einsum("ij,jk,ik->i", rs, minv, rs))
        counts[int(np.argmax(gain))] += 1
    cur = _l_value(rs, counts, ls)
    for _ in range(100 * n_total):
        best = (cur, None)
        for a in np.flatnonzero(counts > 0):
            counts[a] -= 1
            for bb in np.flatnonzero(w > 0):
                if bb == a:
                    continue
                counts[bb] += 1
                v = _l_value(rs, counts, ls)
                if v < best[0] * (1.0 - 1e-12):
                    best = (v, (a, bb))
                counts[bb] -= 1
            counts[a] += 1
        if best[1] is None:
            break
        a, bb = best[1]
        counts[a] -= 1
        counts[bb] += 1
        cur = best[0]
    return counts, cur


def design_weights(model: Model, theta, candidates, sigmas=None, *,
                   n_total=None, tol: float = 1e-6,
                   max_iter: int = 10000, criterion: str = "D", c=None,
                   L=None, prediction_settings=None) -> dict:
    """The best share of the measurements for each candidate setting,
    repeats allowed (D-optimal weights; new in 0.6.0).

    model, theta, candidates, sigmas : as for `design`: the model, the
        working point, the (n, d) candidate settings and their expected
        reading errors (one number or one per candidate; without them,
        per unit reading error).
    n_total : optional whole number of measurements (at least the
        number of parameters). The result then also has `counts`.
    tol : the search stops when the largest d_i is at most
        p (1 + tol), which proves an efficiency of at least
        1 / (1 + tol) (default 1e-6).
    max_iter : largest number of rounds of the search; it raises a
        RuntimeError (with the efficiency reached) if that is not
        enough.

    Returns a dictionary:

    weights : (n,) shares that add up to 1, in candidate order. On a
        fine grid of candidates the share of one best setting can be
        split between neighboring candidates.
    max_variance : the largest d_i at these weights (p at the best
        weights; see the module docstring).
    efficiency_bound : p / max_variance, a proven lower bound on the
        D-efficiency of the weights (at least 1 / (1 + tol)).
    fisher, identifiable, condition_number, sigma, cov : as returned by
        `information`, for the information per measurement M(w). So
        `sigma` holds the error bars for ONE measurement spread by the
        weights, N measurements give sigma / sqrt(N), and the result
        can be passed to `repeats_for`, whose `r` is then the total
        number of measurements.
    n_iter : rounds of the search.

    With n_total, also:

    counts : (n,) whole numbers of measurements per candidate that add
        up to n_total: the weights times n_total rounded down, the rest
        added one at a time where it helps most, then improved by
        moving single measurements while that helps. The rounding is
        not proven best; its efficiency is bounded instead:
    counts_efficiency_low, counts_efficiency_high : proven bounds on the
        D-efficiency of `counts` against the best weights (see
        `design_efficiency`).

    Since 0.11.0 other criteria (`criterion`), each the trace of
    L M^-1 for a matrix L (see the comment above `_CRITERIA` in the
    source):

    "D" : the determinant (the default, as before).
    "A" : the sum of the parameter variances (L = I; it depends on the
        units of the parameters, so use it when they share units, or
        give your own L).
    "c" : the variance of one combination c^T theta, with `c` one
        number per parameter (c = [0, 1, 0] for the second parameter
        alone). The best design can have fewer settings than
        parameters; it then cannot give the other parameters at all.
    "I" : the average variance of the predicted reading over
        `prediction_settings` (default: the candidates), the settings
        where you will use the calibrated model.
    "L" : trace(L M^-1) for your own positive semidefinite `L`.

    For these the result has `criterion_value` (psi, the criterion for
    one measurement spread by the weights; N measurements give psi/N),
    `max_variance` (the largest d_i) and `efficiency_bound`
    psi / max_variance, a proven lower bound on the efficiency
    psi* / psi (at least 1 / (1 + tol)); with n_total also `counts`
    and `counts_efficiency_low`/`high` bounds on psi* / psi(counts).

    Refuses, as `design` does, candidates that even all together
    cannot identify the parameters.
    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}")
    t, it_max = _check_tol(tol, max_iter)
    rows, rs, scale = _scaled_rows(model, theta, candidates, sigmas)
    n, p = rs.shape
    if criterion != "D":
        return _design_weights_l(model, theta, candidates, criterion, c,
                                 L, prediction_settings, rows, rs, scale,
                                 t, it_max, n_total)
    if n_total is not None:
        n_total = _whole(n_total, "n_total (at least the number of "
                         "parameters)", p)
    w, d, n_iter = _best_weights(rs, t, it_max)
    d_max = float(np.max(d))
    fisher = rows.T @ (w[:, None] * rows)
    ok, cond, cov, sigma = invert_information(fisher, model.param_names)
    # p / d_max cannot exceed 1 except by rounding (sum w d = p)
    out = {"weights": w, "max_variance": d_max,
           "efficiency_bound": min(1.0, p / d_max), "fisher": fisher,
           "identifiable": ok, "condition_number": cond, "sigma": sigma,
           "cov": cov, "n_iter": n_iter}
    if n_total is not None:
        counts = _round_to_counts(rs, w, n_total)
        best_ld = _logdet(rs.T @ (w[:, None] * rs))
        low, high, _ = _efficiency(rs, counts, best_ld, d_max)
        out["counts"] = counts
        out["counts_efficiency_low"] = low
        out["counts_efficiency_high"] = high
    return out


def _design_weights_l(model, theta, candidates, criterion, c, L,
                      prediction_settings, rows, rs, scale, t, it_max,
                      n_total):
    n, p = rs.shape
    if n_total is not None:
        n_total = _whole(n_total, "n_total", 1)
    lm, ls = _l_matrix(model, theta, criterion, c, L,
                       prediction_settings, candidates, scale)
    w, d, psi, n_iter = _best_l_weights(rs, ls, t, it_max)
    d_max = float(np.max(d))
    fisher = rows.T @ (w[:, None] * rows)
    ok, cond, cov, sigma = invert_information(fisher, model.param_names)
    out = {"weights": w, "criterion": criterion, "criterion_value": psi,
           "L": lm, "max_variance": d_max,
           "efficiency_bound": min(1.0, psi / d_max), "fisher": fisher,
           "identifiable": ok, "condition_number": cond, "sigma": sigma,
           "cov": cov, "n_iter": n_iter}
    if n_total is not None:
        counts, pc = _round_l(rs, w, ls, n_total)
        out["counts"] = counts
        if np.isfinite(pc):
            out["counts_efficiency_low"] = min(1.0, psi * psi / d_max / pc)
            out["counts_efficiency_high"] = min(1.0, psi / pc)
        else:
            out["counts_efficiency_low"] = out["counts_efficiency_high"] \
                = 0.0
    return out


def design_efficiency(model: Model, theta, candidates, counts,
                      sigmas=None, *, tol: float = 1e-6,
                      max_iter: int = 10000, criterion: str = "D",
                      c=None, L=None, prediction_settings=None) -> dict:
    """How close a design comes to the best one over the same
    candidates: proven bounds on its D-efficiency (new in 0.6.0).

    model, theta, candidates, sigmas : as for `design_weights`.
    counts : (n,) whole numbers, the number of measurements at each
        candidate. For the picks of `design`, use
        `np.bincount(result["indices"], minlength=len(candidates))`.
        A setting of your own that is not among the candidates can be
        appended to them (with its count); the comparison is then with
        the best design on the enlarged list.
    tol, max_iter : for the best weights, as in `design_weights`.

    Returns a dictionary:

    efficiency_low, efficiency_high : proven bounds on the D-efficiency
        (det M / det M*)^(1/p) of the design, with M its information per
        measurement and M* that of the best weights on these
        candidates: low is the larger of p / max_variance (which needs
        no knowledge of the best design) and the ratio to the computed
        best weights times their own bound; high is the ratio to the
        computed best weights (at most 1). Both are 0 for a design that
        cannot identify the parameters. A design with efficiency eff
        needs 1/eff times as many measurements as the best one to make
        the determinant as large.
    max_variance : the largest d_i of the design (p if it is a best
        design, larger otherwise).
    n_total : the number of measurements in the design.
    fisher, identifiable, condition_number, sigma, cov : as returned by
        `information` for the design with these counts (so it can be
        passed to `repeats_for`, whose `r` is then the number of
        repeats of the whole design).
    best : the result of `design_weights` for the same candidates.

    Since 0.11.0 `criterion`, `c`, `L` and `prediction_settings` choose
    another criterion, as in `design_weights`; the efficiency is then
    psi* / psi(design), its bounds come from the best weights (low:
    their psi^2 / max_variance over the design's psi; high: their psi
    over the design's psi), and `criterion_value` is the design's psi
    per measurement (inf if it cannot estimate what the criterion asks
    for, which gives efficiency 0).
    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}")
    rows, rs, scale = _scaled_rows(model, theta, candidates, sigmas)
    counts = _check_counts(counts, rs.shape[0])
    if criterion != "D":
        best = design_weights(model, theta, candidates, sigmas, tol=tol,
                              max_iter=max_iter, criterion=criterion,
                              c=c, L=L,
                              prediction_settings=prediction_settings)
        _, ls = _l_matrix(model, theta, criterion, c, L,
                          prediction_settings, candidates, scale)
        pc = _l_value(rs, counts, ls)
        psi, dmax = best["criterion_value"], best["max_variance"]
        low = min(1.0, psi * psi / dmax / pc) if np.isfinite(pc) else 0.0
        high = min(1.0, psi / pc) if np.isfinite(pc) else 0.0
        fisher = rows.T @ (counts[:, None] * rows)
        ok, cond, cov, sigma = invert_information(fisher,
                                                  model.param_names)
        return {"efficiency_low": low, "efficiency_high": high,
                "criterion_value": pc, "n_total": int(np.sum(counts)),
                "fisher": fisher, "identifiable": ok,
                "condition_number": cond, "sigma": sigma, "cov": cov,
                "best": best}
    best = design_weights(model, theta, candidates, sigmas, tol=tol,
                          max_iter=max_iter)
    best_ld = _logdet(rs.T @ (best["weights"][:, None] * rs))
    low, high, d_max = _efficiency(rs, counts, best_ld,
                                   best["max_variance"])
    fisher = rows.T @ (counts[:, None] * rows)
    ok, cond, cov, sigma = invert_information(fisher, model.param_names)
    return {"efficiency_low": low, "efficiency_high": high,
            "max_variance": d_max, "n_total": int(np.sum(counts)),
            "fisher": fisher, "identifiable": ok,
            "condition_number": cond, "sigma": sigma, "cov": cov,
            "best": best}
