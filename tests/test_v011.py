"""Tests for 0.11.0: correlated reading errors, bounds, fixed parameters,
robust losses, profile-likelihood intervals, the incomplete beta and t
quantile, and design criteria other than the determinant. Each claim is
pinned to a closed form, an exact identity, a brute-force computation in
the test, or a seeded simulation; SciPy, when installed, is a second
independent check."""
import math

import numpy as np
import pytest

import labplan as lp
from labplan.stats import beta_regularized, student_t_quantile

LINE = lp.Model("line", lambda th, x: th[0] + th[1] * x[:, 0], ("a", "b"),
                "straight line y = a + b x",
                jac=lambda th, x: np.c_[np.ones(len(x)), x[:, 0]])


def _decay(th, x):
    return th[0] * np.exp(-th[1] * x[:, 0]) + th[2]


DECAY = lp.Model("decay", _decay, ("A", "k", "c"),
                 "exponential decay with an offset")


def _poly(deg):
    return lp.Model(
        f"poly{deg}", lambda th, x: np.vander(x[:, 0], deg + 1,
                                              increasing=True) @ th,
        tuple(f"p{i}" for i in range(deg + 1)), "polynomial of one degree",
        jac=lambda th, x: np.vander(x[:, 0], deg + 1, increasing=True))


# ------------------------------------------------------------------
# correlated reading errors
# ------------------------------------------------------------------

def _drift_cov(t, white=0.01, drift=0.02, length=1.0):
    return white ** 2 * np.eye(t.size) + drift ** 2 * np.exp(
        -np.abs(t[:, None] - t[None, :]) / length)


def test_reading_cov_is_generalized_least_squares():
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 3.0, 20)
    C = _drift_cov(t)
    y = 1.0 + 2.0 * t + np.linalg.cholesky(C) @ rng.normal(size=t.size)
    r = lp.fit(LINE, t, y, [0.0, 0.0], reading_cov=C)
    X = np.c_[np.ones_like(t), t]
    Ci = np.linalg.inv(C)
    cov = np.linalg.inv(X.T @ Ci @ X)
    theta = cov @ X.T @ Ci @ y
    assert np.allclose(r.theta, theta, rtol=0, atol=1e-10)
    assert np.allclose(r.cov, cov, rtol=1e-9)
    res = y - X @ theta
    assert abs(r.chi2 - res @ Ci @ res) < 1e-9 and r.chi2_dof == 18
    # the plan promises exactly the fit's error bars
    plan = lp.information(LINE, r.theta, t, reading_cov=C)
    assert np.allclose(plan["cov"], r.cov, rtol=1e-9)
    # a diagonal covariance is the ordinary weighted fit
    s = np.linspace(0.05, 0.2, t.size)
    a = lp.fit(LINE, t, y, [0.0, 0.0], reading_cov=np.diag(s ** 2))
    b = lp.fit(LINE, t, y, [0.0, 0.0], sigmas=s)
    assert np.allclose(a.theta, b.theta, atol=1e-12)
    assert np.allclose(a.cov, b.cov, rtol=1e-10)
    assert abs(a.chi2 - b.chi2) < 1e-9


def test_reading_cov_against_scipy_curve_fit():
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit
    rng = np.random.default_rng(11)
    t = np.linspace(0.0, 3.0, 25)
    C = _drift_cov(t)
    y = 2 * np.exp(-1.3 * t) + 0.5 + np.linalg.cholesky(C) @ \
        rng.normal(size=t.size)
    r = lp.fit(DECAY, t, y, [1.0, 1.0, 0.0], reading_cov=C)
    p, pc = curve_fit(lambda x, A, k, c: A * np.exp(-k * x) + c, t, y,
                      p0=[1.0, 1.0, 0.0], sigma=C, absolute_sigma=True,
                      ftol=1e-15, xtol=1e-15, gtol=1e-15)
    err = np.sqrt(np.diag(pc))
    assert np.all(np.abs(r.theta - p) < 1e-5 * err)
    assert np.allclose(np.sqrt(np.diag(r.cov)), err, rtol=1e-6)


def test_reading_cov_refusals():
    t = np.linspace(0, 1, 5)
    y = t.copy()
    with pytest.raises(ValueError, match="positive definite"):
        lp.fit(LINE, t, y, [0, 0], reading_cov=np.ones((5, 5)))
    with pytest.raises(ValueError, match="5 x 5"):
        lp.fit(LINE, t, y, [0, 0], reading_cov=np.eye(4))
    with pytest.raises(ValueError, match="symmetric"):
        c = np.eye(5)
        c[0, 1] = 0.5
        lp.fit(LINE, t, y, [0, 0], reading_cov=c)
    with pytest.raises(ValueError, match="not both"):
        lp.fit(LINE, t, y, [0, 0], sigmas=1.0, reading_cov=np.eye(5))


# ------------------------------------------------------------------
# fixed parameters and bounds
# ------------------------------------------------------------------

def _decay_data(seed=2, n=25, noise=0.05):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 3.0, n)
    return t, 2 * np.exp(-1.3 * t) + 0.5 + rng.normal(0, noise, n)


def test_fixed_equals_the_reduced_model():
    t, y = _decay_data()
    rf = lp.fit(DECAY, t, y, [1.0, 1.0, 0.5], sigmas=0.05,
                fixed={"c": 0.5})
    red = lp.Model("reduced", lambda th, x: th[0] * np.exp(-th[1] * x[:, 0])
                   + 0.5, ("A", "k"), "exponential decay, offset 0.5")
    r2 = lp.fit(red, t, y, [1.0, 1.0], sigmas=0.05)
    assert np.allclose(rf.theta[:2], r2.theta, atol=1e-12)
    assert np.allclose(rf.cov[:2, :2], r2.cov, rtol=1e-10)
    assert rf.theta[2] == 0.5 and rf.sigma["c"] == 0.0
    assert rf.chi2_dof == r2.chi2_dof == 23 and rf.fixed == ("c",)
    with pytest.raises(ValueError, match="unknown parameter"):
        lp.fit(DECAY, t, y, [1, 1, 0.5], fixed={"q": 1.0})
    with pytest.raises(ValueError, match="nothing to fit"):
        lp.fit(DECAY, t, y, [1, 1, 0.5],
               fixed={"A": 1.0, "k": 1.0, "c": 0.5})


def test_bounds_active_and_inactive():
    t, y = _decay_data()
    # the offset wants to be near 0.5; a bound at 0.6 holds it there,
    # which is the fit with c fixed at 0.6
    rb = lp.fit(DECAY, t, y, [1.0, 1.0, 0.6], sigmas=0.05,
                bounds={"c": (0.6, 2.0)})
    rf = lp.fit(DECAY, t, y, [1.0, 1.0, 0.6], sigmas=0.05,
                fixed={"c": 0.6})
    assert rb.at_bound == ("c",) and rb.theta[2] == 0.6
    assert np.allclose(rb.theta, rf.theta, atol=1e-9)
    assert np.allclose(rb.cov, rf.cov, rtol=1e-6, atol=1e-14)
    # a bound that is not reached changes nothing
    ru = lp.fit(DECAY, t, y, [1.0, 1.0, 0.0], sigmas=0.05)
    rl = lp.fit(DECAY, t, y, [1.0, 1.0, 0.0], sigmas=0.05,
                bounds=([0, 0, -5], [10, 10, 5]))
    assert rl.at_bound == ()
    assert np.allclose(ru.theta, rl.theta, atol=1e-9)
    with pytest.raises(ValueError, match="within"):
        lp.fit(DECAY, t, y, [1.0, 1.0, 0.0], bounds={"c": (0.6, 2.0)})
    with pytest.raises(ValueError, match="low < high"):
        lp.fit(DECAY, t, y, [1.0, 1.0, 0.0], bounds={"c": (2.0, 0.6)})


def test_bounds_against_scipy():
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    t, y = _decay_data(seed=4)
    lo, hi = [0.0, 1.4, -1.0], [5.0, 3.0, 1.0]
    rb = lp.fit(DECAY, t, y, [1.0, 2.0, 0.0], sigmas=0.05,
                bounds=(lo, hi))
    ls = least_squares(lambda th: (_decay(th, t[:, None]) - y) / 0.05,
                       [1.0, 2.0, 0.0], bounds=(lo, hi), xtol=1e-15,
                       ftol=1e-15, gtol=1e-15)
    assert np.allclose(rb.theta, ls.x, atol=1e-7)


# ------------------------------------------------------------------
# robust losses
# ------------------------------------------------------------------

def test_huber_with_wide_scale_is_least_squares():
    t, y = _decay_data()
    a = lp.fit(DECAY, t, y, [1, 1, 0], sigmas=0.05)
    b = lp.fit(DECAY, t, y, [1, 1, 0], sigmas=0.05, loss="huber",
               f_scale=1e3)
    assert np.allclose(a.theta, b.theta, atol=1e-9)
    # with no residual beyond f_scale the sandwich becomes the
    # heteroscedasticity-robust form, here within 25 % of the usual one
    assert np.all(np.abs(np.sqrt(np.diag(b.cov)) /
                         np.sqrt(np.diag(a.cov)) - 1) < 0.25)
    with pytest.raises(ValueError, match="robust fit"):
        lp.goodness_of_fit(b)
    with pytest.raises(ValueError, match="loss must be"):
        lp.fit(DECAY, t, y, [1, 1, 0], loss="l1")
    with pytest.raises(ValueError, match="f_scale"):
        lp.fit(DECAY, t, y, [1, 1, 0], loss="huber", f_scale=0)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_robust_minimum_matches_scipy(loss):
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    t, y = _decay_data(seed=3)
    y = y.copy()
    y[[3, 10, 17]] += [0.8, -0.6, 1.0]
    r = lp.fit(DECAY, t, y, [1, 1, 0], sigmas=0.05, loss=loss,
               f_scale=2.0)
    ls = least_squares(lambda th: (_decay(th, t[:, None]) - y) / 0.05,
                       [1, 1, 0], loss=loss, f_scale=2.0, xtol=1e-15,
                       ftol=1e-15, gtol=1e-15)
    err = np.array(list(r.sigma.values()))
    assert np.all(np.abs(r.theta - ls.x) < 1e-5 * err)


def test_robust_error_bars_by_simulation():
    """Huber and soft_l1 on a line with 10 % of the readings ten times
    noisier: the reported (sandwich) error bars match the scatter of the
    estimates within 8 %, and the robust fit scatters far less than least
    squares."""
    rng = np.random.default_rng(5)
    x = np.linspace(0, 1, 40)
    for loss, fs in (("huber", 1.345), ("soft_l1", 1.0)):
        est, sd, ls_est = [], [], []
        for _ in range(500):
            e = rng.normal(0, 1, 40)
            e[rng.random(40) < 0.1] *= 10
            y = 1 + 2 * x + e
            r = lp.fit(LINE, x, y, [0, 0], sigmas=1.0, loss=loss,
                       f_scale=fs)
            est.append(r.theta)
            sd.append(np.sqrt(np.diag(r.cov)))
            ls_est.append(lp.fit(LINE, x, y, [0, 0], sigmas=1.0).theta)
        est, sd = np.array(est), np.array(sd)
        ratio = est.std(0) / sd.mean(0)
        assert np.all(np.abs(ratio - 1) < 0.08), (loss, ratio)
        assert np.all(est.std(0) < 0.5 * np.array(ls_est).std(0))


# ------------------------------------------------------------------
# incomplete beta and Student's t
# ------------------------------------------------------------------

def test_incomplete_beta_closed_forms():
    for x in (1e-8, 0.1, 0.37, 0.5, 0.9, 1 - 1e-9):
        assert abs(beta_regularized(1, 1, x)[0] - x) < 1e-15
        for a in (0.3, 2.5, 7.0):
            assert abs(beta_regularized(a, 1, x)[0] - x ** a) \
                < 1e-13 * max(x ** a, 1e-300) + 1e-300
            v = beta_regularized(1, a, x)[1]
            assert abs(v - (1 - x) ** a) < 1e-12 * (1 - x) ** a
    # symmetry I_x(a, b) = 1 - I_(1-x)(b, a)
    for a, b, x in ((0.4, 3.0, 0.2), (5.0, 0.7, 0.9), (30, 40, 0.45)):
        p, q = beta_regularized(a, b, x)
        assert abs(p - beta_regularized(b, a, 1 - x)[1]) < 1e-14
        assert abs(p + q - 1) < 1e-15


def test_student_t_quantile_closed_forms():
    for q in (0.6, 0.84, 0.975, 0.9995, 1e-7):
        # one degree of freedom: Cauchy, tan(pi (q - 1/2))
        assert abs(student_t_quantile(q, 1) - math.tan(math.pi * (q - 0.5))) \
            < 1e-9 * abs(math.tan(math.pi * (q - 0.5)))
        # two: (2q - 1) sqrt(2 / (4 q (1 - q)))
        t2 = (2 * q - 1) * math.sqrt(2 / (4 * q * (1 - q)))
        assert abs(student_t_quantile(q, 2) - t2) < 1e-9 * abs(t2)
    # infinite degrees of freedom: the normal quantile
    assert abs(student_t_quantile(0.975, math.inf) - 1.959963984540054) \
        < 1e-12
    assert student_t_quantile(0.5, 7) == 0.0


def test_beta_and_t_against_scipy():
    special = pytest.importorskip("scipy.special")
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    for _ in range(500):
        a, b = np.exp(rng.uniform(-3, 4, 2))
        x = rng.uniform()
        p, q = beta_regularized(a, b, x)
        ref, refc = special.betainc(a, b, x), special.betaincc(a, b, x)
        if ref > 1e-250:
            assert abs(p - ref) < 1e-11 * ref
        if refc > 1e-250:
            assert abs(q - refc) < 1e-11 * refc
    for nu in (1, 3, 5.5, 30, 1e4):
        for q in (1e-9, 0.1, 0.84, 0.975):
            ref = stats.t.ppf(q, nu)
            assert abs(student_t_quantile(q, nu) - ref) < 1e-9 * abs(ref)


# ------------------------------------------------------------------
# profile-likelihood intervals
# ------------------------------------------------------------------

def test_profile_of_a_straight_line_is_the_usual_interval():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 12)
    y = 1 + 2 * x + rng.normal(0, 0.1, 12)
    r = lp.fit(LINE, x, y, [0, 0], sigmas=0.1)
    p = lp.profile_interval(LINE, x, y, r, "b", sigmas=0.1, level=0.95)
    z = student_t_quantile(0.975, math.inf)
    tol = 1e-5 * r.sigma["b"]
    assert abs(p["low"] - (r.values["b"] - z * r.sigma["b"])) < tol
    assert abs(p["high"] - (r.values["b"] + z * r.sigma["b"])) < tol
    assert abs(p["threshold"] - z * z) < 1e-12
    # unknown errors: the t interval with n - p = 10 degrees of freedom
    r2 = lp.fit(LINE, x, y, [0, 0])
    p2 = lp.profile_interval(LINE, x, y, r2, "a", level=0.95)
    t = student_t_quantile(0.975, 10)
    tol = 1e-5 * r2.sigma["a"]
    assert abs(p2["low"] - (r2.values["a"] - t * r2.sigma["a"])) < tol
    assert abs(p2["high"] - (r2.values["a"] + t * r2.sigma["a"])) < tol
    assert abs(p2["straight_high"] - (r2.values["a"] + t * r2.sigma["a"])) \
        < 1e-12


def test_profile_follows_a_curved_model():
    """A decay rate from a short record: the profile interval is
    asymmetric and matches a brute-force profile (each point a fit with
    k held fixed) to the grid spacing."""
    rng = np.random.default_rng(3)
    t = np.linspace(0, 0.5, 8)
    y = 3 * np.exp(-2 * t) + rng.normal(0, 0.05, 8)
    m = lp.Model("decay2", lambda th, x: th[0] * np.exp(-th[1] * x[:, 0]),
                 ("A", "k"), "exponential decay A exp(-k t)")
    r = lp.fit(m, t, y, [3, 2], sigmas=0.05)
    p = lp.profile_interval(m, t, y, r, "k", sigmas=0.05, level=0.95)
    k0, s = r.values["k"], r.sigma["k"]
    grid = np.linspace(k0 - 4 * s, k0 + 4 * s, 1601)
    chi = np.array([lp.fit(m, t, y, [r.values["A"], k], sigmas=0.05,
                           fixed={"k": k}).chi2 for k in grid])
    inside = grid[chi - r.chi2 <= p["threshold"]]
    step = grid[1] - grid[0]
    assert abs(p["low"] - inside.min()) <= step
    assert abs(p["high"] - inside.max()) <= step
    # the two sides differ: not the straight-line interval
    assert abs((p["high"] - k0) - (k0 - p["low"])) > 0.01 * s


def test_profile_open_side_and_refusals():
    """A saturating rise A (1 - exp(-x/tau)) seen only at its start: the
    data fix A/tau well but cannot rule out tau -> infinity (the straight
    start), so the upper side stays open (None), while the straight-line
    interval 5.8 -+ 9.0 even reaches below zero. At the lower end the
    best chi2 with tau held there has risen by exactly the threshold."""
    m = lp.Model("rise",
                 lambda th, x: th[0] * (1 - np.exp(-x[:, 0] / th[1])),
                 ("A", "tau"), "saturating rise A (1 - exp(-x / tau))")
    x = np.linspace(0.01, 0.05, 5)
    sg = 2e-5
    y = 1.0 * (1 - np.exp(-x / 5.0)) + np.array([1, -1, 0.5, -0.5, 1]) \
        * 0.2 * sg
    r = lp.fit(m, x, y, [1.0, 5.0], sigmas=sg)
    p = lp.profile_interval(m, x, y, r, "tau", sigmas=sg, max_sigmas=50)
    assert p["high"] is None
    assert 0 < p["low"] < r.values["tau"] and p["straight_low"] < 0
    edge = lp.fit(m, x, y, [r.values["A"], p["low"]], sigmas=sg,
                  fixed={"tau": p["low"]})
    assert abs(edge.chi2 - r.chi2 - p["threshold"]) < 1e-4
    with pytest.raises(ValueError, match="not the data"):
        lp.profile_interval(m, x, y * 1.01, r, "tau", sigmas=sg)
    with pytest.raises(ValueError, match="unknown parameter"):
        lp.profile_interval(m, x, y, r, "Q", sigmas=sg)


# ------------------------------------------------------------------
# design criteria other than the determinant
# ------------------------------------------------------------------

GRID = np.linspace(-1, 1, 201)


def test_a_optimal_quadratic_and_line():
    # quadratic on [-1, 1]: trace M^-1 = 2 / (m (1 - m)) for symmetric
    # weights on -1, 0, 1 with m the share at the ends, least at m = 1/2:
    # weights 1/4, 1/2, 1/4 and trace 8
    r = lp.design_weights(_poly(2), [1, 1, 1], GRID, criterion="A",
                          tol=1e-9)
    w = r["weights"]
    assert abs(w[0] - 0.25) < 1e-6 and abs(w[100] - 0.5) < 1e-6 \
        and abs(w[200] - 0.25) < 1e-6
    assert abs(r["criterion_value"] - 8.0) < 1e-6
    assert r["efficiency_bound"] >= 1 / (1 + 1e-9)
    r = lp.design_weights(_poly(1), [1, 1], GRID, criterion="A")
    assert abs(r["weights"][0] - 0.5) < 1e-5 and abs(r["criterion_value"]
                                                    - 2.0) < 1e-5


def test_c_optimal_chebyshev_and_singular():
    # the leading coefficient of a degree-n polynomial: the Chebyshev
    # points cos(k pi / n), weights 1/(2n) at the ends and 1/n inside,
    # variance 4^(n-1). The equivalence bound proves it here.
    for deg in (3, 5):
        pts = np.cos(np.arange(deg + 1) * np.pi / deg)
        cand = np.unique(np.r_[GRID[np.min(np.abs(GRID[:, None] - pts),
                                           axis=1) > 1e-3], pts])
        c = np.zeros(deg + 1)
        c[-1] = 1
        r = lp.design_weights(_poly(deg), np.ones(deg + 1), cand,
                              criterion="c", c=c, tol=1e-9)
        assert abs(r["criterion_value"] - 4.0 ** (deg - 1)) \
            < 1e-6 * 4.0 ** (deg - 1)
        for k, pt in enumerate(pts):
            want = 1 / (2 * deg) if k in (0, deg) else 1 / deg
            assert abs(r["weights"][np.argmin(np.abs(cand - pt))] - want) \
                < 1e-5
    # the intercept of a quadratic: all measurements at x = 0, a design
    # that cannot give the other coefficients; the counts find it
    r = lp.design_weights(_poly(2), [1, 1, 1], GRID, criterion="c",
                          c=[1, 0, 0], n_total=6)
    assert r["counts"][100] == 6 and r["counts_efficiency_low"] == 1.0
    assert r["efficiency_bound"] > 1 - 2e-6


def test_i_optimal_against_brute_force():
    """The average prediction variance over the grid, against a direct
    search over symmetric three-point designs on -1, 0, 1 (the support
    the algorithm finds)."""
    m2 = _poly(2)
    r = lp.design_weights(m2, [1, 1, 1], GRID, criterion="I", tol=1e-9)
    F = np.vander(GRID, 3, increasing=True)
    L = F.T @ F / GRID.size
    best = np.inf
    for a in np.linspace(0.2, 0.3, 20001):
        M = np.diag([1.0, 2 * a, 2 * a])
        M[0, 2] = M[2, 0] = 2 * a
        best = min(best, float(np.trace(L @ np.linalg.inv(M))))
    assert abs(r["criterion_value"] - best) < 1e-8
    assert r["efficiency_bound"] >= 1 / (1 + 1e-9)


def test_efficiency_bound_holds_for_any_design():
    rng = np.random.default_rng(9)
    m = _poly(3)
    best = lp.design_weights(m, np.ones(4), GRID, criterion="A",
                             tol=1e-9)["criterion_value"]
    for _ in range(20):
        counts = rng.integers(0, 4, GRID.size) * (rng.random(GRID.size)
                                                  < 0.05)
        if counts.sum() < 4:
            continue
        e = lp.design_efficiency(m, np.ones(4), GRID, counts,
                                 criterion="A", tol=1e-9)
        true = best / e["criterion_value"]
        assert e["efficiency_low"] <= true * (1 + 2e-9)
        assert true <= e["efficiency_high"] * (1 + 2e-9)


def test_criteria_refusals():
    with pytest.raises(ValueError, match="criterion must be"):
        lp.design_weights(_poly(1), [1, 1], GRID, criterion="E")
    with pytest.raises(ValueError, match="needs c"):
        lp.design_weights(_poly(1), [1, 1], GRID, criterion="c")
    with pytest.raises(ValueError, match="semidefinite"):
        lp.design_weights(_poly(1), [1, 1], GRID, criterion="L",
                          L=-np.eye(2))
