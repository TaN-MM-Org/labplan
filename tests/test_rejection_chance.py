"""0.8.0 anchors for `rejection_chance`: the chance that a planned
measurement rejects a wrong model by the chi-squared test.

Pinned to closed forms (one degree of freedom; the chi-squared value at
a level), to SciPy's independent ncx2 and chi2 when SciPy is installed,
to seeded simulations, and to the detuning-scan numbers of Supplement
Section S14 of T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "The
Raman self-frequency shift predicts thermal timing noise in soliton
microcombs" (manuscript, 2026).
"""
import math

import numpy as np
import pytest

import labplan as lp
from labplan.discriminate import chi2_upper_quantile, noncentral_chi2_tail


def _erfc_tail(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _z_upper(p):
    # bisection on the normal tail, independent of the chi-squared code
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _erfc_tail(mid) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_chi2_quantile_closed_forms():
    # one degree of freedom: t = z^2 with z the two-sided normal value
    for a in (0.05, 0.01, 1e-6):
        z = _z_upper(a / 2)
        assert chi2_upper_quantile(a, 1) == pytest.approx(z * z, rel=1e-12)
    # two degrees of freedom: P(X >= t) = exp(-t / 2), so t = -2 ln a
    for a in (0.3, 0.01, 1e-9):
        assert chi2_upper_quantile(a, 2) == pytest.approx(-2 * math.log(a),
                                                          rel=1e-12)


def test_noncentral_tail_one_dof_closed_form():
    # X = (Z + sqrt(lam))^2: P(X > t) = Phi(-s - m) + Phi(-s + m)
    for lam in (0.5, 4.0, 30.0):
        for t in (0.2, 3.84, 20.0):
            s, m = math.sqrt(t), math.sqrt(lam)
            hand = _erfc_tail(s + m) + _erfc_tail(s - m)
            up, low = noncentral_chi2_tail(t, 1, lam)
            assert up == pytest.approx(hand, rel=1e-10)
            assert up + low == pytest.approx(1.0, abs=1e-14)
    # far in the lower tail the miss keeps its relative precision
    low = noncentral_chi2_tail(1.0, 1, 400.0)[1]
    hand = _erfc_tail(19.0) - _erfc_tail(21.0)
    assert low == pytest.approx(hand, rel=1e-9)            # 8.5e-81


def test_noncentral_tail_against_scipy():
    st = pytest.importorskip("scipy.stats")
    for k in (1, 4, 6, 25):
        for lam in (0.0, 0.3, 12.7, 52.7, 400.0):
            for t in (1.0, 13.28, 60.0):
                up, low = noncentral_chi2_tail(t, k, lam)
                if lam == 0:
                    ref_up, ref_low = st.chi2.sf(t, k), st.chi2.cdf(t, k)
                else:
                    ref_up, ref_low = st.ncx2.sf(t, k, lam), \
                        st.ncx2.cdf(t, k, lam)
                assert up == pytest.approx(ref_up, rel=1e-9, abs=1e-300)
                if ref_low == 0.0:
                    # SciPy returns 0 this deep in the lower tail (for
                    # lam = 400, t = 1, one degree of freedom the closed
                    # form gives 8.5e-81; see the next test)
                    assert low < 1e-75
                else:
                    assert low == pytest.approx(ref_low, rel=1e-9)
        for a in (0.05, 0.01, 1e-5):
            assert chi2_upper_quantile(a, k) == pytest.approx(
                st.chi2.isf(a, k), rel=1e-10)


# the low-offset readings of the detuning scan of Section S14: the full
# model over the vacuum-only model at 2.25 ... 17.99 MHz
SCAN = {1.8: [2.35, 2.88, 3.61, 4.58, 5.74, 6.81, 7.06],
        2.49: [2.86, 3.59, 4.57, 5.80, 7.09, 7.79, 7.09],
        2.7: [3.02, 3.81, 4.86, 6.15, 7.43, 7.97, 7.00]}
VAC = [1.0, 1.25, 1.55, 1.95, 2.4, 2.85, 3.2]   # any shape: it cancels


def _scan_models(ratios):
    lv = np.log(VAC[:len(ratios)])
    lr = np.log(ratios)
    ref = "Mahim et al. 2026, Suppl. S14"
    full = lp.Model("full model", lambda th, x: lv[x[:, 0].astype(int)]
                    + lr[x[:, 0].astype(int)] + th[0], ("scale",), ref)
    vac = lp.Model("vacuum only", lambda th, x: lv[x[:, 0].astype(int)]
                   + th[0], ("scale",), ref)
    return full, vac, np.arange(len(ratios), dtype=float)


def test_section_s14_scan():
    # Section S14 (1000 simulated sets per case): noncentrality 51 to 53
    # and 100 % with five readings and 10 % error; 64 to 67 % with 20 %;
    # 84 to 96 % with all seven at 20 %. Exact here: 50.7 to 52.7,
    # >= 99.99 %; 63.2 to 65.7 %; 83.7 to 95.4 % (inside the sampling
    # error of 1000 sets, about 1.5 %).
    lam, five, seven = [], [], []
    for r in SCAN.values():
        full, vac, x = _scan_models(r[:5])
        a = lp.rejection_chance(full, [0.0], vac, [0.0], x, 0.10)
        lam.append(a["noncentrality"])
        assert a["dof"] == 4 and a["miss"] < 1e-4
        five.append(lp.rejection_chance(full, [0.0], vac, [0.0], x,
                                        0.20)["chance"])
        # whichever model is true: the same chance
        back = lp.rejection_chance(vac, [0.0], full, [0.0], x, 0.20)
        assert back["chance"] == pytest.approx(five[-1], rel=1e-9)
        full, vac, x = _scan_models(r)
        seven.append(lp.rejection_chance(full, [0.0], vac, [0.0], x,
                                         0.20)["chance"])
    assert min(lam) == pytest.approx(51, abs=0.5)
    assert max(lam) == pytest.approx(53, abs=0.5)
    assert 0.61 <= min(five) and max(five) <= 0.70
    assert 0.81 <= min(seven) and max(seven) <= 0.99
    # by hand: lambda = sum (d - mean d)^2 / sigma^2 with d = ln(ratio)
    d = np.log(SCAN[1.8][:5])
    assert lam[0] == pytest.approx(np.sum((d - d.mean()) ** 2) / 0.01,
                                   rel=1e-8)


def test_against_simulation_nonlinear_models():
    # an exponential decay measured at 12 times, tested against a
    # straight line: the large-sample chance against fitting the line to
    # 3000 simulated data sets
    ref = "test models"
    expo = lp.Model("decay", lambda th, x: th[0] * np.exp(-x[:, 0] / th[1]),
                    ("a", "tau"), ref)
    line = lp.Model("line", lambda th, x: th[0] + th[1] * x[:, 0],
                    ("b", "m"), ref)
    x = np.linspace(0.0, 2.0, 12)
    r = lp.rejection_chance(expo, [1.0, 3.0], line, [1.0, -0.3], x, 0.01,
                            simulations=3000, seed=4)
    assert 0.2 < r["chance"] < 0.95          # a case worth checking
    assert abs(r["simulated"] - r["chance"]) < 4 * r["simulated_error"]
    # and the other way round (the decay fitted to a true line)
    s = lp.rejection_chance(line, [1.0, -0.3], expo, [1.0, 3.0], x, 0.02,
                            simulations=3000, seed=5)
    assert abs(s["simulated"] - s["chance"]) < 4 * s["simulated_error"]


def test_target_and_error_factor():
    full, vac, x = _scan_models(SCAN[2.49][:5])
    r = lp.rejection_chance(full, [0.0], vac, [0.0], x, 0.20, target=0.9)
    f = r["error_factor_for_target"]
    assert f < 1.0                      # 20 % is not enough for 90 %
    s = lp.rejection_chance(full, [0.0], vac, [0.0], x, 0.20 * f)
    assert s["chance"] == pytest.approx(0.9, rel=1e-8)
    assert r["noncentrality_for_target"] == pytest.approx(
        s["noncentrality"], rel=1e-8)


def test_identical_models_and_input_checks():
    ref = "illustrative test model"
    line = lp.Model("line", lambda th, x: th[0] + th[1] * x[:, 0],
                    ("b", "m"), ref)
    x = np.linspace(0, 1, 6)
    r = lp.rejection_chance(line, [1.0, 2.0], line, [0.0, 0.0], x, 0.1)
    assert r["noncentrality"] == pytest.approx(0.0, abs=1e-12)
    assert r["chance"] == pytest.approx(0.01, rel=1e-6)
    assert r["error_factor_for_target"] < 1e-6   # lambda is round-off
    assert r["best_fit"] == pytest.approx({"b": 1.0, "m": 2.0})
    with pytest.raises(ValueError, match="level"):
        lp.rejection_chance(line, [1, 2], line, [0, 0], x, 0.1, level=1.0)
    with pytest.raises(ValueError, match="target"):
        lp.rejection_chance(line, [1, 2], line, [0, 0], x, 0.1,
                            target=0.005)
    with pytest.raises(ValueError, match="sigmas"):
        lp.rejection_chance(line, [1, 2], line, [0, 0], x, 0.0)
    with pytest.raises(ValueError, match="readings"):
        lp.rejection_chance(line, [1, 2], line, [0, 0], x[:2], 0.1)
    with pytest.raises(ValueError):
        chi2_upper_quantile(0.0, 3)
    with pytest.raises(ValueError):
        noncentral_chi2_tail(1.0, 0, 1.0)
