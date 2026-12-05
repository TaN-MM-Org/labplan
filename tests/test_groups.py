"""0.9.0 anchors for `fit_groups`: several data sets with shared and own
parameters. Pinned to the same fit written out by hand as one `Model`, to
the plain fit of a single group, to manual refits for leave-one-out, to
the closed-form straight-line solution, and to seeded recovery of a
scaling law."""
import numpy as np
import pytest

import labplan as lp

REF = "illustrative test law"


def _lines():
    # three straight lines with one shared slope and their own offsets
    rng = np.random.default_rng(1)
    groups, offs = [], [0.5, -1.0, 2.0]
    for b in offs:
        x = np.linspace(0, 4, 7)
        groups.append((x, 1.7 * x + b + 0.05 * rng.standard_normal(x.size)))
    return groups


def _f(shared, own, x):
    return shared[0] * x[:, 0] + own[0]


def test_equals_the_hand_written_model():
    groups = _lines()
    r = lp.fit_groups(_f, groups, [1.0], [0.0], shared_names=["slope"],
                      group_names=["offset"], reference=REF,
                      sigmas=[0.05] * 3)
    X = np.vstack([np.column_stack([np.full(len(g[0]), i), g[0]])
                   for i, g in enumerate(groups)])
    Y = np.concatenate([g[1] for g in groups])

    def hand(th, x):
        return th[0] * x[:, 1] + th[1 + x[:, 0].astype(int)]
    m = lp.Model("hand", hand, ("slope", "o0", "o1", "o2"), REF)
    h = lp.fit(m, X, Y, [1.0, 0, 0, 0], sigmas=0.05)
    assert r.result.theta == pytest.approx(h.theta, rel=1e-9, abs=1e-12)
    assert r.result.cov == pytest.approx(h.cov, rel=1e-6, abs=1e-15)
    assert r.result.chi2 == pytest.approx(h.chi2, rel=1e-9)
    assert r.result.chi2_dof == 21 - 4


def test_straight_lines_closed_form():
    # shared slope, own offsets: the slope is the pooled within-group
    # regression sum (x - xbar_g)(y - ybar_g) / sum (x - xbar_g)^2
    groups = _lines()
    r = lp.fit_groups(_f, groups, [1.0], [0.0], shared_names=["slope"],
                      group_names=["offset"], reference=REF,
                      sigmas=[0.05] * 3)
    num = sum(np.sum((x - x.mean()) * (y - y.mean())) for x, y in groups)
    den = sum(np.sum((x - x.mean()) ** 2) for x, y in groups)
    slope = num / den
    assert r.shared["slope"] == pytest.approx(slope, rel=1e-10)
    assert r.shared_sigma["slope"] == pytest.approx(0.05 / np.sqrt(den),
                                                    rel=1e-6)
    for (x, y), own in zip(groups, r.own):
        assert own["offset"] == pytest.approx(y.mean() - slope * x.mean(),
                                              rel=1e-9, abs=1e-12)


def test_one_group_is_a_plain_fit():
    x, y = _lines()[0]
    r = lp.fit_groups(_f, [(x, y)], [1.0], [0.0], shared_names=["slope"],
                      group_names=["offset"], reference=REF)
    m = lp.Model("line", lambda th, xx: th[0] * xx[:, 0] + th[1],
                 ("slope", "offset"), REF)
    h = lp.fit(m, x, y, [1.0, 0.0])
    assert r.result.theta == pytest.approx(h.theta, rel=1e-9)
    assert r.result.cov == pytest.approx(h.cov, rel=1e-6)


def test_leave_one_out_equals_manual_refits():
    groups = _lines()
    r = lp.fit_groups(_f, groups, [1.0], [0.0], shared_names=["slope"],
                      group_names=["offset"], reference=REF,
                      sigmas=[0.05] * 3)
    loo = r.leave_one_out()
    assert len(loo) == 3
    for g, item in enumerate(loo):
        rest = [groups[i] for i in range(3) if i != g]
        m = lp.fit_groups(_f, rest, [1.0], [0.0], shared_names=["slope"],
                          group_names=["offset"], reference=REF,
                          sigmas=[0.05] * 2)
        assert item["shared"]["slope"] == pytest.approx(
            m.shared["slope"], rel=1e-9)
        assert item["shift"]["slope"] == pytest.approx(
            (m.shared["slope"] - r.shared["slope"])
            / r.shared_sigma["slope"], abs=1e-6)   # fit tolerance


def test_scaling_law_recovery():
    # ln R = ln Rc + A_i T^(-1/znu), Rc and znu shared, as in the letter's
    # scaling fits
    rng = np.random.default_rng(7)
    lnrc, znu, A = np.log(17.2), 1.52, [2.0, 0.8, -0.5, -1.2]
    groups = []
    for a in A:
        T = np.linspace(20, 70, 11)
        groups.append((T, lnrc + a * T ** (-1 / znu)
                       + 0.01 * rng.standard_normal(T.size)))

    def law(shared, own, x):
        return shared[0] + own[0] * x[:, 0] ** (-1.0 / shared[1])
    r = lp.fit_groups(law, groups, [np.log(15.0), 1.4], [0.0],
                      shared_names=["lnRc", "znu"], group_names=["A"],
                      reference=REF, sigmas=[0.01] * 4)
    assert abs(r.shared["znu"] - znu) < 4 * r.shared_sigma["znu"]
    assert abs(r.shared["lnRc"] - lnrc) < 4 * r.shared_sigma["lnRc"]
    for own, s, a in zip(r.own, r.own_sigma, A):
        assert abs(own["A"] - a) < 4 * s["A"]
    gof = lp.goodness_of_fit(r.result)
    assert gof["dof"] == 44 - 6 and gof["p_value"] > 1e-3


def test_input_checks():
    groups = _lines()
    kw = dict(shared_names=["slope"], group_names=["offset"], reference=REF)
    with pytest.raises(ValueError):
        lp.fit_groups(_f, [], [1.0], [0.0], **kw)
    with pytest.raises(ValueError):
        lp.fit_groups(_f, groups, [1.0, 2.0], [0.0], **kw)
    with pytest.raises(ValueError):
        lp.fit_groups(_f, groups, [1.0], [[0.0]] * 2, **kw)
    with pytest.raises(ValueError):
        lp.fit_groups(_f, groups, [1.0], [0.0], sigmas=[0.1], **kw)
    with pytest.raises(ValueError):
        lp.fit_groups(_f, groups, [1.0], [0.0], shared_names=[],
                      group_names=["offset"], reference=REF)
    with pytest.raises(ValueError, match="reference"):
        lp.fit_groups(_f, groups, [1.0], [0.0], shared_names=["s"],
                      group_names=["o"], reference="x")
