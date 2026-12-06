"""Fit several data sets at once, some parameters shared and some their
own (new in 0.9.0).

A common lab question: several curves (samples, devices, runs) follow
one law; some numbers belong to the law and are the same for every curve
(an exponent, a material constant), others belong to each curve (an
amplitude, an offset). Fitting each curve alone wastes the information
that the shared numbers are shared; fitting them all at once by hand
means writing a model with a long parameter list and a column that says
which curve each reading came from. `fit_groups` does that bookkeeping:

    f(shared, own, x) -> predictions for one curve's settings x

with `shared` the shared parameters and `own` that curve's parameters.
The combined model is an ordinary `Model` (settings: the curve index,
then the curve's own settings), fitted by `fit`, so every guarantee of
`fit` holds: the error bars are those of the combined least-squares
problem, correlations between shared and own parameters included.

`GroupFit.leave_one_out` refits with each curve left out in turn and
reports how far the shared parameters move: a quick test of whether one
curve drives the result.

Used for the joint fits of the letter "Mg-capped GaN hole gases sit
among neutral Mg at the two-dimensional metal-insulator crossover"
(T. M. Mahim, manuscript, 2026): one Fermi-liquid constant and one
spin-orbit strength for six gases, each with its own Drude conductance,
and a scaling law with a shared critical resistance and exponent and one
amplitude per curve.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .fit import FitResult, fit
from .model import Model, _settings

__all__ = ["GroupFit", "fit_groups"]


@dataclasses.dataclass
class GroupFit:
    """Result of `fit_groups`.

    result : the `FitResult` of the combined model (all parameters).
    shared, shared_sigma : the shared parameters and their 1-sigma
        errors, by name.
    own, own_sigma : one dictionary per group.
    model : the combined `Model`; x, y, sigmas : the combined data
        (column 0 of x is the group index).
    """

    result: FitResult
    shared: dict
    shared_sigma: dict
    own: list
    own_sigma: list
    model: Model
    x: np.ndarray
    y: np.ndarray
    sigmas: object
    _spec: dict = dataclasses.field(repr=False, default=None)

    def leave_one_out(self) -> list:
        """Refit with each group left out in turn. Returns one dictionary
        per group: the shared parameters without that group, their
        errors, and their shift from the fit with all groups in units of
        the full fit's error."""
        sp = self._spec
        out = []
        n_groups = len(self.own)
        if n_groups < 2:
            raise ValueError("leave_one_out needs at least two groups")
        for g in range(n_groups):
            keep = [i for i in range(n_groups) if i != g]
            groups = [sp["groups"][i] for i in keep]
            own0 = [[self.own[i][n] for n in sp["group_names"]]
                    for i in keep]
            shared0 = [self.shared[n] for n in sp["shared_names"]]
            r = fit_groups(sp["f"], groups, shared0, own0,
                           jac_group=sp["jac_group"],
                           shared_names=sp["shared_names"],
                           group_names=sp["group_names"],
                           reference=sp["reference"], name=sp["name"],
                           sigmas=None if sp["sigmas"] is None else
                           [sp["sigmas"][i] for i in keep])
            shift = {n: (r.shared[n] - self.shared[n])
                     / self.shared_sigma[n] for n in sp["shared_names"]}
            out.append({"left_out": g, "shared": r.shared,
                        "shared_sigma": r.shared_sigma, "shift": shift})
        return out


def fit_groups(f, groups, shared0, own0, *, shared_names, group_names,
               reference, name="grouped model", sigmas=None,
               max_iter=200, jac_group=None) -> GroupFit:
    """Fit several groups of readings at once with shared and own
    parameters.

    f : callable f(shared, own, x) -> predictions, with shared and own
        1-D arrays (in `shared_names` and `group_names` order) and x the
        (n, d) settings of one group.
    groups : list of (x, y) pairs, one per group (x as (n,) or (n, d),
        the same d for all).
    shared0 : starting values of the shared parameters.
    own0 : starting values of each group's own parameters: one list per
        group, or one list used for every group.
    shared_names, group_names : parameter names (group parameters are
        reported as name[i]); group_names may be empty.
    reference : where the law comes from (required, as for `Model`).
    sigmas : optional reading errors, one array (or number) per group;
        without them the error scale comes from the scatter, as in `fit`.
    jac_group : optional exact slopes of one group (since 0.10.0),
        jac_group(shared, own, x) -> (n, n_shared + n_own) array, shared
        columns first. Without it the slopes are computed group by group
        with `Model.numeric_jacobian`.

    Since 0.10.0 the slopes are computed group by group: a group's own
    parameters move only that group's predictions, so each group is
    evaluated only for the shared parameters and its own, instead of the
    whole model for every parameter. With G groups that is about
    (n_shared + G n_own) / (n_shared + n_own) times fewer evaluations of
    f per slope matrix.

    Returns a `GroupFit`.
    """
    if not callable(f):
        raise ValueError("f must be a callable f(shared, own, x)")
    groups = list(groups)
    G = len(groups)
    if G < 1:
        raise ValueError("give at least one group")
    sn = tuple(str(n) for n in shared_names)
    gn = tuple(str(n) for n in group_names)
    if len(sn) < 1:
        raise ValueError("give at least one shared parameter (otherwise "
                         "fit each group alone)")
    s0 = np.asarray(shared0, dtype=float).ravel()
    if s0.size != len(sn):
        raise ValueError("one starting value per shared parameter")
    o0 = np.asarray(own0, dtype=float)
    if o0.ndim == 1:
        o0 = np.tile(o0, (G, 1)) if len(gn) else np.zeros((G, 0))
    if o0.shape != (G, len(gn)):
        raise ValueError("own0 needs one list of len(group_names) values "
                         "per group")
    xs, ys, idx = [], [], []
    d = None
    for i, gr in enumerate(groups):
        if len(gr) != 2:
            raise ValueError("each group is an (x, y) pair")
        x = _settings(gr[0])
        y = np.asarray(gr[1], dtype=float).ravel()
        if y.size != x.shape[0]:
            raise ValueError(f"group {i}: one reading per settings row")
        if d is None:
            d = x.shape[1]
        elif x.shape[1] != d:
            raise ValueError("every group needs the same number of "
                             "settings columns")
        xs.append(x)
        ys.append(y)
        idx.append(np.full(y.size, float(i)))
    X = np.column_stack([np.concatenate(idx), np.vstack(xs)])
    Y = np.concatenate(ys)
    sig = None
    if sigmas is not None:
        if len(sigmas) != G:
            raise ValueError("give one sigmas entry per group")
        sig = np.concatenate([np.broadcast_to(np.asarray(s, dtype=float),
                                              (ys[i].size,))
                              for i, s in enumerate(sigmas)])
    ns, ng = len(sn), len(gn)

    def combined(theta, x):
        out = np.empty(x.shape[0])
        g_idx = x[:, 0].astype(int)
        shared = theta[:ns]
        for g in np.unique(g_idx):
            sel = g_idx == g
            own = theta[ns + g * ng: ns + (g + 1) * ng]
            pred = np.asarray(f(shared, own, x[sel, 1:]),
                              dtype=float).ravel()
            if pred.size != int(np.sum(sel)):
                raise ValueError("f must return one prediction per row "
                                 "of its group's settings")
            out[sel] = pred
        return out

    names = list(sn) + [f"{n}[{g}]" for g in range(G) for n in gn]
    if jac_group is not None and not callable(jac_group):
        raise ValueError("jac_group must be a callable "
                         "jac_group(shared, own, x)")
    sub = Model(name, lambda th, x: f(th[:ns], th[ns:], x),
                tuple(sn) + tuple(gn), reference)

    def combined_jac(theta, x):
        out = np.zeros((x.shape[0], len(names)))
        g_idx = x[:, 0].astype(int)
        for g in np.unique(g_idx):
            sel = g_idx == g
            cols = slice(ns + g * ng, ns + (g + 1) * ng)
            th = np.concatenate([theta[:ns], theta[cols]])
            if jac_group is None:
                jg = sub.numeric_jacobian(th, x[sel, 1:])
            else:
                jg = np.asarray(jac_group(th[:ns], th[ns:], x[sel, 1:]),
                                dtype=float)
                if jg.shape != (int(np.sum(sel)), ns + ng):
                    raise ValueError("jac_group must return one row per "
                                     "reading of the group and one column "
                                     "per shared and own parameter")
            out[np.ix_(sel, np.arange(ns))] = jg[:, :ns]
            out[np.ix_(sel, np.arange(cols.start, cols.stop))] = jg[:, ns:]
        return out

    model = Model(name, combined, tuple(names), reference, jac=combined_jac)
    theta0 = np.concatenate([s0, o0.ravel()])
    res = fit(model, X, Y, theta0, sigmas=sig, max_iter=max_iter)
    shared = {n: res.values[n] for n in sn}
    shared_sig = {n: res.sigma[n] for n in sn}
    own = [{n: res.values[f"{n}[{g}]"] for n in gn} for g in range(G)]
    own_sig = [{n: res.sigma[f"{n}[{g}]"] for n in gn} for g in range(G)]
    spec = {"f": f, "groups": groups, "shared_names": sn,
            "group_names": gn, "reference": reference, "name": name,
            "sigmas": None if sigmas is None else list(sigmas),
            "jac_group": jac_group}
    return GroupFit(result=res, shared=shared, shared_sigma=shared_sig,
                    own=own, own_sigma=own_sig, model=model, x=X, y=Y,
                    sigmas=sig, _spec=spec)
