"""Simulated scores of mixed logits that nest the fitted choice model."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility
from ._mixed_distributions import RandomCoefficients
from ._mixed_draws import _halton_draws
from ._mixed_likelihood import DrawLevel, draw_level

__all__ = ["simulate_from_clogit", "simulate_from_mixed"]


def _collect(
    value: np.ndarray, level: DrawLevel, D: Dict[str, Any], by: str
) -> np.ndarray:
    """Posterior mean over the draws of a score ``(rows, draws)``, summed by
    person or by choice situation."""
    weight = level.weight[np.asarray(D["ind_of_row"])]
    row = (weight * level.residual * value).sum(axis=1)
    starts = level.person_starts if by == "person" else np.asarray(D["sit_starts"])[:-1]
    return np.asarray(np.add.reduceat(row, starts))


def _model_scores(
    theta_fixed: np.ndarray,
    theta_random: np.ndarray,
    Xf: np.ndarray,
    Xr: np.ndarray,
    rc: RandomCoefficients,
    draws: np.ndarray,
    D: Dict[str, Any],
    by: str,
) -> np.ndarray:
    beta, parts = rc.evaluate(theta_random, draws)
    person = np.asarray(D["ind_of_row"])
    util = np.einsum("nk,nrk->nr", Xr, beta[person])
    if Xf.shape[1]:
        util = util + (Xf @ theta_fixed)[:, None]
    level = draw_level(util, D)
    one = np.ones((1, draws.shape[1]))
    cols = [_collect(Xf[:, [j]] * one, level, D, by) for j in range(Xf.shape[1])]
    for k, dbeta in parts or []:
        cols.append(_collect(Xr[:, [k]] * dbeta[person], level, D, by))
    return np.column_stack(cols)


def simulate_from_clogit(
    b: np.ndarray, cs: Any, names: List[str], person: np.ndarray, opts: Dict[str, Any]
) -> Tuple[np.ndarray, List[str]]:
    """Scores of a mixed logit with standard deviations ``at_sd``."""
    random: List[str] = opts["random"]
    n, J, K = cs.X.shape
    order = np.lexsort((np.arange(n), person))
    present = cs.present[order]
    rows_case = np.repeat(np.arange(n), present.sum(axis=1))
    X = cs.X[order][present]
    y = np.zeros((n, J))
    y[np.arange(n), cs.chosen[order]] = 1.0
    sizes = present.sum(axis=1)
    who = np.unique(person[order], return_inverse=True)[1]
    D = {
        "y": y[present],
        "sit_idx": rows_case,
        "sit_starts": np.r_[0, np.cumsum(sizes)],
        "sit_to_ind": who,
        "ind_of_row": who[rows_case],
    }
    at = [names.index(v) for v in random]
    rest = [k for k in range(K) if k not in at]
    rc = RandomCoefficients.build(random, {}, random if opts["correlated"] else [])
    start = np.r_[b[at], np.full(len(rc.start()) - len(at), float(opts["at_sd"]))]
    draws = _halton_draws(
        int(opts["n_draws"]),
        len(at),
        int(who.max()) + 1,
        burn=int(opts["halton_burn"]),
        shift=False,
    )
    S = _model_scores(
        b[rest], start, X[:, rest], X[:, at], rc, draws, D, opts["opg_by"]
    )
    terms = [f"{t} = 0" for t in rc.param_names()[len(at) :]]
    return S, terms


def simulate_from_mixed(
    state: Dict[str, Any], opts: Dict[str, Any], extra: Optional[np.ndarray]
) -> Tuple[np.ndarray, List[str], str]:
    """Scores of a larger mixed logit at a fitted one, on its own draws."""
    D, rc = state["design"], state["random"]
    theta = np.asarray(state["theta"], dtype=float)
    fixed: List[str] = state["x_fixed"]
    kf, by = len(fixed), opts["opg_by"]
    Xf, Xr = np.asarray(D["Xf"]), np.asarray(D["Xr"])
    spec = state["draws"]
    n_people = int(D["n_ind"])

    def halton(dim: int) -> np.ndarray:
        return _halton_draws(
            spec["n_draws"],
            dim,
            n_people,
            seed=spec["seed"],
            burn=spec["burn"],
            shift=spec["shift"],
        )

    if opts["add"]:
        assert extra is not None
        Z = extra[np.asarray(D["order"])]
        S = _model_scores(
            np.r_[theta[:kf], np.zeros(Z.shape[1])],
            theta[kf:],
            np.hstack([Xf, Z]),
            Xr,
            rc,
            halton(Xr.shape[1]),
            D,
            by,
        )
        # the tested columns sit between the fixed and the random ones: the
        # quadratic form does not depend on the order
        return S, [f"{v} = 0" for v in opts["add"]], "additional regressors"
    if opts["random"]:
        new = list(opts["random"])
        unknown = [v for v in new if v not in fixed]
        if unknown:
            raise MethodIncompatibility(
                f"score_test: random= names {unknown}, which are not fixed "
                "coefficients of the fit.",
                recovery_hint=f"The fixed coefficients are {fixed}.",
            )
        return _random_after_mixed(theta, new, fixed, Xf, Xr, rc, D, halton, opts)
    if rc.group:
        raise MethodIncompatibility(
            "score_test: the fit already has correlated coefficients.",
            recovery_hint="Test the correlation after mixlogit(correlated=False).",
        )
    from ._mixed_distributions import NORMAL_BASED

    members = [n for n, d in zip(rc.names, rc.dists) if d in NORMAL_BASED]
    if len(members) < 2:
        raise MethodIncompatibility(
            "score_test: correlated=True needs two random coefficients built on "
            "a normal.",
            recovery_hint="Refit sp.mixlogit with them.",
        )
    full = RandomCoefficients.build(rc.names, dict(zip(rc.names, rc.dists)), members)
    n_mean = len(rc.with_mean)
    sd = dict(zip([rc.names[k] for k in rc.alone], theta[kf + n_mean :]))
    L = [sd[members[a]] if a == b else 0.0 for a, b in full.lower]
    rest = [sd[full.names[k]] for k in full.alone]
    S = _model_scores(
        theta[:kf],
        np.r_[theta[kf : kf + n_mean], L, rest],
        Xf,
        Xr,
        full,
        halton(Xr.shape[1]),
        D,
        by,
    )
    terms = [f"L[{a},{b}] = 0" for a, b in full.lower if a != b]
    return S, terms, "correlated random coefficients"


def _random_after_mixed(
    theta: np.ndarray,
    new: List[str],
    fixed: List[str],
    Xf: np.ndarray,
    Xr: np.ndarray,
    rc: RandomCoefficients,
    D: Dict[str, Any],
    halton: Any,
    opts: Dict[str, Any],
) -> Tuple[np.ndarray, List[str], str]:
    kf, by = len(fixed), opts["opg_by"]
    label = "further random coefficients"
    if opts["at_sd"] is not None:
        keep = [j for j, v in enumerate(fixed) if v not in new]
        at = [fixed.index(v) for v in new]
        names = rc.names + new
        bigger = RandomCoefficients.build(
            names, dict(zip(rc.names, rc.dists)), [rc.names[k] for k in rc.group]
        )
        n_mean = len(rc.with_mean)
        start = np.r_[
            theta[kf : kf + n_mean],
            theta[at],
            theta[kf + n_mean :],
            np.full(len(new), float(opts["at_sd"])),
        ]
        S = _model_scores(
            theta[keep],
            start,
            Xf[:, keep],
            np.hstack([Xr, Xf[:, at]]),
            bigger,
            halton(len(names)),
            D,
            by,
        )
        return S, [f"sd_{v} = 0" for v in new], label
    # the score of a variance at zero: (s^2 + h) / 2 at each draw, averaged
    # with the posterior weights of the draws
    draws = halton(Xr.shape[1])
    base = _model_scores(theta[:kf], theta[kf:], Xf, Xr, rc, draws, D, "person")
    beta, _ = rc.evaluate(theta[kf:], draws, jacobian=False)
    util = np.einsum("nk,nrk->nr", Xr, beta[np.asarray(D["ind_of_row"])])
    util = util + (Xf @ theta[:kf])[:, None]
    level = draw_level(util, D)
    sit = np.asarray(D["sit_starts"])[:-1]
    people = np.flatnonzero(np.diff(np.r_[-1, np.asarray(D["sit_to_ind"])]))
    cols = []
    for v in new:
        x = Xf[:, [fixed.index(v)]]
        s = np.add.reduceat(x * level.residual, level.person_starts, axis=0)
        mean = np.add.reduceat(x * level.prob, sit, axis=0)
        var = np.add.reduceat(x**2 * level.prob, sit, axis=0) - mean**2
        h = -np.add.reduceat(var, people, axis=0)
        cols.append((level.weight * 0.5 * (s**2 + h)).sum(axis=1))
    S = np.column_stack([base, *cols])
    return S, [f"var({v}) = 0" for v in new], label
