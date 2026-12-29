"""Random-effects variance components beyond Stata's ``xtreg, re``.

``sp.panel(method="re")`` estimates the unit-effect variance the way Stata's
``xtreg, re`` does (Swamy-Arora). R's ``plm`` offers four estimators of the
components, ``random.method = "swar" / "amemiya" / "walhus" / "nerlove"``,
for the individual and for the two-way error-components model. This module
computes them; ``_cre.fit_cre`` then applies the GLS quasi-demeaning and
solves the transformed regression by OLS, so every covariance option of
``sp.panel`` applies unchanged.

Notation: ``n`` rows, ``N`` units, ``T_i`` periods of unit ``i``, ``k`` slopes
(the rank of the within-transformed regressors), ``P`` the unit-mean and
``Q = I - P`` the within operator, ``Z`` the unit indicators.

One-way, balanced panel (``T_i = T``):

* ``swar``: ``s2_e = e_w'e_w / (n - N - k)`` from the within regression,
  ``s2_1 = T e_b'e_b / (N - k - 1)`` from the between regression;
* ``amemiya``: residuals ``e`` of the within slopes with the overall
  intercept; ``s2_e = e'Qe / (n - N)``, ``s2_1 = e'Pe / N``;
* ``walhus``: the same with the pooled OLS residuals;
* ``nerlove``: ``s2_e = e_w'e_w / n`` and ``s2_u`` the variance (divisor
  ``N - 1``) of the estimated unit effects.

and ``s2_u = (s2_1 - s2_e) / T``. On an unbalanced panel ``swar``, ``amemiya``
and ``walhus`` are the quadratic unbiased estimators: the expectations of
``e'Qe`` and ``e'Pe`` are linear in ``(s2_e, s2_u)`` with coefficients that
are traces of the residual operator, and the two equations are solved (the
between regression is then weighted by ``T_i``). ``nerlove`` weights the
unit effects by ``T_i``. Two-way, balanced panel: the same residuals,
with ``Q`` the two-way within operator and divisors ``(N-1)(T-1) [- k]``,
``N`` (or ``N - k - 1``) and ``T`` (or ``T - k - 1``); the unbalanced two-way
model, the iterated versions and maximum likelihood (``imle``) are in
:mod:`._re_iterated`. A negative variance is set to zero, with a warning, as
``plm`` does.

Every formula above is checked number for number against ``plm`` 2.6.7
(``plm(..., model = "random", random.method =, effect =)``) in
``tests/test_book_dec05r2_panel.py``.

``sa`` is Stata's ``xtreg, re sa`` (one-way only): ``s2_e`` as in ``swar``;
the between regression on the unit means is *unweighted* OLS, but its
residuals are summed with weights ``T_i``, and
``s2_u = (sum_i T_i e_b,i^2 - (N - k_b) s2_e) / (n - tr[(X'PX)^-1 X'ZZ'X])``.
On a balanced panel this is ``swar``; on an unbalanced one it differs from
plm's quadratic unbiased ``swar``, which weights the between regression
itself by ``T_i`` (Harrison-Rubinfeld hedonic data: ``sigma_u`` 0.12974
against 0.11505). Checked against Stata 18 in
``tests/test_book_dec08_frontier_panel.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["RANDOM_METHODS", "RE_EFFECTS", "re_components"]

RANDOM_METHODS = ("swar", "amemiya", "walhus", "nerlove", "sa", "imle")
RE_EFFECTS = ("individual", "twoways")


def _group_mean(M: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Mean of the rows of ``M`` within each group, one row per group."""
    out = np.zeros((n_groups,) + M.shape[1:])
    np.add.at(out, codes, M)
    count = np.bincount(codes, minlength=n_groups).astype(float)
    return np.asarray(out / (count[:, None] if M.ndim > 1 else count), dtype=float)


def _ols_resid(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    beta = _lstsq(X, y, rcond=None)[0]
    return beta, y - X @ beta


def _rank(part: np.ndarray, whole: np.ndarray) -> int:
    from .xt_tools import _scaled_rank

    if part.shape[1] == 0:
        return 0
    return int(_scaled_rank(part, whole))


def _clip(name: str, value: float, random_method: str) -> float:
    if value < 0:
        warnings.warn(
            f"sp.panel(method='re', random_method={random_method!r}): the "
            f"estimated {name} variance is negative ({value:.6g}) and is set "
            "to zero, as plm and Stata do.",
            UserWarning,
            stacklevel=6,
        )
        return 0.0
    return float(value)


def _split(dep: pd.Series, exog: pd.DataFrame) -> Dict[str, Any]:
    y = dep.to_numpy(dtype=float)
    has_const = "const" in exog.columns
    Xs = exog.drop(columns=[c for c in exog.columns if c == "const"]).to_numpy(
        dtype=float
    )
    unit, _ = pd.factorize(dep.index.get_level_values(0), sort=True)
    period, _ = pd.factorize(dep.index.get_level_values(1), sort=True)
    return {
        "y": y,
        "Xs": Xs,
        "Xc": np.column_stack([np.ones(len(y)), Xs]),
        "has_const": has_const,
        "unit": unit,
        "period": period,
        "N": int(unit.max()) + 1,
        "T": int(period.max()) + 1,
        "Ti": np.bincount(unit).astype(float),
    }


def _oneway(parts: Dict[str, Any], random_method: str) -> Tuple[float, float]:
    """``(sigma2_e, sigma2_u)`` of the individual error-components model."""
    y, Xs, Xc = parts["y"], parts["Xs"], parts["Xc"]
    unit, N, Ti = parts["unit"], parts["N"], parts["Ti"]
    n = len(y)
    balanced = bool(np.all(Ti == Ti[0]))

    def within(M: np.ndarray) -> np.ndarray:
        return np.asarray(M - _group_mean(M, unit, N)[unit], dtype=float)

    Xw, yw = within(Xs), within(y)
    k = _rank(Xw, Xs)
    beta_w = _lstsq(Xw, yw, rcond=None)[0] if Xs.shape[1] else np.zeros(0)
    e_w = yw - Xw @ beta_w
    ssr_w = float(e_w @ e_w)
    if n - N - k <= 0:
        raise DataInsufficient(
            f"sp.panel(method='re', random_method={random_method!r}): the "
            f"within regression has no residual degrees of freedom "
            f"({n} rows, {N} units, {k} slopes).",
            recovery_hint="Use more periods per unit.",
            diagnostics={"n": n, "N": N, "k": k},
        )

    if random_method == "nerlove":
        alpha = _group_mean(y - Xs @ beta_w, unit, N)
        a_bar = float(Ti @ alpha) / n
        s2u = float(Ti @ (alpha - a_bar) ** 2) / n * N / (N - 1)
        return ssr_w / n, s2u

    if random_method == "sa":
        # Stata xtreg, re sa: unweighted between regression, residuals
        # weighted by T_i in the sum of squares, Baltagi-Chang trace term
        s2e = ssr_w / (n - N - k)
        Xb = _group_mean(Xc, unit, N)
        yb = _group_mean(y, unit, N)
        _, eb = _ols_resid(Xb, yb)
        k_b = _rank(Xb, Xc)
        if N - k_b <= 0:
            raise DataInsufficient(
                "sp.panel(method='re', random_method='sa'): the between "
                f"regression has no residual degrees of freedom ({N} units, "
                f"{k_b} coefficients).",
                recovery_hint="Use random_method='walhus', 'amemiya' or "
                "'nerlove', which do not need the between regression.",
                diagnostics={"N": N, "k_between": k_b},
            )
        A_p = _pinv(Xc.T @ (Xb[unit]))  # (X'PX)^-1
        xsum = Xb * Ti[:, None]
        tr_zz = float(np.trace(A_p @ (xsum.T @ xsum)))
        s2u = (float(Ti @ eb**2) - (N - k_b) * s2e) / (n - tr_zz)
        return s2e, s2u

    if random_method == "swar":
        # between regression on the unit means, weighted by T_i (the
        # P-transformed rows); the quadratic unbiased form (Baltagi-Chang),
        # which is the textbook T e_b'e_b / (N - k - 1) on a balanced panel
        s2e = ssr_w / (n - N - k)
        Xb = _group_mean(Xc, unit, N)
        yb = _group_mean(y, unit, N)
        sw = np.sqrt(Ti)
        _, eb = _ols_resid(Xb * sw[:, None], yb * sw)
        k_b = _rank(Xb * sw[:, None], Xb * sw[:, None])
        if N - k_b <= 0:
            raise DataInsufficient(
                "sp.panel(method='re', random_method='swar'): the between "
                f"regression has no residual degrees of freedom ({N} units, "
                f"{k_b} coefficients).",
                recovery_hint="Use random_method='walhus', 'amemiya' or "
                "'nerlove', which do not need the between regression.",
                diagnostics={"N": N, "k_between": k_b},
            )
        A_p = _pinv(Xc.T @ (Xb[unit]))  # (X'PX)^-1
        xsum = Xb * Ti[:, None]
        tr_zz = float(np.trace(A_p @ (xsum.T @ xsum)))
        s2u = (float(eb @ eb) - (N - k_b) * s2e) / (n - tr_zz)
        return s2e, s2u

    if random_method == "walhus":
        _, e = _ols_resid(Xc, y)
    else:  # amemiya: within slopes with the overall intercept
        const = y.mean() - Xs.mean(axis=0) @ beta_w if Xs.shape[1] else y.mean()
        e = y - const - Xs @ beta_w
    ebar = _group_mean(e, unit, N)
    eQe = float(within(e) @ within(e))
    ePe = float(Ti @ ebar**2)
    if balanced:
        T = float(Ti[0])
        s2e = eQe / (n - N)
        return s2e, (ePe / N - s2e) / T

    A = anova_traces(random_method, Xs, Xc, unit, Ti)
    s2e, s2u = np.linalg.solve(A, [eQe, ePe])
    return float(s2e), float(s2u)


def anova_traces(
    random_method: str,
    Xs: np.ndarray,
    Xc: np.ndarray,
    unit: np.ndarray,
    Ti: np.ndarray,
) -> np.ndarray:
    """Expectations of the one-way quadratic forms on an unbalanced panel.

    ``E[e'Qe] = a11 s2e + a12 s2u``, ``E[e'Pe] = a21 s2e + a22 s2u`` for the
    pooled residuals (``'walhus'``) or the within residuals recentred at
    their mean (``'amemiya'``); returns ``[[a11, a12], [a21, a22]]``.
    """
    n, N = len(unit), len(Ti)

    def within(M: np.ndarray) -> np.ndarray:
        return np.asarray(M - _group_mean(M, unit, N)[unit], dtype=float)

    xsum = _group_mean(Xc, unit, N) * Ti[:, None]
    zz_c = xsum.T @ xsum  # X'ZZ'X
    sum_t2 = float(Ti @ Ti)
    if random_method == "walhus":
        A = _pinv(Xc.T @ Xc)
        XQX = Xc.T @ within(Xc)
        XPX = Xc.T @ Xc - XQX
        a11 = (n - N) - float(np.trace(A @ XQX))
        a12 = float(np.trace(A @ zz_c @ A @ XQX))
        a21 = N - float(np.trace(A @ XPX))
        a22 = n - 2.0 * float(np.trace(A @ zz_c)) + float(np.trace(A @ XPX @ A @ zz_c))
    else:
        Xw = within(Xs)
        k = _rank(Xw, Xs)
        G = _pinv(Xw.T @ Xw)
        Xd = Xs - Xs.mean(axis=0)
        Xp = _group_mean(Xd, unit, N)[unit]
        a11, a12 = float(n - N - k), 0.0
        a21 = N - 1.0 + float(np.trace(G @ (Xp.T @ Xp)))
        a22 = n - sum_t2 / n
    return np.array([[a11, a12], [a21, a22]], dtype=float)


def _twoway(parts: Dict[str, Any], random_method: str) -> Tuple[float, float, float]:
    """``(sigma2_e, sigma2_u, sigma2_lambda)`` of the two-way model on a
    balanced panel."""
    y, Xs, Xc = parts["y"], parts["Xs"], parts["Xc"]
    unit, period, N, T = parts["unit"], parts["period"], parts["N"], parts["T"]
    n = len(y)

    def q2(M: np.ndarray) -> np.ndarray:
        out = (
            M
            - _group_mean(M, unit, N)[unit]
            - _group_mean(M, period, T)[period]
            + M.mean(axis=0)
        )
        return np.asarray(out, dtype=float)

    Xq, yq = q2(Xs), q2(y)
    k = _rank(Xq, Xs)
    beta = _lstsq(Xq, yq, rcond=None)[0] if Xs.shape[1] else np.zeros(0)
    e_w = yq - Xq @ beta
    ssr = float(e_w @ e_w)
    df_w = (N - 1) * (T - 1) - k
    if df_w <= 0:
        raise DataInsufficient(
            f"sp.panel(method='re', effect='twoways', random_method="
            f"{random_method!r}): the two-way within regression has no "
            "residual degrees of freedom.",
            recovery_hint="Use more units and periods.",
            diagnostics={"N": N, "T": T, "k": k},
        )
    if random_method == "nerlove":
        resid = y - Xs @ beta
        a = _group_mean(resid, unit, N) - resid.mean()
        g = _group_mean(resid, period, T) - resid.mean()
        return ssr / n, float(np.var(a, ddof=1)), float(np.var(g, ddof=1))
    if random_method == "swar":
        s2e = ssr / df_w
        out = []
        for codes, m, other in ((unit, N, T), (period, T, N)):
            Xb = _group_mean(Xc, codes, m)
            _, eb = _ols_resid(Xb, _group_mean(y, codes, m))
            k_b = _rank(Xb, Xb)
            if m - k_b <= 0:
                raise DataInsufficient(
                    "sp.panel(method='re', effect='twoways', random_method="
                    "'swar'): a between regression (units or periods) has no "
                    "residual degrees of freedom.",
                    recovery_hint="Use random_method='walhus', 'amemiya' or "
                    "'nerlove'.",
                    diagnostics={"groups": m, "k_between": k_b},
                )
            out.append((other * float(eb @ eb) / (m - k_b) - s2e) / other)
        return s2e, out[0], out[1]
    if random_method == "walhus":
        _, e = _ols_resid(Xc, y)
    else:
        const = y.mean() - Xs.mean(axis=0) @ beta if Xs.shape[1] else y.mean()
        e = y - const - Xs @ beta
    eq = q2(e)
    s2e = float(eq @ eq) / ((N - 1) * (T - 1))
    e_i = _group_mean(e, unit, N) - e.mean()
    e_t = _group_mean(e, period, T) - e.mean()
    s2_1 = T * float(e_i @ e_i) / N
    s2_2 = N * float(e_t @ e_t) / T
    return s2e, (s2_1 - s2e) / T, (s2_2 - s2e) / N


def re_components(
    dep: pd.Series,
    exog: pd.DataFrame,
    random_method: str,
    effect: str,
    iterate: bool = False,
) -> Dict[str, Any]:
    """Variance components and the GLS transformation.

    ``dep`` / ``exog`` are indexed by (entity, time), free of missing values;
    ``exog`` holds linearmodels' ``const`` column. Returns ``theta`` (a frame
    with one row per unit, for the one-way model), ``decomposition`` (the
    ``variance_decomposition`` layout of linearmodels) and ``transform``, a
    function ``(M, unit_codes, period_codes) -> M*`` applying the
    quasi-demeaning to an array whose rows follow the codes. ``iterate``
    repeats components and GLS to the fixed point (:mod:`._re_iterated`).
    """
    parts = _split(dep, exog)
    N, T, Ti = parts["N"], parts["T"], parts["Ti"]
    if N < 2:
        raise DataInsufficient(
            "sp.panel(method='re', random_method=...): needs two or more units.",
            recovery_hint="Check the entity column.",
            diagnostics={"N": N},
        )
    units = pd.Index(np.unique(dep.index.get_level_values(0)))
    twoways = effect == "twoways"
    if twoways and random_method == "sa":
        raise MethodIncompatibility(
            "sp.panel(method='re', random_method='sa') is Stata's one-way "
            "xtreg, re sa; it has no two-way form.",
            recovery_hint="Use effect='individual', or random_method='swar' "
            "for plm's two-way Swamy-Arora.",
            diagnostics={"random_method": random_method, "effect": effect},
        )
    if iterate and random_method in ("sa", "imle"):
        raise MethodIncompatibility(
            f"sp.panel(method='re', iterate=True) does not go with "
            f"random_method={random_method!r}: "
            + (
                "'imle' is already the converged maximum of the likelihood."
                if random_method == "imle"
                else "'sa' is Stata's one-step xtreg, re sa."
            ),
            recovery_hint="Drop iterate=, or use random_method='swar', "
            "'walhus', 'amemiya' or 'nerlove'.",
            diagnostics={"random_method": random_method},
        )
    if twoways and T < 2:
        raise DataInsufficient(
            "sp.panel(method='re', effect='twoways'): needs two or more periods.",
            recovery_hint="Use effect='individual'.",
            diagnostics={"T": T},
        )
    balanced = bool(np.all(Ti == T)) and len(dep) == N * T
    if random_method in ("amemiya", "nerlove") and not iterate:
        from ._cre import within_rank_deficient

        if within_rank_deficient(exog):
            warnings.warn(
                f"sp.panel(method='re', random_method={random_method!r}): the "
                "within regression does not identify every slope (a regressor "
                "is constant within units), so its effect is counted in the "
                "unit-effect variance. plm refuses this combination.",
                UserWarning,
                stacklevel=6,
            )
    extra: Dict[str, Any] = {}
    s2: Tuple[float, ...]
    start_method = "walhus" if random_method == "imle" else random_method
    if not twoways:
        s2 = _oneway(parts, start_method)
    elif balanced:
        s2 = _twoway(parts, start_method)
    else:
        from ._re_iterated import twoway_unbalanced_components

        s2 = twoway_unbalanced_components(parts, start_method)
    if random_method == "imle":
        from ._re_iterated import ml_components

        fit = ml_components(parts, twoways, s2)
        s2 = fit["components"]
        extra = {
            "log_likelihood": fit["log_likelihood"],
            "re_converged": fit["converged"],
        }
    elif iterate:
        from ._re_iterated import iterated_components

        it = iterated_components(parts, random_method, twoways, s2)
        s2 = it["raw"]
        extra = {"re_iterations": it["iterations"], "re_converged": it["converged"]}
    s2e = float(s2[0])
    s2u = _clip("unit-effect", s2[1], random_method)
    if not twoways:
        theta_u = 1.0 - np.sqrt(s2e / (Ti * s2u + s2e))
        theta = pd.DataFrame(theta_u, index=units, columns=["theta"])

        def transform(M: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
            th = theta_u[u]
            mean = _group_mean(M, u, int(u.max()) + 1)[u]
            return np.asarray(
                M - (th[:, None] if M.ndim > 1 else th) * mean, dtype=float
            )

        decomposition = pd.Series(
            {
                "Effects": s2u,
                "Residual": s2e,
                "Percent due to Effects": s2u / (s2u + s2e) if s2u + s2e > 0 else 0.0,
            }
        )
        return {
            "theta": theta,
            "decomposition": decomposition,
            "transform": transform,
            "theta_summary": None,
            "sigma2_lambda": None,
            "fit_info": extra,
        }

    s2l = _clip("time-effect", s2[2], random_method)
    total = s2u + s2l + s2e
    decomposition = pd.Series(
        {
            "Effects": s2u,
            "Time effects": s2l,
            "Residual": s2e,
            "Percent due to Effects": s2u / total if total > 0 else 0.0,
        }
    )
    common = {
        "decomposition": decomposition,
        "sigma2_lambda": float(s2l),
        "fit_info": extra,
    }
    if not balanced:
        Nt = np.bincount(parts["period"]).astype(float)
        th_u = 1.0 - np.sqrt(s2e / (Ti * s2u + s2e))
        th_t = 1.0 - np.sqrt(s2e / (Nt * s2l + s2e))

        def transform_u(M: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
            from ._ec_operator import ErrorComponents

            return ErrorComponents(u, p, s2u / s2e, s2l / s2e).half(M)

        return {
            **common,
            "theta": pd.DataFrame(th_u, index=units, columns=["theta"]),
            "transform": transform_u,
            "theta_summary": {
                name: {
                    "min": float(v.min()),
                    "median": float(np.median(v)),
                    "max": float(v.max()),
                }
                for name, v in (("id", th_u), ("time", th_t))
            },
        }
    s1 = T * s2u + s2e
    s2t = N * s2l + s2e
    s3 = T * s2u + N * s2l + s2e
    se = np.sqrt(s2e)
    th1 = 1.0 - se / np.sqrt(s1)
    th2 = 1.0 - se / np.sqrt(s2t)
    th3 = th1 + th2 + se / np.sqrt(s3) - 1.0

    def transform2(M: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
        mu = _group_mean(M, u, int(u.max()) + 1)[u]
        mt = _group_mean(M, p, int(p.max()) + 1)[p]
        return np.asarray(M - th1 * mu - th2 * mt + th3 * M.mean(axis=0), dtype=float)

    return {
        **common,
        "theta": pd.DataFrame(np.full(N, th1), index=units, columns=["theta"]),
        "transform": transform2,
        "theta_summary": {"id": float(th1), "time": float(th2), "total": float(th3)},
    }


TransformFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
