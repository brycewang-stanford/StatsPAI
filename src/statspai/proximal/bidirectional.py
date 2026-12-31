"""
Bidirectional proximal causal inference (Min, Zhang & Luo 2025).

The treatment affects the outcome and the outcome affects the treatment. An
unmeasured confounder ``U`` affects both, and also the two proxies:

    D = a0 + b_yd Y + a_z Z + a_v'V + a_u U + e_d
    Y = g0 + b_dy D + g_w W + g_v'V + g_u U + e_y
    Z = ... + d_u U + e_z,       W = ... + e_u U + e_w

``Z`` enters the equation of ``D`` only and ``W`` the equation of ``Y`` only.
In the reduced form the two effects are ratios of coefficients,
``b_dy = mu_z / theta_z`` and ``b_yd = theta_w / mu_w``. Bi-TSLS estimates
them with one two-stage least squares fit per direction, in which a
nonlinear function of the proxy and the covariates is the instrument.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import clean_frame
from ..core._bootstrap import bootstrap_se as _bootstrap_se
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _bridges as _br
from .pci_regression import _as_list

Nonlinear = Literal["auto", "interaction", "square", "both"]


def bidirectional_pci(
    data: pd.DataFrame,
    y: str,
    treat: str,
    proxy_z: List[str],
    proxy_w: List[str],
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
    n_boot: int = 0,
    seed: int = 0,
    nonlinear: Nonlinear = "auto",
    r_w: float = 0.0,
    r_z: float = 0.0,
) -> CausalResult:
    """
    Effects in both directions between two variables, with two proxies.

    The Bi-TSLS estimator of Min, Zhang & Luo (2025) for a pair that feed
    back on each other under unmeasured confounding. It returns the effect of
    ``treat`` on ``y`` and the effect of ``y`` on ``treat``.

    Use :func:`statspai.proximal` or :func:`statspai.proximal_regression`
    when the outcome cannot affect the treatment. They need weaker
    conditions.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
        The two variables. Both should be continuous.
    proxy_z : list of one str
        Proxy that affects ``treat`` directly and ``y`` only through it.
    proxy_w : list of one str
        Proxy that affects ``y`` directly and ``treat`` only through it.
    covariates : list of str, optional
        Measured covariates V.
    alpha : float, default 0.05
    n_boot : int, default 0
        With 0 the standard errors are the sandwich of the estimating
        equations. A positive number gives a row bootstrap.
    seed : int, default 0
        Seed of the bootstrap.
    nonlinear : {'auto', 'interaction', 'square', 'both'}, default 'auto'
        Instruments. ``'interaction'`` is the proxy times each covariate,
        the choice of the paper. ``'square'`` is the squared proxy.
        ``'auto'`` is ``'interaction'`` with covariates and ``'square'``
        without.
    r_w, r_z : float, default 0
        Sensitivity parameters of equation (7) of the paper. ``r_w`` is the
        direct effect of ``W`` on ``treat`` relative to its effect on ``y``,
        and ``r_z`` the direct effect of ``Z`` on ``y`` relative to its
        effect on ``treat``. 0 means the exclusions hold.

    Returns
    -------
    CausalResult
        ``estimate`` is the effect of ``treat`` on ``y``. ``detail`` has one
        row per direction with the estimate, standard error, interval,
        p-value and first-stage F. ``model_info['reverse_estimate']`` and
        ``model_info['reverse_se']`` repeat the effect of ``y`` on ``treat``.

    Notes
    -----
    Identification needs ``E(W | Z, V)`` and ``E(Z | W, V)`` to be nonlinear
    (Theorem 1). With jointly normal variables they are linear and neither
    effect is identified. The first-stage F says how much nonlinearity the
    data have; below 10 the function warns. The working form of the
    instrument need not be right.

    The estimates equal ``BiTSLS::Bi_TSLS`` in R, which reports no standard
    errors.

    .. versionchanged:: 1.61.0
        This is the estimator of the paper. The function used to return the
        average of proximal two-stage least squares and an inverse
        propensity weighted contrast, which is biased under unmeasured
        confounding, and one direction only. ``nonlinear``, ``r_w`` and
        ``r_z`` are new and ``n_boot`` defaults to 0.

    References
    ----------
    Min, Zhang & Luo (2025). A regression-based approach for bidirectional
    proximal causal inference in the presence of unmeasured confounding.
    arXiv 2507.13965. [@min2025regression]

    Examples
    --------
    The design of the paper: the effect of ``d`` on ``y`` is 0.5 and the
    effect of ``y`` on ``d`` is -0.5.

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 4000
    >>> v = rng.normal(size=n)
    >>> u = np.exp(v) + rng.choice([-1, 1], n)          # unmeasured
    >>> z = 1 + u - 0.5 * v + rng.normal(size=n)
    >>> w = 1 - u + 0.5 * v + rng.normal(size=n)
    >>> a = 1 + v + z + 0.5 * u + rng.choice([-1, 1], n)
    >>> g = -1 - v + 2 * w - 0.5 * u + rng.choice([-1, 1], n)
    >>> df = pd.DataFrame({"d": (a - 0.5 * g) / 1.25,   # the equilibrium
    ...                    "y": (g + 0.5 * a) / 1.25,
    ...                    "z": z, "w": w, "v": v})
    >>> res = sp.bidirectional_pci(df, y="y", treat="d", proxy_z=["z"],
    ...                            proxy_w=["w"], covariates=["v"])
    >>> bool(abs(res.estimate - 0.5) < 4 * res.se)
    True
    >>> m = res.model_info
    >>> bool(abs(m["reverse_estimate"] + 0.5) < 4 * m["reverse_se"])
    True
    """
    name = "bidirectional_pci"
    z_cols, w_cols, V_cols = _as_list(proxy_z), _as_list(proxy_w), _as_list(covariates)
    if len(z_cols) != 1 or len(w_cols) != 1:
        raise MethodIncompatibility(
            f"{name}: the estimator is defined for one proxy_z and one proxy_w; "
            f"got {len(z_cols)} and {len(w_cols)}.",
            recovery_hint=(
                "Pick one proxy on each side. With several proxies and no "
                "feedback use sp.proximal."
            ),
        )
    if nonlinear not in ("auto", "interaction", "square", "both"):
        raise MethodIncompatibility(
            f"{name}: nonlinear={nonlinear!r} is not one of 'auto', "
            "'interaction', 'square', 'both'.",
            recovery_hint="'auto' uses proxy x covariate products if there are any.",
        )
    form = nonlinear
    if form == "auto":
        form = "interaction" if V_cols else "square"
    if form != "square" and not V_cols:
        raise IdentificationFailure(
            f"{name}: nonlinear={nonlinear!r} needs at least one covariate.",
            recovery_hint="Name covariates, or use nonlinear='square'.",
        )
    df = clean_frame(
        data,
        [y, treat] + z_cols + w_cols + V_cols,
        function=name,
        n_params=4 + 2 * len(V_cols),
    )
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=float)
    Z = df[z_cols[0]].to_numpy(dtype=float)
    W = df[w_cols[0]].to_numpy(dtype=float)
    V = df[V_cols].to_numpy(dtype=float)
    for col, values in ((treat, D), (y, Y)):
        if len(np.unique(values)) <= 2:
            warnings.warn(
                f"{name}: {col!r} has two values or fewer. The model is a pair "
                "of linear equations with feedback, which a binary variable "
                "does not satisfy in general.",
                AssumptionWarning,
                stacklevel=2,
            )

    est, infl, stages = _bi_tsls(Y, D, Z, W, V, form, r_w, r_z)
    for label, F, t_denominator in stages:
        if F is not None and F < 10:
            warnings.warn(
                f"{name}: first-stage F = {F:.2f} < 10 for the effect of "
                f"{label}. E(proxy | other proxy, covariates) looks linear, so "
                "this effect is weakly identified.",
                AssumptionWarning,
                stacklevel=2,
            )
        if t_denominator < np.sqrt(10.0):
            warnings.warn(
                f"{name}: the proxy barely moves the cause in the effect of "
                f"{label} (|t| = {t_denominator:.2f} for the denominator of the "
                "ratio). Its standard error is unreliable.",
                AssumptionWarning,
                stacklevel=2,
            )
    if abs(est[0] * est[1]) >= 1.0:
        warnings.warn(
            f"{name}: the product of the two effects is {est[0] * est[1]:.2f}. "
            "The feedback system has no stable equilibrium unless it is below "
            "1 in absolute value.",
            AssumptionWarning,
            stacklevel=2,
        )

    se = np.sqrt(np.mean(infl**2, axis=0) / n)
    info: Dict[str, Any] = {"inference": "sandwich"}
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        boot = np.full((n_boot, 2), np.nan)
        for b in range(n_boot):
            i = rng.integers(0, n, size=n)
            try:
                boot[b] = _bi_tsls(Y[i], D[i], Z[i], W[i], V[i], form, r_w, r_z)[0]
            except (IdentificationFailure, DataInsufficient):
                continue  # counted and reported by bootstrap_se
        se = np.array([_bootstrap_se(boot[:, j], label=name) for j in range(2)])
        info = {
            "inference": "bootstrap",
            "n_boot": int(n_boot),
            "n_boot_failed": int(np.isnan(boot[:, 0]).sum()),
        }

    crit = float(stats.norm.ppf(1 - alpha / 2))
    pval = [
        float(2 * stats.norm.sf(abs(e) / s)) if s > 0 else float("nan")
        for e, s in zip(est, se)
    ]
    detail = pd.DataFrame(
        {
            "direction": [label for label, _, _ in stages],
            "estimate": est,
            "se": se,
            "ci_lower": est - crit * se,
            "ci_upper": est + crit * se,
            "pvalue": pval,
            "first_stage_F": [F for _, F, _ in stages],
        }
    )
    _result = CausalResult(
        method="Bidirectional proximal two-stage least squares (Bi-TSLS)",
        estimand=f"effect of {treat} on {y}",
        estimate=float(est[0]),
        se=float(se[0]),
        pvalue=pval[0],
        ci=(float(est[0] - crit * se[0]), float(est[0] + crit * se[0])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info={
            "estimator": name,
            "nonlinear": form,
            "r_w": float(r_w),
            "r_z": float(r_z),
            "reverse_estimate": float(est[1]),
            "reverse_se": float(se[1]),
            "reverse_pvalue": pval[1],
            "first_stage_F": stages[0][1],
            "reverse_first_stage_F": stages[1][1],
            "reference": "Min, Zhang & Luo (2025), arXiv 2507.13965",
            **info,
        },
        _citation_key=name,
    )
    from ..output._lineage import attach_provenance as _attach_prov

    _attach_prov(
        _result,
        function="sp.proximal.bidirectional_pci",
        params={
            "y": y,
            "treat": treat,
            "proxy_z": z_cols,
            "proxy_w": w_cols,
            "covariates": V_cols or None,
            "alpha": alpha,
            "n_boot": n_boot,
            "seed": seed,
            "nonlinear": nonlinear,
            "r_w": r_w,
            "r_z": r_z,
        },
        data=data,
        overwrite=False,
    )
    return _result


def _bi_tsls(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    form: str,
    r_w: float,
    r_z: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, Optional[float], float]]]:
    """Algorithms 1 and 2 of the paper, then equation (8).

    Returns the two effects (``treat`` on ``y``, ``y`` on ``treat``), their
    influence functions and, per direction, a label, the first-stage F and
    the t statistic of the denominator.
    """
    n = len(Y)
    what = "bidirectional_pci"

    def ratio(
        effect: np.ndarray, cause: np.ndarray, own: np.ndarray, other: np.ndarray
    ) -> Tuple[float, np.ndarray, Optional[float], float]:
        """Coefficient ratio on ``own`` with ``other`` instrumented."""
        cols = []
        if form in ("interaction", "both"):
            cols.append(own[:, None] * V)
        if form in ("square", "both"):
            cols.append(own[:, None] ** 2)
        exog = np.column_stack([np.ones(n), own, V])
        inst = np.column_stack(cols)
        H = np.column_stack([exog, other])
        G = np.column_stack([exog, inst])
        num, if_num = _br.linear_iv(effect, H, G, what)
        den, if_den = _br.linear_iv(cause, H, G, what)
        value = num[1] / den[1]
        infl = (if_num[:, 1] - value * if_den[:, 1]) / den[1]
        t_den = abs(den[1]) / np.sqrt(np.mean(if_den[:, 1] ** 2) / n)
        F = _br.cragg_donald(other[:, None], inst, exog)
        return float(value), infl, F, float(t_den)

    s_dy, if_dy, F_dy, t_dy = ratio(Y, D, Z, W)
    s_yd, if_yd, F_yd, t_yd = ratio(D, Y, W, Z)
    stages = [("treat -> y", F_dy, t_dy), ("y -> treat", F_yd, t_yd)]
    est = np.array([s_dy, s_yd])
    infl = np.column_stack([if_dy, if_yd])
    if r_w != 0.0 or r_z != 0.0:
        rr = r_w * r_z

        def equation_8(a: complex, b: complex) -> np.ndarray:
            det = 1 - a * b * rr
            return np.array(
                [
                    (a * (1 + b * r_z - rr) - r_z) / det,
                    (b * (1 + a * r_w - rr) - r_w) / det,
                ]
            )

        if abs(1 - s_dy * s_yd * rr) < 1e-8:
            raise IdentificationFailure(
                f"{what}: r_w = {r_w} and r_z = {r_z} make the denominator of "
                "equation (8) zero.",
                recovery_hint="Use smaller sensitivity parameters.",
            )
        h = 1e-30
        grad = np.column_stack(
            [
                equation_8(s_dy + 1j * h, s_yd).imag / h,
                equation_8(s_dy, s_yd + 1j * h).imag / h,
            ]
        )
        est = equation_8(s_dy, s_yd).real
        infl = infl @ grad.T
    return est, infl, stages


CausalResult._CITATIONS["bidirectional_pci"] = (
    "@article{min2025regression,\n"
    "  title={A regression-based approach for bidirectional proximal "
    "causal inference in the presence of unmeasured confounding},\n"
    "  author={Min, Jiaqi and Zhang, Xueyue and Luo, Shanshan},\n"
    "  journal={arXiv preprint arXiv:2507.13965},\n"
    "  year={2025}\n"
    "}"
)
