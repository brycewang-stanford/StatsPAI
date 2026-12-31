"""
Proximal doubly robust estimation of the average treatment effect.

Setting
-------
An unmeasured confounder :math:`U` affects a binary treatment :math:`A` and
the outcome :math:`Y`. Two kinds of proxies are observed:

* :math:`Z`, treatment proxies (Z independent of Y given A, U, X);
* :math:`W`, outcome proxies (W independent of (A, Z) given U, X).

Bridges
-------
* Outcome bridge, solving :math:`E[Y | Z, A, X] = E[h(W, A, X) | Z, A, X]`.
* Treatment bridge, solving
  :math:`E[q(Z, a, X) | W, A = a, X] = 1 / P(A = a | W, X)`.

Cui, Pu, Shi, Miao and Tchetgen Tchetgen (2024) show that

.. math::

   E[(-1)^{1 - A} q(Z, A, X) (Y - h(W, A, X)) + h(W, 1, X) - h(W, 0, X)]

is the average treatment effect when either bridge is right. The estimator
here is theirs (Theorem 3.2) with their parametric bridges (equations 13 and
14) and their estimating equations (10 and 11).

References
----------
Cui, Y., Pu, H., Shi, X., Miao, W. & Tchetgen Tchetgen, E. (2024).
"Semiparametric proximal causal inference." *JASA*, 119(546), 1348-1359.
[@cui2024semiparametric]

Tchetgen Tchetgen, E. J., Ying, A., Cui, Y., Shi, X., & Miao, W. (2024).
"An introduction to proximal causal inference." *Statistical Science*.
[@tchetgentchetgen2024introduction]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import clean_frame
from .._result_serialize import ResultProtocolMixin
from .._result_tidy import with_level
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _bridges as _br

ByArm = Literal["none", "outcome", "treatment", "both"]


@dataclass
class ProximalRegResult(ResultProtocolMixin):
    """Result of the proximal doubly robust estimator.

    Attributes
    ----------
    ate, se, ci, pvalue
        The proximal doubly robust estimate (``alpha`` sets the level of
        ``ci``).
    bridge_coefs : dict
        Coefficients of the outcome bridge ``h``.
    treatment_bridge_coefs : dict
        Coefficients ``t`` of the treatment bridge ``q``.
    n_obs : int
    detail : dict
        ``por`` / ``por_se`` (outcome bridge only), ``pipw`` / ``pipw_se``
        (treatment bridge only), ``first_stage_F``, the range of ``q`` and
        the effective sample size it leaves in each arm.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> U = rng.normal(size=n)
    >>> D = (rng.random(n) < 1 / (1 + np.exp(-U))).astype(int)
    >>> df = pd.DataFrame({
    ...     "Y": 1.5 * D + 1.0 * U + rng.normal(size=n),
    ...     "D": D,
    ...     "Z": U + 0.5 * rng.normal(size=n),
    ...     "W": U + 0.5 * rng.normal(size=n),
    ... })
    >>> res = sp.proximal_regression(df, y="Y", treat="D", z_proxy="Z",
    ...                              w_proxy="W")
    >>> sorted(res.treatment_bridge_coefs)
    ['D', 'Z', 'intercept']
    """

    _citation_keys = ("cui2024semiparametric", "tchetgentchetgen2024introduction")

    ate: float
    se: float
    ci: tuple
    pvalue: float
    bridge_coefs: Dict[str, float]
    treatment_bridge_coefs: Dict[str, float]
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def propensity_coefs(self) -> Dict[str, float]:
        """Deprecated name of :attr:`treatment_bridge_coefs`.

        Up to 1.60 this held a logit of the treatment on ``(Z, X)``. That
        logit is no longer fitted.
        """
        warnings.warn(
            "ProximalRegResult.propensity_coefs is deprecated: no propensity "
            "score is fitted any more. The values are the coefficients of the "
            "treatment bridge q(Z, A, X); use treatment_bridge_coefs.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.treatment_bridge_coefs

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:  # pragma: no cover
        lo, hi = self.ci
        d = self.detail
        return (
            "Proximal Doubly Robust Estimator (Cui et al. 2024)\n"
            "--------------------------------------------------\n"
            f"  N     : {self.n_obs}\n"
            f"  ATE   : {self.ate:.4f}  (SE={self.se:.4f})\n"
            f"  CI    : [{lo:.4f}, {hi:.4f}]\n"
            f"  p     : {self.pvalue:.4f}\n"
            f"  outcome bridge only   : {d['por']:.4f}  (SE={d['por_se']:.4f})\n"
            f"  treatment bridge only : {d['pipw']:.4f}  (SE={d['pipw_se']:.4f})\n"
            f"  h coefs : {self.bridge_coefs}\n"
            f"  q coefs : {self.treatment_bridge_coefs}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"ProximalRegResult(ATE={self.ate:.4f})"


def _as_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _check_by_arm(by_arm: str, function: str) -> Tuple[bool, bool]:
    """``(outcome bridge by arm, treatment bridge by arm)``."""
    table = {
        "none": (False, False),
        "outcome": (True, False),
        "treatment": (False, True),
        "both": (True, True),
    }
    if by_arm not in table:
        raise MethodIncompatibility(
            f"{function}: by_arm={by_arm!r} is not one of {sorted(table)}.",
            recovery_hint="Use by_arm='none', 'outcome', 'treatment' or 'both'.",
        )
    return table[by_arm]


def _check_binary(D: np.ndarray, name: str, function: str) -> None:
    """The treatment must be 0/1 with both arms present."""
    values = np.unique(D)
    if not np.isin(values, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"{function}: the treatment must be 0/1; the estimator contrasts "
            f"D=1 with D=0. {name!r} has {len(values)} distinct values.",
            recovery_hint=(
                "For a continuous treatment use sp.proximal, which estimates "
                "the coefficient of the linear outcome bridge."
            ),
        )
    if len(values) < 2:
        raise DataInsufficient(
            f"{function}: every complete row has {name} = {values[0]:g}.",
            recovery_hint="Both treatment arms are needed.",
        )


def _report_fit(
    fit: _br.BridgeFit,
    D: np.ndarray,
    first_stage_F: Optional[float],
    function: str,
    stacklevel: int = 3,
) -> Dict[str, Any]:
    """Warn about weak or failing bridges and collect the diagnostics."""
    n1, n0 = fit.effective_sizes(D)
    share = min(n1 / D.sum(), n0 / (len(D) - D.sum()))

    def warn(message: str) -> None:
        warnings.warn(
            f"{function}: {message}", AssumptionWarning, stacklevel=stacklevel + 1
        )

    if first_stage_F is not None and first_stage_F < 10:
        warn(
            f"first-stage F = {first_stage_F:.2f} < 10. The treatment proxies "
            "move the outcome proxies weakly; the outcome bridge and its "
            "standard error are unreliable."
        )
    if not fit.solved:
        warn(
            "the treatment bridge cannot balance the sample (largest scaled "
            f"moment {fit.moment_gap:.2g}). The estimate then rests on the "
            "outcome bridge alone."
        )
    elif fit.overid_df > 0 and fit.overid_p < 0.01:
        warn(
            "the moments of the treatment bridge are rejected "
            f"(J = {fit.overid_stat:.1f}, p = {fit.overid_p:.2g}). The estimate "
            "then rests on the outcome bridge. by_arm='treatment' gives the "
            "treatment bridge more freedom."
        )
    if share < 0.05:
        warn(
            "the weights q(Z, A, X) are concentrated: the effective sample "
            f"size is {n1:.0f} of {int(D.sum())} treated and {n0:.0f} of "
            f"{int(len(D) - D.sum())} control rows. Normal intervals are not "
            "reliable here."
        )
    return {
        "por": fit.por,
        "por_se": fit.por_se,
        "pipw": fit.pipw,
        "pipw_se": fit.pipw_se,
        "first_stage_F": first_stage_F,
        "q_range": (float(fit.q.min()), float(fit.q.max())),
        "effective_n_treated": n1,
        "effective_n_control": n0,
        "treatment_bridge_solved": fit.solved,
        "overid_stat": fit.overid_stat if fit.overid_df > 0 else None,
        "overid_df": fit.overid_df,
        "overid_p": fit.overid_p if fit.overid_df > 0 else None,
    }


def proximal_regression(
    data: pd.DataFrame,
    y: str,
    treat: str,
    z_proxy: Union[str, Sequence[str]],
    w_proxy: Union[str, Sequence[str]],
    covariates: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    propensity_bounds: Optional[tuple] = None,
    by_arm: ByArm = "none",
) -> ProximalRegResult:
    """
    Proximal doubly robust estimate of the ATE (Cui et al. 2024).

    Two bridge functions replace the outcome regression and the inverse
    propensity score of the usual doubly robust estimator. Both use proxies
    of the unmeasured confounder. The estimate is consistent when either
    bridge is correctly specified.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome column.
    treat : str
        Binary treatment column (0/1).
    z_proxy : str or sequence of str
        Treatment proxies Z. They may depend on the confounder and the
        treatment but not on the outcome given those.
    w_proxy : str or sequence of str
        Outcome proxies W, as many as ``z_proxy``. They may depend on the
        confounder but not on the treatment given it.
    covariates : sequence of str, optional
        Measured covariates X.
    alpha : float, default 0.05
        One minus the level of the confidence interval.
    propensity_bounds : optional
        Deprecated and ignored. It clipped a propensity score that the
        estimator no longer uses.
    by_arm : {'none', 'outcome', 'treatment', 'both'}, default 'none'
        Which bridge gets separate coefficients for treated and control rows.
        ``'none'`` is the form of equations (13) and (14) of the paper, with
        one slope on W and X in both arms. Use ``'outcome'`` or ``'both'``
        when the effect varies with the confounder or with X.

    Returns
    -------
    ProximalRegResult
        ``ate``, ``se``, ``ci``, ``pvalue``, the coefficients of both bridges
        and, in ``detail``, the estimates that use one bridge only.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> U = rng.normal(size=n)                      # unmeasured
    >>> X = rng.normal(size=n)
    >>> D = (rng.random(n) < 1 / (1 + np.exp(-U - 0.5 * X))).astype(int)
    >>> df = pd.DataFrame({
    ...     "Y": 1.5 * D + 2.0 * U + X + rng.normal(size=n),
    ...     "D": D,
    ...     "X": X,
    ...     "Z": U + 0.5 * rng.normal(size=n),
    ...     "W": U + 0.5 * rng.normal(size=n),
    ... })
    >>> res = sp.proximal_regression(df, y="Y", treat="D", z_proxy="Z",
    ...                              w_proxy="W", covariates=["X"])
    >>> bool(abs(res.ate - 1.5) < 4 * res.se)
    True

    Notes
    -----
    With :math:`s = (-1)^{1 - A}`, the bridges are

    .. math::

       h(W, A, X) &= b_0 + b_a A + b_w' W + b_x' X \\\\
       q(Z, A, X) &= 1 + \\exp\\{s (t_0 + t_z' Z + t_a A + t_x' X)\\}

    and their coefficients solve equations (10) and (11) of the paper, that
    is the sample moments :math:`(Y - h)(1, Z, A, X) = 0` and
    :math:`s q (1, W, A, X) = (0, 0, 1, 0)`. The first is proximal two-stage
    least squares, so ``bridge_coefs['D']`` equals :func:`statspai.proximal`.

    The standard error is the sandwich of the stacked equations for both
    bridges and the effect. It has no finite-sample factor.

    With the default bridges the second set of moments balances every
    regressor of ``h`` exactly, and the doubly robust estimate then equals
    the one that uses the treatment bridge alone (``detail['pipw']``).

    If the moments of the treatment bridge have no root in the sample, its
    coefficients minimise them instead and an
    :class:`~statspai.exceptions.AssumptionWarning` says so. If they cannot be
    minimised either, :class:`~statspai.exceptions.ConvergenceFailure` is
    raised.

    When only the treatment bridge is right the estimate rests on its
    weights, which are large when the proxies nearly determine the treatment.
    The sandwich interval is then too short. Compare
    ``detail['effective_n_treated']`` and ``detail['effective_n_control']``
    with the size of each arm.

    .. versionchanged:: 1.61.0
        The weight on the residual is the treatment bridge of the paper. It
        was an inverse propensity score given ``(Z, X)``, which gave no
        protection against a wrong outcome bridge. The standard error now
        accounts for the estimation of both bridges.

    References
    ----------
    Cui, Pu, Shi, Miao & Tchetgen Tchetgen (2024). Semiparametric proximal
    causal inference. JASA 119(546), 1348-1359. [@cui2024semiparametric]
    """
    if propensity_bounds is not None:
        warnings.warn(
            "proximal_regression: propensity_bounds is deprecated and ignored. "
            "The estimator weights by a treatment bridge, not by a propensity "
            "score.",
            DeprecationWarning,
            stacklevel=2,
        )
    h_by_arm, q_by_arm = _check_by_arm(by_arm, "proximal_regression")
    z_cols, w_cols = _as_list(z_proxy), _as_list(w_proxy)
    X_cols = _as_list(covariates)
    k = (2 + len(w_cols) + len(X_cols)) * (2 if h_by_arm or q_by_arm else 1)
    df = clean_frame(
        data,
        [y, treat] + z_cols + w_cols + X_cols,
        function="proximal_regression",
        n_params=k,
    )
    if not z_cols or len(z_cols) != len(w_cols):
        raise IdentificationFailure(
            f"proximal_regression: {len(z_cols)} treatment proxies and "
            f"{len(w_cols)} outcome proxies. Both bridges are identified by "
            "these moments only when the numbers are equal and positive.",
            recovery_hint=(
                "Pass as many z_proxy as w_proxy columns. With more treatment "
                "proxies use sp.proximal (two-stage least squares) or "
                "sp.fortified_pci."
            ),
        )
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=float)
    Z = df[z_cols].to_numpy(dtype=float)
    W = df[w_cols].to_numpy(dtype=float)
    X = df[X_cols].to_numpy(dtype=float)
    _check_binary(D, treat, "proximal_regression")

    z_names = ["Z"] if len(z_cols) == 1 else z_cols
    w_names = ["W"] if len(w_cols) == 1 else w_cols
    design = _regression_design(
        D, Z, W, Z, W, X, h_by_arm, q_by_arm, z_names, w_names, X_cols
    )
    fit = _br.fit_bridges(Y, D, design, "proximal_regression")
    exog = np.column_stack([np.ones(n), D, X])
    detail = _report_fit(fit, D, _br.cragg_donald(W, Z, exog), "proximal_regression")
    detail["by_arm"] = by_arm

    ate, se = fit.pdr, fit.pdr_se
    crit = float(stats.norm.ppf(1 - alpha / 2))
    pval = float(2 * stats.norm.sf(abs(ate) / se)) if se > 0 else float("nan")
    out = ProximalRegResult(
        ate=ate,
        se=se,
        ci=(ate - crit * se, ate + crit * se),
        pvalue=pval,
        bridge_coefs=_br.named(design.h_names, fit.b),
        treatment_bridge_coefs=_br.named(design.q_names, fit.t),
        n_obs=n,
        detail=detail,
    )
    return with_level(out, alpha)


def _regression_design(
    D: np.ndarray,
    Zh: np.ndarray,
    Wh: np.ndarray,
    Zq: np.ndarray,
    Wq: np.ndarray,
    X: np.ndarray,
    h_by_arm: bool,
    q_by_arm: bool,
    z_names: Sequence[str],
    w_names: Sequence[str],
    x_names: Sequence[str],
) -> _br.BridgeDesign:
    """Equations (10), (11), (13) and (14) of Cui et al. (2024).

    ``h`` is built on ``Wh`` and instrumented by ``Zh``; ``q`` is built on
    ``Zq`` with moments in ``Wq``. The public function passes the same proxies
    twice. The tests pass a distorted copy to one side, which is how the
    paper checks double robustness.
    """
    n = len(D)
    one, a = np.ones(n), D[:, None]
    zero = np.zeros(n)
    H = [one, D, Wh, X]
    dH = [zero, one, 0 * Wh, 0 * X]
    G = [one, D, Zh, X]
    h_names = ["intercept", "D", *w_names, *x_names]
    if h_by_arm:
        H += [a * Wh, a * X]
        dH += [Wh, X]
        G += [a * Zh, a * X]
        h_names += [f"D:{m}" for m in (*w_names, *x_names)]
    V, q_names, back = _br.treatment_bridge_design(D, Zq, X, q_by_arm, z_names, x_names)
    WX = _br.standardize(np.hstack([Wq, X]))[0]
    base = np.column_stack([one, WX])
    if q_by_arm:
        N = np.hstack([a * base, (1 - a) * base])
        C = np.hstack([base, -base])
    else:
        N = np.column_stack([base, D])
        C = np.zeros_like(N)
        C[:, -1] = 1.0
    return _br.BridgeDesign(
        H=np.column_stack(H),
        dH=np.column_stack(dH),
        G=np.column_stack(G),
        V=V,
        N=N,
        C=C,
        h_names=h_names,
        q_names=q_names,
        q_to_raw=back,
    )


__all__ = ["proximal_regression", "ProximalRegResult"]
