"""
Linear-in-means peer-effects model (Manski 1993; Bramoullé, Djebbari
& Fortin 2009; Lee 2007).

For a network :math:`G` with row-normalised adjacency :math:`W`:

.. math::

    y_i = \\alpha + \\beta\\, \\bar y_{N(i)}
          + \\gamma\\, \\bar x_{N(i)} + \\delta\\, x_i + \\varepsilon_i.

The parameters are identified under the Bramoullé-Djebbari-Fortin
2009 exclusion restriction: there must exist a pair of nodes at
network distance 2 who are not directly connected (so :math:`W^2 x`
is not colinear with :math:`W x`).

We estimate by 2SLS with instruments :math:`W^2 x, W^3 x, \\ldots` for
the endogenous :math:`W y`.

References
----------
Manski, C. F. (1993). "Identification of endogenous social effects:
the reflection problem." *Review of Economic Studies*, 60(3), 531-542. [@manski1993identification]

Bramoullé, Y., Djebbari, H., & Fortin, B. (2009). "Identification of
peer effects through social networks." *Journal of Econometrics*, 150(1), 41-55. [@bramoull2009identification]

Lee, L. F. (2007). "Identification and estimation of econometric
models with group interactions, contextual factors and fixed effects."
*Journal of Econometrics*, 140(2), 333-374. [@lee2007identification]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core._reframe import reframe


@dataclass
class PeerEffectsResult(ResultProtocolMixin):
    """Container for :func:`peer_effects` linear-in-means estimates.

    Attributes
    ----------
    endogenous_peer : float
        The estimated endogenous peer effect ``beta`` (coefficient on ``WY``).
    contextual_peer : dict
        Contextual peer effects (``gamma``) per covariate.
    direct : dict
        Own-covariate (``delta``) coefficients.
    coefficients : pandas.DataFrame
        Full coefficient table with ``variable``, ``coef`` and ``se``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 80
    >>> W = np.zeros((n, n))
    >>> for i in range(n - 1):
    ...     W[i, i + 1] = 1
    ...     W[i + 1, i] = 1
    >>> x = rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 0.8 * x + rng.normal(size=n), "x": x})
    >>> res = sp.peer_effects(df, y="y", covariates=["x"], W=W)
    >>> isinstance(res, sp.PeerEffectsResult)
    True
    >>> isinstance(res.endogenous_peer, float)
    True
    """

    _citation_keys = (
        "manski1993identification",
        "bramoull2009identification",
        "lee2007identification",
    )

    endogenous_peer: float  # beta (mean of neighbors' y)
    contextual_peer: Dict[str, float]  # gamma per covariate
    direct: Dict[str, float]  # delta per covariate
    se: Dict[str, float]
    ci: Dict[str, tuple]
    n_obs: int
    coefficients: pd.DataFrame
    detail: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:  # pragma: no cover
        return (
            "Linear-in-Means Peer Effects (Bramoullé-Djebbari-Fortin 2009)\n"
            "-------------------------------------------------------------\n"
            f"  endogenous peer beta : {self.endogenous_peer:+.4f}\n"
            f"  N                    : {self.n_obs}\n"
            f"  coefficients:\n{self.coefficients.to_string(index=False)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"PeerEffectsResult(beta={self.endogenous_peer:+.4f})"


def _row_normalise(W: np.ndarray) -> np.ndarray:
    rs = W.sum(axis=1, keepdims=True)
    rs = np.where(rs == 0, 1.0, rs)
    return np.asarray(W / rs)


def peer_effects(
    data: pd.DataFrame,
    y: str,
    covariates: Sequence[str],
    W: Any,
    include_contextual: bool = True,
    alpha: float = 0.05,
) -> PeerEffectsResult:
    """
    Fit the linear-in-means peer-effects model via 2SLS.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    covariates : sequence of str
    W : ndarray or W-like with ``.full()`` / ``.toarray()``.
    include_contextual : bool, default True
        Include the contextual peer effect (W X) as regressors.
    alpha : float, default 0.05

    Returns
    -------
    PeerEffectsResult

    References
    ----------
    bramoull2009identification

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 80
    >>> W = np.zeros((n, n))  # path network: BDF exclusion restriction holds
    >>> for i in range(n - 1):
    ...     W[i, i + 1] = 1
    ...     W[i + 1, i] = 1
    >>> x = rng.normal(size=n)
    >>> rs = W.sum(1, keepdims=True)
    >>> Wn = W / np.where(rs == 0, 1, rs)
    >>> y = 1.0 + 0.3 * (Wn @ x) + 0.8 * x + 0.5 * rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.peer_effects(df, y="y", covariates=["x"], W=W)
    >>> res.coefficients["variable"].tolist()
    ['(Intercept)', 'WY', 'x', 'W*x']
    >>> res.n_obs
    80
    """
    cov = list(covariates)
    df = data[[y] + cov].dropna().reset_index(drop=True)
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    X = df[cov].to_numpy(dtype=float) if cov else np.zeros((n, 0))

    if hasattr(W, "full"):
        full = W.full()
        # StatsPAI ``W.full()`` returns the dense (n, n) array; libpysal's
        # ``W.full()`` returns a ``(array, ids)`` tuple. Accept both.
        if isinstance(full, tuple):
            full = full[0]
        W_mat = np.asarray(full, dtype=float)
    elif hasattr(W, "toarray"):
        W_mat = np.asarray(W.toarray(), dtype=float)
    else:
        W_mat = np.asarray(W, dtype=float)
    W_mat = _row_normalise(W_mat)

    WY = W_mat @ Y
    WX = W_mat @ X if X.shape[1] > 0 else np.zeros((n, 0))
    W2X = W_mat @ WX if WX.shape[1] > 0 else np.zeros((n, 0))
    W3X = W_mat @ W2X if W2X.shape[1] > 0 else np.zeros((n, 0))

    # Build design: [1, WY, X, optionally WX]; WY is the endogenous regressor.
    cols = ["(Intercept)", "WY"]
    full = np.column_stack([np.ones(n), WY])
    if X.shape[1] > 0:
        full = np.column_stack([full, X])
        cols += cov
    if include_contextual and X.shape[1] > 0:
        full = np.column_stack([full, WX])
        cols += [f"W*{c}" for c in cov]

    # Instruments: [1, X, WX, W^2 X, W^3 X]
    instr_list: List[np.ndarray] = [np.ones(n)]
    if X.shape[1] > 0:
        instr_list += [X, WX, W2X, W3X]
    instruments = np.column_stack(instr_list) if instr_list else np.ones((n, 1))

    # W^3 X of a Unix timestamp beside a constant leaves no digits in Z'Z.
    # Two-stage least squares depends on the span of the instruments only, and
    # the coefficients are mapped back from regressors of ordinary size.
    frame = reframe(full, intercept=0)
    full = frame.Z
    instruments = reframe(instruments, intercept=0).Z

    # 2SLS
    # Projection applied, not formed (the n x n PZ was O(n^2) memory).
    X_hat = instruments @ (_pinv(instruments.T @ instruments) @ (instruments.T @ full))
    # Bramoulle, Djebbari & Fortin (2009): the model is identified only when
    # the instruments move WY independently of [1, X, WX]. In complete groups
    # of one size (I, G, G^2 linearly dependent) they do not; pinv then
    # returned a minimum-norm "estimate" with a small SE (0.67 +/- 0.03 for
    # a true 0.3) until 2026-10.
    rank = int(_matrix_rank(X_hat))
    if rank < full.shape[1]:
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            "peer_effects: the instruments W^2 X, W^3 X do not move WY "
            "independently of the exogenous regressors (projected design has "
            f"rank {rank} < {full.shape[1]}); the peer effects are not "
            "identified. This is the reflection problem, e.g. complete groups "
            "of equal size.",
            recovery_hint=(
                "Identification needs intransitive triads (friends of friends "
                "who are not friends) or groups of different sizes; with "
                "include_contextual=False the endogenous effect may be "
                "identified from W X alone."
            ),
            diagnostics={"rank": rank, "n_regressors": int(full.shape[1])},
        )
    beta = _pinv(X_hat.T @ full) @ X_hat.T @ Y
    resid = Y - full @ beta
    vcov = (
        _pinv(X_hat.T @ full)
        @ ((X_hat * (resid**2)[:, None]).T @ X_hat)
        @ _pinv(X_hat.T @ full).T
    )
    beta, vcov = frame.coef(beta), frame.vcov(vcov)
    se = np.sqrt(np.diag(vcov))

    crit = float(stats.norm.ppf(1 - alpha / 2))
    ci_map: Dict[str, tuple] = {}
    se_map: Dict[str, float] = {}
    for i, name in enumerate(cols):
        se_map[name] = float(se[i])
        ci_map[name] = (float(beta[i] - crit * se[i]), float(beta[i] + crit * se[i]))

    coef_df = pd.DataFrame({"variable": cols, "coef": beta, "se": se})

    # Extract beta (WY coefficient) and gamma/delta
    beta_peer = float(beta[cols.index("WY")])
    contextual = {}
    direct = {}
    for i, name in enumerate(cols):
        if name.startswith("W*"):
            contextual[name[2:]] = float(beta[i])
        elif name in cov:
            direct[name] = float(beta[i])

    _result = PeerEffectsResult(
        endogenous_peer=beta_peer,
        contextual_peer=contextual,
        direct=direct,
        se=se_map,
        ci=ci_map,
        n_obs=n,
        coefficients=coef_df,
        detail={"include_contextual": include_contextual},
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.interference.peer_effects",
            params={
                "y": y,
                "covariates": list(covariates),
                "include_contextual": include_contextual,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = ["peer_effects", "PeerEffectsResult"]
