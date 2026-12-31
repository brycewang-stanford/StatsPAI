"""
Conjugate Bayesian multivariate regression: ``sp.conjugate_mvreg``.

``Y = X B + U`` with the rows of ``U`` independent ``N(0, Sigma)``. Under
the matrix-normal inverse-Wishart prior

    B | Sigma ~ MN(B0, V0, Sigma)      (vec B ~ N(vec B0, Sigma (x) V0))
    Sigma     ~ IW(nu0, Psi0)          (mean Psi0 / (nu0 - m - 1))

the posterior is of the same form, with

    Vn   = (V0^-1 + X'X)^-1
    Bn   = Vn (V0^-1 B0 + X'Y)
    Psin = Psi0 + Y'Y + B0' V0^-1 B0 - Bn' Vn^-1 Bn
    nun  = nu0 + n,

and the marginal posterior of ``B`` is matrix-variate t. Nothing is
simulated: means, standard deviations, intervals and the marginal
likelihood are exact. The posterior core is shared with
``sp.bvar(prior='conjugate')``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._core import rinvwishart, rows_by_position


def mniw_posterior(
    Y: np.ndarray,
    X: np.ndarray,
    B0: np.ndarray,
    V0: np.ndarray,
    nu0: float,
    Psi0: np.ndarray,
) -> Dict[str, Any]:
    """Posterior parameters and log marginal likelihood of the MNIW model.

    Parameters
    ----------
    Y : ndarray (n, m)
    X : ndarray (n, k)
    B0 : ndarray (k, m)
    V0 : ndarray (k, k)
        Row covariance of the prior on ``B`` (positive definite).
    nu0 : float
        Prior degrees of freedom of ``Sigma`` (> m - 1).
    Psi0 : ndarray (m, m)
        Prior scale of ``Sigma`` (positive definite).

    Returns
    -------
    dict
        ``Bn``, ``Vn``, ``Psin``, ``nun`` and ``log_ml`` (the log density
        of ``Y`` given ``X`` with ``B`` and ``Sigma`` integrated out).
    """
    n, m = Y.shape
    V0_inv = linalg.inv(V0)
    prec = V0_inv + X.T @ X
    Vn = linalg.inv(prec)
    Vn = 0.5 * (Vn + Vn.T)
    Bn = Vn @ (V0_inv @ B0 + X.T @ Y)
    Psin = Psi0 + Y.T @ Y + B0.T @ V0_inv @ B0 - Bn.T @ prec @ Bn
    Psin = 0.5 * (Psin + Psin.T)
    nun = float(nu0 + n)
    logdet = lambda a: float(np.linalg.slogdet(a)[1])  # noqa: E731
    log_ml = (
        -0.5 * n * m * np.log(np.pi)
        + 0.5 * m * (logdet(Vn) - logdet(V0))
        + 0.5 * nu0 * logdet(Psi0)
        - 0.5 * nun * logdet(Psin)
        + special.multigammaln(nun / 2.0, m)
        - special.multigammaln(nu0 / 2.0, m)
    )
    return {"Bn": Bn, "Vn": Vn, "Psin": Psin, "nun": nun, "log_ml": float(log_ml)}


def mniw_moments(post: Dict[str, Any], m: int) -> Dict[str, np.ndarray]:
    """Posterior means and standard deviations of ``B`` and ``Sigma``.

    ``B`` has the matrix t marginal with ``nun - m + 1`` degrees of freedom;
    element ``(i, j)`` has scale ``sqrt(Vn_ii Psin_jj / (nun - m + 1))`` and
    variance ``Vn_ii Psin_jj / (nun - m - 1)``. ``Sigma`` moments are those
    of the inverse Wishart.
    """
    Vn, Psin, nun = post["Vn"], post["Psin"], post["nun"]
    if not nun > m + 3:
        raise DataInsufficient(
            f"The posterior degrees of freedom {nun:g} must exceed m + 3 = "
            f"{m + 3} for the posterior variances to exist; add observations "
            "or raise prior_df."
        )
    dv = np.diag(Vn)[:, None]
    dp = np.diag(Psin)[None, :]
    t_df = nun - m + 1.0
    b_scale = np.sqrt(dv * dp / t_df)
    b_sd = np.sqrt(dv * dp / (nun - m - 1.0))
    s_mean = Psin / (nun - m - 1.0)
    dd = np.diag(Psin)
    s_var = ((nun - m + 1.0) * Psin**2 + (nun - m - 1.0) * np.outer(dd, dd)) / (
        (nun - m) * (nun - m - 1.0) ** 2 * (nun - m - 3.0)
    )
    return {
        "b_mean": post["Bn"],
        "b_sd": b_sd,
        "b_scale": b_scale,
        "t_df": np.asarray(t_df),
        "sigma_mean": s_mean,
        "sigma_sd": np.sqrt(s_var),
    }


@dataclass
class ConjugateMVRegResult(ResultProtocolMixin):
    """Result of :func:`conjugate_mvreg`.

    Attributes
    ----------
    params : DataFrame
        Posterior mean of ``B``: one row per regressor, one column per
        outcome.
    table : DataFrame
        One row per coefficient (``outcome:regressor``): ``mean``, ``sd``,
        ``lower``, ``median``, ``upper`` (matrix-t marginals, exact).
    sigma : DataFrame
        Posterior mean of ``Sigma``; ``sigma_sd`` its standard deviations.
    log_marginal_likelihood : float
        ``log p(Y | X)`` under the prior, for Bayes factors.
    posterior : dict
        ``Bn``, ``Vn``, ``Psin``, ``nun``: the posterior is
        ``B | Sigma ~ MN(Bn, Vn, Sigma)``, ``Sigma ~ IW(nun, Psin)``.
    prior : dict
        ``B0``, ``V0``, ``nu0``, ``Psi0``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=100)})
    >>> df["y1"] = 1 + df["x"] + rng.normal(size=100)
    >>> df["y2"] = -df["x"] + rng.normal(size=100)
    >>> fit = sp.conjugate_mvreg("y1 + y2 ~ x", df)
    >>> fit.params.shape
    (2, 2)
    >>> draws = fit.sample(200, seed=1)
    >>> draws.shape
    (200, 7)
    """

    params: pd.DataFrame
    table: pd.DataFrame
    sigma: pd.DataFrame
    sigma_sd: pd.DataFrame
    log_marginal_likelihood: float
    posterior: Dict[str, Any]
    prior: Dict[str, Any]
    formula: str
    n_obs: int
    level: float = 0.95
    model_info: Dict[str, Any] = field(default_factory=dict)

    def sample(self, draws: int = 1000, seed: Optional[int] = None) -> pd.DataFrame:
        """Independent draws of ``(B, Sigma)`` from the exact posterior.

        Columns are the coefficients (``outcome:regressor``) followed by the
        lower triangle of ``Sigma`` (``Sigma[a,b]``). Use them for
        functions of the parameters (ratios, impulse responses).
        """
        if int(draws) < 1:
            raise MethodIncompatibility(
                f"ConjugateMVRegResult.sample: draws must be a positive "
                f"integer, got {draws!r}."
            )
        rng = np.random.default_rng(seed)
        Bn, Vn = self.posterior["Bn"], self.posterior["Vn"]
        Psin, nun = self.posterior["Psin"], self.posterior["nun"]
        k, m = Bn.shape
        Lv = linalg.cholesky(Vn, lower=True)
        tril = np.tril_indices(m)
        out = np.empty((int(draws), k * m + len(tril[0])))
        for s in range(int(draws)):
            S = rinvwishart(rng, nun, Psin)
            Ls = linalg.cholesky(S, lower=True)
            B = Bn + Lv @ rng.standard_normal((k, m)) @ Ls.T
            out[s, : k * m] = B.T.ravel()
            out[s, k * m :] = S[tril]
        outcomes = list(self.params.columns)
        names = list(self.table.index) + [
            f"Sigma[{outcomes[a]},{outcomes[b]}]" for a, b in zip(*tril)
        ]
        return pd.DataFrame(out, columns=names)

    def summary(self) -> str:
        lines = [
            "Conjugate Bayesian multivariate regression (matrix-normal "
            "inverse-Wishart prior, exact posterior)",
            f"  n = {self.n_obs}, outcomes = {list(self.params.columns)}",
            f"  log marginal likelihood = {self.log_marginal_likelihood:.4f}",
            "",
            self.table.round(4).to_string(),
            "",
            "Posterior mean of Sigma:",
            self.sigma.round(4).to_string(),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _as_matrix(value: Any, shape: Tuple[int, int], what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape != shape:
        raise MethodIncompatibility(f"{what} must be a scalar or of shape {shape}.")
    return arr


def _row_cov(value: Any, k: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        out = np.eye(k) * float(arr)
    elif arr.ndim == 1 and arr.size == k:
        out = np.diag(arr)
    elif arr.shape == (k, k):
        out = 0.5 * (arr + arr.T)
    else:
        raise MethodIncompatibility(
            f"prior_var must be a scalar, a {k}-vector or a {k} x {k} matrix."
        )
    if not np.all(np.isfinite(out)) or np.linalg.eigvalsh(out).min() <= 0:
        raise MethodIncompatibility("prior_var must be positive definite.")
    return out


def _split_outcomes(formula: str) -> Tuple[List[str], str]:
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise MethodIncompatibility(
            "formula must read 'y1 + y2 + ... ~ x1 + x2 + ...'."
        )
    lhs, rhs = formula.split("~")
    outcomes = [s.strip() for s in lhs.split("+") if s.strip()]
    if len(outcomes) < 2:
        raise MethodIncompatibility(
            "conjugate_mvreg needs at least two outcomes on the left of '~' "
            "(use sp.bayes_regress for one)."
        )
    if len(set(outcomes)) != len(outcomes):
        raise MethodIncompatibility("The outcomes must be different columns.")
    return outcomes, rhs.strip()


def conjugate_mvreg(
    formula: str,
    data: pd.DataFrame,
    prior_mean: Any = 0.0,
    prior_var: Any = 100.0,
    prior_df: Optional[float] = None,
    prior_scale: Any = None,
    level: float = 0.95,
) -> ConjugateMVRegResult:
    """Bayesian multivariate regression with the conjugate prior, in closed form.

    Every outcome is regressed on the same regressors with correlated
    errors. Under the matrix-normal inverse-Wishart prior the posterior,
    its moments, credible intervals and the marginal likelihood are exact;
    nothing is simulated (``sp.bayes_sur`` is the Gibbs sampler for the
    non-conjugate prior and for different regressors per equation).

    Parameters
    ----------
    formula : str
        ``'y1 + y2 ~ x1 + x2'``: outcomes on the left, the common
        regressors on the right (an intercept unless removed). Rows with
        a missing value in any of them are dropped.
    data : DataFrame
    prior_mean : float or array of shape (k, m), default 0
        ``B0``, the prior mean of the coefficient matrix (rows: regressors
        in design order, columns: outcomes).
    prior_var : float, k-vector or (k, k) array, default 100
        ``V0``: ``vec(B) | Sigma ~ N(vec(B0), Sigma (x) V0)``. A scalar
        ``c`` is ``c I``.
    prior_df : float, optional
        ``nu0`` of the inverse-Wishart prior on ``Sigma``; default
        ``m + 1`` (``m`` outcomes), the default of ``sp.bayes_sur``.
    prior_scale : float or (m, m) array, optional
        ``Psi0``; a scalar ``s`` is ``s I``. Default ``0.02 I``, as
        ``sp.bayes_sur``: it adds 0.02 to each residual sum of squares.
    level : float, default 0.95
        Mass of the equal-tailed credible intervals.

    Returns
    -------
    ConjugateMVRegResult

    Notes
    -----
    The posterior is ``B | Sigma, Y ~ MN(Bn, Vn, Sigma)`` and
    ``Sigma | Y ~ IW(nun, Psin)`` with ``Vn = (V0^-1 + X'X)^-1``,
    ``Bn = Vn (V0^-1 B0 + X'Y)``,
    ``Psin = Psi0 + Y'Y + B0' V0^-1 B0 - Bn' Vn^-1 Bn`` and
    ``nun = nu0 + n``. Each coefficient's marginal is a scaled t with
    ``nun - m + 1`` degrees of freedom. The log marginal likelihood is
    ``-nm/2 log(pi) + m/2 log(|Vn| / |V0|) + nu0/2 log|Psi0|
    - nun/2 log|Psin| + log G_m(nun/2) - log G_m(nu0/2)``.
    When ``Psi0`` is more than a quarter of ``Psin`` (by trace) an
    ``AssumptionWarning`` says the prior on ``Sigma`` is not weak.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=100)})
    >>> df["y1"] = 1 + df["x"] + rng.normal(size=100)
    >>> df["y2"] = -df["x"] + rng.normal(size=100)
    >>> fit = sp.conjugate_mvreg("y1 + y2 ~ x", df)
    >>> list(fit.table.index)
    ['y1:Intercept', 'y1:x', 'y2:Intercept', 'y2:x']
    >>> bool(fit.log_marginal_likelihood < 0)
    True
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"data must be a pandas DataFrame; got {type(data).__name__}."
        )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    outcomes, rhs = _split_outcomes(formula)
    missing = [c for c in outcomes if c not in data.columns]
    if missing:
        raise MethodIncompatibility(f"Outcome columns not in data: {missing}.")
    data = rows_by_position(data)
    full = data.dropna(subset=outcomes)
    y_df, X_df = create_design_matrices(f"{outcomes[0]} ~ {rhs}", full)
    Y = full.loc[X_df.index, outcomes].to_numpy(dtype=float)
    X = np.asarray(X_df, dtype=float)
    xnames = [str(c) for c in X_df.columns]
    n, m = Y.shape
    k = X.shape[1]
    dropped = data.shape[0] - n
    if dropped:
        warnings.warn(
            f"conjugate_mvreg: {dropped} row(s) with missing values dropped.",
            AssumptionWarning,
            stacklevel=2,
        )
    if n <= k + m + 3:
        raise DataInsufficient(f"{n} complete observations for {k * m} coefficients.")
    if _matrix_rank(X) < k:
        raise MethodIncompatibility("The regressors are collinear.")
    B0 = _as_matrix(prior_mean, (k, m), "prior_mean")
    V0 = _row_cov(prior_var, k)
    nu0 = float(m + 1) if prior_df is None else float(prior_df)
    if not nu0 > m - 1:
        raise MethodIncompatibility(f"prior_df must exceed m - 1 = {m - 1}.")
    if prior_scale is None:
        Psi0 = 0.02 * np.eye(m)
    else:
        sc = np.asarray(prior_scale, dtype=float)
        Psi0 = np.eye(m) * float(sc) if sc.ndim == 0 else 0.5 * (sc + sc.T)
        if Psi0.shape != (m, m) or np.linalg.eigvalsh(Psi0).min() <= 0:
            raise MethodIncompatibility(
                f"prior_scale must be a positive scalar or an {m} x {m} "
                "positive definite matrix."
            )
    post = mniw_posterior(Y, X, B0, V0, nu0, Psi0)
    mom = mniw_moments(post, m)
    share = float(np.trace(Psi0) / np.trace(post["Psin"]))
    if share > 0.25:
        warnings.warn(
            f"conjugate_mvreg: the prior scale of Sigma is {share:.0%} of the "
            "posterior scale; the prior is not weak. Lower prior_scale or "
            "check the units of the outcomes.",
            AssumptionWarning,
            stacklevel=2,
        )
    names = [f"{yo}:{xn}" for yo in outcomes for xn in xnames]
    t_df = float(mom["t_df"])
    q = float(stats.t.ppf(0.5 + level / 2.0, t_df))
    mean = mom["b_mean"].T.ravel()
    scale = mom["b_scale"].T.ravel()
    table = pd.DataFrame(
        {
            "mean": mean,
            "sd": mom["b_sd"].T.ravel(),
            "lower": mean - q * scale,
            "median": mean,
            "upper": mean + q * scale,
            "prob_positive": stats.t.sf(-mean / scale, t_df),
        },
        index=names,
    )
    return ConjugateMVRegResult(
        params=pd.DataFrame(mom["b_mean"], index=xnames, columns=outcomes),
        table=table,
        sigma=pd.DataFrame(mom["sigma_mean"], index=outcomes, columns=outcomes),
        sigma_sd=pd.DataFrame(mom["sigma_sd"], index=outcomes, columns=outcomes),
        log_marginal_likelihood=post["log_ml"],
        posterior={k_: v for k_, v in post.items() if k_ != "log_ml"},
        prior={"B0": B0, "V0": V0, "nu0": nu0, "Psi0": Psi0},
        formula=formula,
        n_obs=int(n),
        level=level,
        model_info={"prior_share_sigma": share, "t_df": t_df},
    )
