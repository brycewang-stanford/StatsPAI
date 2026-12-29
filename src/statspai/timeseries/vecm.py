"""Vector error-correction model by Johansen's maximum likelihood.

With ``K`` series integrated of order one and ``r`` cointegrating relations,

    dY_t = alpha (beta' Y_{t-1} + mu) + sum_i Gamma_i dY_{t-i} + gamma + e_t

``beta`` (``K x r``) holds the long-run relations, ``alpha`` the speed at
which each series corrects a deviation from them, and the ``Gamma_i`` the
short-run dynamics. ``beta`` is identified by Johansen's normalisation: its
first ``r`` rows are the identity matrix.

The estimates and standard errors follow Stata's ``vec``: coefficient
standard errors use the residual covariance with divisor ``T - d`` (``d``
coefficients per equation), fit statistics use the maximum-likelihood one.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._vecm_result import VECResult
from .ardl import _check_alpha
from .var import _consecutive_rows, _require_independent_series

__all__ = ["vec", "VECResult"]

_TREND_ALIASES = {
    "n": "n", "none": "n",
    "rc": "rc", "rconstant": "rc",
    "c": "c", "constant": "c",
    "rt": "rt", "rtrend": "rt",
    "ct": "ct", "trend": "ct",
}  # fmt: skip


def _residualise(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    if Z.shape[1] == 0:
        return A
    out: np.ndarray = A - Z @ _lstsq(Z, A, rcond=None)[0]
    return out


def vec(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    rank: int = 1,
    trend: str = "c",
    alpha: float = 0.05,
    alpha_constraints: Optional[Any] = None,
    beta_constraints: Optional[Any] = None,
    exog: Optional[Sequence[str]] = None,
    season: Optional[int] = None,
) -> VECResult:
    """Vector error-correction model (Johansen maximum likelihood).

    Parameters
    ----------
    data : pandas.DataFrame
        The series in levels, in time order.
    variables : sequence of str, optional
        The series of the system. Default: every numeric column. Their order
        matters for the normalisation: the first ``rank`` are the ones each
        cointegrating relation is solved for.
    lags : int, default 1
        Number of lagged **differences**, as in :func:`statspai.johansen`.
        Stata's ``vec, lags(p)`` counts lags of the levels: ``lags = p - 1``.
    rank : int, default 1
        Number of cointegrating relations, ``1 <= rank < K``. Choose it
        with :func:`statspai.johansen`.
    trend : {'c', 'rc', 'n', 'rt', 'ct'}, default 'c'
        ``'c'``: unrestricted constant (the levels may drift); ``'rc'``:
        constant inside the cointegrating relation only; ``'n'``: no
        deterministic term; ``'rt'``: a linear trend inside the relation and
        an unrestricted constant; ``'ct'``: unrestricted constant and trend
        (a quadratic trend in the levels). Stata's names ``constant`` /
        ``rconstant`` / ``none`` / ``rtrend`` / ``trend`` are accepted.
    alpha : float, default 0.05
        One minus the confidence level of the limits of ``tidy()``. The
        attribute ``alpha`` of the result is the adjustment matrix.
    alpha_constraints : str, list of str or dict, optional
        Linear restrictions on the adjustment coefficients (Stata's ``vec
        ..., aconstraints()``), written ``"[D_<variable>]L._ce<j> = value"``
        or ``"D_<variable>:L1._ce<j> = value"``; linear combinations such as
        ``"[D_y]L._ce1 - [D_x]L._ce1 = 0"`` are allowed.
    beta_constraints : str, list of str or dict, optional
        Linear restrictions on the cointegrating vectors (Stata's
        ``bconstraints()``), written ``"[_ce<j>]<variable> = value"`` (rows
        ``_cons`` / ``_trend`` with ``trend='rc'`` / ``'rt'``). They
        replace the default normalisation, so they must identify ``beta``
        (``r`` restrictions per relation, e.g. a 1 and ``r - 1`` zeros).
        With either kind of restriction the model is estimated by restricted
        maximum likelihood (the switching algorithm), the short-run
        coefficients by seemingly unrelated regression under the alpha
        restrictions, and ``restriction_test`` holds the likelihood-ratio
        test against the unrestricted model when there are
        over-identifying restrictions.
    exog : sequence of str, optional
        Columns of ``data`` that enter every equation unrestricted, dated
        like the differences (Stata's ``vec, sindicators()``, the
        ``dumvar=`` of ``urca::ca.jo``): seasonal or intervention dummies.
        They are partialled out before the reduced-rank regression and
        reported in ``coefs`` after the lagged differences.
    season : int, optional
        Add ``season - 1`` centred seasonal dummies (``sd1`` ...), as
        ``urca::ca.jo(season=)``; the first row of ``data`` is the first
        season. With a constant they span the same space as Stata's 0/1
        indicators (``vec, sindicators()``), so ``alpha``, ``beta``, the
        short-run coefficients and the likelihood are the same and only
        the constant and the dummy coefficients differ.

    Returns
    -------
    VECResult
        ``alpha``, ``beta`` (with ``beta_se``), per-equation coefficient
        tables in ``coefs``, the log likelihood and information criteria,
        and the methods ``equation_table()``, ``stability()``,
        ``lm_test()`` and ``summary()``.

    Notes
    -----
    With an unrestricted constant ``v`` the model writes ``v = alpha * mu +
    gamma`` with ``gamma`` orthogonal to ``alpha``: ``mu`` is reported as
    the constant of the cointegrating relation (no standard error, it is
    not separately estimated) and ``gamma`` as the constant of each
    equation.

    The coefficient standard errors use the residual covariance over ``T -
    d`` with ``d = floor(n_params / K)``, the parameters of the whole model
    (short-run coefficients, ``alpha`` and the free elements of ``beta``)
    averaged over the equations, rounded down: Stata's ``vec`` convention.
    ``n_params`` is reported on the result.

    The cointegrating vector is super-consistent, but its normalisation is a
    choice: a relation that is insignificant in the first variable cannot be
    solved for it. If ``alpha`` of an equation is not different from zero,
    that series is weakly exogenous for the long-run parameters.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> common = np.cumsum(rng.normal(size=400))
    >>> df = pd.DataFrame({
    ...     "y": common + rng.normal(scale=0.5, size=400),
    ...     "x": 0.5 * common + rng.normal(scale=0.5, size=400),
    ... })
    >>> fit = sp.vec(df, ["y", "x"], lags=1, rank=1)
    >>> bool(abs(fit.beta.loc["x", "_ce1"] + 2.0) < 0.3)
    True
    >>> int(fit.stability().attrs["unit_moduli"])
    1

    References
    ----------
    johansen1991estimation; lutkepohl2005new; boswijk2004identifying
    """
    case = _TREND_ALIASES.get(str(trend).lower())
    if case is None:
        raise MethodIncompatibility(
            f"sp.vec: trend={trend!r} is not one of 'c', 'rc', 'n', 'rt', 'ct' "
            "(or Stata's constant / rconstant / none / rtrend / trend).",
            recovery_hint="Use trend='c' for an unrestricted constant.",
        )
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = list(variables)
    check_columns(data, {"variables": names}, function="sp.vec")
    if len(names) < 2:
        raise MethodIncompatibility(
            "sp.vec needs at least two series.",
            recovery_hint="Name the series of the system.",
        )
    k = len(names)
    lags, rank = int(lags), int(rank)
    if lags < 0 or not 1 <= rank < k:
        raise MethodIncompatibility(
            f"sp.vec: lags={lags}, rank={rank} with {k} series; need lags >= 0 "
            f"and 1 <= rank <= {k - 1}.",
            recovery_hint="rank = K means the levels are stationary (fit "
            "sp.var); rank = 0 means no cointegration (fit a VAR in "
            "differences).",
        )
    _check_alpha(alpha, "sp.vec")
    from ._coint_exog import check_full_rank, levels_and_exog

    levels, extra, extra_names, phase = levels_and_exog(
        data, names, exog, season, "sp.vec"
    )
    n_dummies = phase[0] - 1 if phase else 0
    used = names + extra_names[: len(extra_names) - n_dummies]
    sample_index = _consecutive_rows(data[used], "sp.vec").index
    _require_independent_series(levels, names, "sp.vec", constant=case != "n")
    n = levels.shape[0]
    T = n - lags - 1
    n_ex = len(extra_names)
    d = rank + k * lags + n_ex + {"n": 0, "rc": 0, "c": 1, "rt": 1, "ct": 2}[case]
    if T <= d + k:
        raise DataInsufficient(
            f"sp.vec: {n} observations are too few for {lags} lagged "
            f"difference(s) of {k} series.",
            recovery_hint="Use fewer lags or a longer sample.",
        )

    dY = np.diff(levels, axis=0)
    target = dY[lags:]
    lagged_levels = levels[lags:-1]
    blocks = [dY[lags - j : len(dY) - j] for j in range(1, lags + 1)]
    Z = np.hstack(blocks) if blocks else np.empty((T, 0))
    if n_ex:
        # dated like the differences they explain
        Z = np.column_stack([Z, extra[lags + 1 :]])
    # the trend counts the estimation sample: 1 at its first observation
    # (Stata's convention; it fixes the constants, not the slopes)
    clock = np.arange(1, T + 1, dtype=float)
    if case in ("c", "rt", "ct"):
        Z = np.column_stack([Z, np.ones(T)])
    if case == "ct":
        Z = np.column_stack([Z, clock])
    if case == "rc":
        lagged_levels = np.column_stack([lagged_levels, np.ones(T)])
    elif case == "rt":
        # the relation is dated t - 1, and so is its trend
        lagged_levels = np.column_stack([lagged_levels, clock - 1.0])
    k1 = lagged_levels.shape[1]
    if n_ex:
        check_full_rank(Z, extra_names, "sp.vec")

    R0, R1 = _residualise(target, Z), _residualise(lagged_levels, Z)
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    chol = np.linalg.cholesky(S11)
    chol_inv = np.linalg.inv(chol)
    sym = chol_inv @ S01.T @ np.linalg.solve(S00, S01) @ chol_inv.T
    eigvals, eigvecs = np.linalg.eigh((sym + sym.T) / 2.0)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    V = chol_inv.T @ eigvecs[:, order]
    head = V[:rank, :rank]
    if abs(np.linalg.det(head)) < 1e-12:
        raise MethodIncompatibility(
            "sp.vec: the cointegrating relation cannot be normalised on the "
            f"first {rank} variable(s); they do not enter it.",
            recovery_hint="Reorder `variables` so that a series that belongs "
            "to the long-run relation comes first.",
        )
    beta = V[:, :rank] @ np.linalg.inv(head)

    inside = {"rc": ["_cons"], "rt": ["_trend"]}.get(case, [])
    restricted = alpha_constraints is not None or beta_constraints is not None
    cns_fit: Dict[str, Any] = {}
    if restricted:
        from ._vec_constrained import free_dimension, parse_vec_constraints, switching

        acns, bcns, a_text, b_text = parse_vec_constraints(
            alpha_constraints, beta_constraints, names, names + inside, rank
        )
        ll_unrestricted = (
            -0.5
            * T
            * (
                k * (1.0 + np.log(2.0 * np.pi))
                + np.linalg.slogdet(S00)[1]
                + np.sum(np.log(1.0 - eigvals[:rank]))
            )
        )
        sw = switching(S00, S01, S11, T, rank, beta, acns, bcns)
        beta = sw["beta"]
        cns_fit = {
            "sw": sw,
            "acns": acns,
            "a_text": a_text,
            "b_text": b_text,
            "ll_unrestricted": float(ll_unrestricted),
            "free": free_dimension(sw["alpha"], beta, sw["a_par"], sw["b_par"]),
        }

    def fit_equations(X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not restricted or cns_fit["acns"] is None:
            return _lstsq(X, target, rcond=None)[0], None
        from ._var_constrained import fit_constrained
        from ._vec_constrained import alpha_cns_on_equations

        C_a, q_a = cns_fit["acns"]
        C = alpha_cns_on_equations(C_a, k, rank, X.shape[1])
        out = fit_constrained(X, target, C, q_a, isure=True)
        return out["B"], out["vcov"]

    ce = lagged_levels @ beta
    X = np.column_stack([ce, Z])
    B, V_sur = fit_equations(X)
    resid = target - X @ B
    sigma_ml = resid.T @ resid / T
    # Stata's vec: every parameter of the model (short-run coefficients,
    # alpha, the free elements of beta; with restrictions, the rank of
    # their Jacobian) over K, rounded down
    n_params = (
        k * rank
        + (k1 - rank) * rank
        + k * k * lags
        + k * n_ex
        + k * {"n": 0, "rc": 0, "c": 1, "rt": 1, "ct": 2}[case]
    )
    n_unrestricted = int(n_params)
    if restricted:
        n_params = n_unrestricted - (k * rank + (k1 - rank) * rank) + cns_fit["free"]
    d_omega = int(n_params) // k
    omega = resid.T @ resid / (T - d_omega)
    a = B[:rank].T  # K x r

    beta_full = pd.DataFrame(
        beta,
        index=names + inside,
        columns=[f"_ce{j + 1}" for j in range(rank)],
    )
    # Var(free rows of beta) = (H' S11 H)^{-1} (x) (alpha' Omega^{-1} alpha)^{-1} / T
    free = list(range(rank, k1))
    cov_beta = (
        np.kron(
            np.linalg.inv(S11[np.ix_(free, free)]),
            np.linalg.inv(a.T @ np.linalg.inv(omega) @ a),
        )
        / T
    )
    se_free = np.sqrt(np.diag(cov_beta)).reshape(len(free), rank)
    beta_se = pd.DataFrame(np.nan, index=beta_full.index, columns=beta_full.columns)
    beta_se.iloc[rank:, :] = se_free

    if case in ("c", "rt", "ct"):
        # An unrestricted term v splits into the part alpha can reach, which
        # belongs to the relation, and the rest, which stays in the
        # equations: v = alpha * mu + gamma with gamma orthogonal to alpha.
        # The equation coefficients and their standard errors are those of
        # the regression on the relation that carries mu (and rho).
        project = np.linalg.solve(a.T @ a, a.T)
        shift = np.zeros((T, rank))
        if case == "ct":
            rho = project @ B[-1]
            beta_full.loc["_trend"] = rho
            beta_se.loc["_trend"] = np.nan
            shift = shift + np.outer(clock - 1.0, rho)  # dated t - 1
            mu = project @ B[-2]
        else:
            mu = project @ B[-1]
        beta_full.loc["_cons"] = mu
        beta_se.loc["_cons"] = np.nan
        X = np.column_stack([ce + mu + shift, Z])
        B, V_sur = fit_equations(X)
    bread = np.linalg.inv(X.T @ X)

    labels = [f"L._ce{j + 1}" for j in range(rank)]
    for j in range(1, lags + 1):
        prefix = "LD." if j == 1 else f"L{j}D."
        labels += [prefix + name for name in names]
    labels += extra_names
    if case in ("c", "rt", "ct"):
        labels.append("_cons")
    if case == "ct":
        labels.append("_trend")
    coefs = {}
    m_eq = X.shape[1]
    for i, name in enumerate(names):
        if V_sur is not None:
            # Stata's vec: Omega over T - d here too
            block = np.diag(V_sur)[i * m_eq : (i + 1) * m_eq] * T / (T - d_omega)
            se_eq = np.sqrt(np.clip(block, 0.0, None))
        else:
            se_eq = np.sqrt(omega[i, i] * np.diag(bread))
        coefs[f"D_{name}"] = pd.DataFrame({"coef": B[:, i], "se": se_eq}, index=labels)

    det = float(np.linalg.det(sigma_ml))
    ll = -0.5 * T * k * (1.0 + np.log(2.0 * np.pi)) - 0.5 * T * np.log(det)
    fields: Dict[str, Any] = {}
    if restricted:
        from ._vec_constrained import finish_restricted

        fields = finish_restricted(
            cns_fit,
            beta_full,
            beta_se,
            S11,
            T,
            float(ll),
            n_unrestricted,
            int(n_params),
            V_sur,
            T / (T - d_omega),
        )
    return VECResult(
        var_names=names,
        rank=rank,
        lags=lags,
        trend=case,
        n_obs=T,
        alpha=pd.DataFrame(
            a, index=[f"D_{v}" for v in names], columns=beta_full.columns
        ),
        beta=beta_full,
        beta_se=beta_se,
        coefs=coefs,
        residuals=pd.DataFrame(resid, columns=names),
        sigma_ml=pd.DataFrame(sigma_ml, index=names, columns=names),
        log_likelihood=float(ll),
        det_sigma=det,
        aic=(-2.0 * ll + 2.0 * n_params) / T,
        hqic=(-2.0 * ll + 2.0 * np.log(np.log(T)) * n_params) / T,
        bic=(-2.0 * ll + np.log(T) * n_params) / T,
        n_params=int(n_params),
        eigenvalues=np.clip(eigvals[:k], 0.0, 1.0),
        X=X,
        dY=target,
        levels=levels,
        B=B,
        omega=omega,
        bread=bread,
        beta_cov=cov_beta,
        exog_names=extra_names,
        season=phase,
        index=sample_index,
        level_alpha=float(alpha),
        **fields,
    )
