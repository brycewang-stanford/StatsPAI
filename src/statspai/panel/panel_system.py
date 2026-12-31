"""Systems of panel equations with error components: SUR and 3SLS.

``sp.panel_system`` estimates ``G`` equations whose errors are ``mu_i +
nu_it``, both parts correlated across equations: the random-effects SUR of
Avery and Baltagi, Baltagi's EC3SLS and the within (fixed-effects)
versions. The algebra is in ``_ec_system.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._reframe import Frame, centred, joint_map
from ..core._term_names import INTERCEPT
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ..regression.sur import (
    SURResult,
    _constrained_gls,
    _constraint_matrix,
    _equation_results,
    _uncentre,
)
from ._ec_instruments import INSTRUMENT_METHODS, between_set, split_exogeneity
from ._ec_system import (
    Equation,
    Panel,
    components,
    moment_system,
    residual_components,
    span,
    unit_moments,
    within_covariance,
)
from ._xtivreg_re import warn_within_constant

__all__ = ["panel_system", "PanelSystemResult"]

_FN = "sp.panel_system"


class PanelSystemResult(SURResult):
    """Result of :func:`sp.panel_system`.

    Everything of :class:`SURResult` (``params`` / ``std_errors`` labelled
    ``equation:variable``, ``vcov``, ``equations``, ``summary()``) plus:

    Attributes
    ----------
    sigma_e, sigma_u : pandas.DataFrame
        Covariance across equations of the idiosyncratic errors and of the
        unit effects (``sigma_u`` is ``None`` for fixed effects).
    overid : dict or None
        Hansen-Sargan statistic of the overidentifying restrictions:
        ``stat``, ``df``, ``p_value``.
    n_units, n_iter, converged : int, int, bool

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> i = np.repeat(np.arange(50), 4)
    >>> df = pd.DataFrame({"id": i, "t": np.tile(np.arange(4), 50),
    ...                    "x": rng.normal(size=200), "z": rng.normal(size=200)})
    >>> u = rng.normal(size=50)[i]
    >>> df["y1"] = df["x"] + u + rng.normal(size=200)
    >>> df["y2"] = df["z"] + u + rng.normal(size=200)
    >>> fit = sp.panel_system({"a": ("y1", ["x"]), "b": ("y2", ["z"])}, df,
    ...                       id="id", time="t")
    >>> fit.sigma_u.shape
    (2, 2)
    """

    sigma_e: pd.DataFrame
    sigma_u: Optional[pd.DataFrame]
    overid: Optional[Dict[str, float]]
    n_units: int
    n_iter: int
    converged: bool

    def summary(self) -> str:
        """Plain-text table of the system."""
        body = super().summary().split("\n")
        body[0] = f"Panel system ({self.method})"
        body[2] = (
            f"Equations: {self.n_equations}   N obs: {self.n_obs}   "
            f"Units: {self.n_units}"
        )
        tail = ["", "Covariance of the idiosyncratic errors:"]
        tail.append(self.sigma_e.to_string(float_format=lambda v: f"{v:.5g}"))
        if self.sigma_u is not None:
            tail.append("Covariance of the unit effects:")
            tail.append(self.sigma_u.to_string(float_format=lambda v: f"{v:.5g}"))
        if self.overid is not None:
            o = self.overid
            tail.append(
                f"Overidentification: chi2({o['df']:.0f}) = {o['stat']:.3f} "
                f"(p = {o['p_value']:.4f})"
            )
        return "\n".join(body + tail)


def _names(v: Union[str, Sequence[str], None]) -> List[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _parse_equations(
    equations: Dict[str, Any],
) -> Dict[str, Tuple[str, List[str], List[str], Optional[List[str]]]]:
    if not isinstance(equations, dict) or not equations:
        raise MethodIncompatibility(
            f"{_FN}: equations must be a non-empty dict.",
            recovery_hint="{'demand': ('q', ['price', 'income'])}; endogenous "
            "regressors go in a third element, equation-specific instruments "
            "in a fourth.",
        )
    out = {}
    for name, spec in equations.items():
        if isinstance(spec, str) or not 2 <= len(spec) <= 4:
            raise MethodIncompatibility(
                f"{_FN}: equation {name!r} must be (y, exog[, endog[, "
                f"instruments]]); got {spec!r}.",
            )
        own = _names(spec[3]) if len(spec) == 4 and spec[3] is not None else None
        endog = _names(spec[2]) if len(spec) > 2 else []
        out[str(name)] = (str(spec[0]), _names(spec[1]), endog, own)
    return out


def _within_sets(value: Any, names: List[str]) -> Dict[str, List[str]]:
    if not isinstance(value, dict):
        return {name: _names(value) for name in names}
    unknown = [k for k in value if k not in names]
    if unknown:
        raise MethodIncompatibility(
            f"{_FN}: within_instruments= names unknown equations {unknown}.",
            recovery_hint=f"The equations are {names}.",
        )
    return {name: _names(value.get(name)) for name in names}


def _fixed_sigma(value: Any, n_eq: int, name: str) -> np.ndarray:
    S = np.atleast_2d(np.asarray(value, dtype=float))
    if S.shape != (n_eq, n_eq) or not np.allclose(S, S.T):
        raise MethodIncompatibility(
            f"{_FN}: {name} must be a symmetric {n_eq} x {n_eq} matrix, one "
            "row per equation in the order of equations=.",
        )
    return S


def _nonnegative(S: np.ndarray) -> np.ndarray:
    """Nearest positive semidefinite matrix; warns when it changes."""
    lam, vec = np.linalg.eigh(S)
    if lam[0] >= 0:
        return S
    warnings.warn(
        f"{_FN}: the estimated covariance of the unit effects is not positive "
        f"semidefinite (smallest eigenvalue {lam[0]:.3g}); the negative part is "
        "set to zero. Some combination of the equations shows no unit effect.",
        UserWarning,
        stacklevel=3,
    )
    return np.asarray(vec @ np.diag(np.maximum(lam, 0.0)) @ vec.T)


@records_call("panel_system")
def panel_system(
    equations: Dict[str, Tuple[Any, ...]],
    data: pd.DataFrame,
    *,
    id: str,
    time: Optional[str] = None,
    instruments: Union[str, Sequence[str], None] = None,
    within_instruments: Union[
        str, Sequence[str], Dict[str, Sequence[str]], None
    ] = None,
    model: Literal["re", "fe"] = "re",
    inst_method: Literal["baltagi", "bvk", "am", "bms"] = "baltagi",
    random_method: Literal["swar", "walhus", "amemiya"] = "swar",
    sigma_e: Any = None,
    sigma_u: Any = None,
    iterate: bool = False,
    maxiter: int = 100,
    tol: float = 1e-9,
    constraints: Optional[Sequence[str]] = None,
    vce: Literal["nonrobust", "robust"] = "nonrobust",
    alpha: float = 0.05,
    sigma_u_divisor: Literal["N", "N-1"] = "N",
) -> PanelSystemResult:
    """
    Systems of panel equations with error components (SUR, EC3SLS).

    ``y_j = Z_j d_j + mu_j + nu_j`` for ``j = 1..G``, with unit effects and
    idiosyncratic errors that are both correlated across equations. Without
    endogenous regressors this is random-effects SUR
    [@avery1977error; @baltagi1980seemingly], with them Baltagi's
    error-components three-stage least squares, EC3SLS
    [@baltagi1981simultaneous]; ``model='fe'`` gives the within versions. R
    has it as ``plm`` with a list of formulas; Stata has no command.

    Parameters
    ----------
    equations : dict
        Equation name to ``(y, exog)``, ``(y, exog, endog)`` or ``(y, exog,
        endog, instruments)``. Every equation has a constant. The fourth
        element gives the equation its own instruments (its ``exog`` are
        added); all equations then use equation-specific instruments.
    data : pandas.DataFrame
        Long panel. A row enters when every variable of the system is
        observed.
    id : str
        Unit identifier.
    time : str, optional
        Period; needed for ``inst_method='am'`` and ``'bms'``.
    instruments : str or list of str, optional
        Excluded instruments, common to all equations. The exogenous
        regressors of every equation are added, as in Stata's ``reg3``.
    within_instruments : str, list of str or dict, optional
        Exogenous regressors or instruments that are correlated with the
        unit effects: only their within part serves as an instrument. A
        dict from equation name to a list says so equation by equation, and
        makes the instruments equation-specific.
    model : {'re', 'fe'}, default 're'
        Error components, or fixed effects (within SUR / 3SLS). Regressors
        constant within units drop out of ``'fe'``.
    inst_method : {'baltagi', 'bvk', 'am', 'bms'}, default 'baltagi'
        How an instrument is used, as in ``sp.xtivreg``: within part and
        unit means separately (EC3SLS), in GLS-transformed levels (G3SLS,
        Balestra and Varadharajan-Krishnakumar, common instruments only),
        or with its values in every period added (``'am'``, ``'bms'``,
        balanced panels). Without endogenous regressors all of them are the
        GLS estimator.
    random_method : {'swar', 'walhus', 'amemiya'}, default 'swar'
        Equation-by-equation residuals behind the two covariance matrices:
        within and between (Swamy-Arora, with a degrees-of-freedom
        correction for each pair of equations), pooled (Avery), or within
        (Baltagi). The last two divide by ``n - N`` and ``N``.
    sigma_e, sigma_u : array-like, optional
        Known ``G x G`` covariance matrices, in the order of ``equations``;
        both or (for ``model='fe'``) ``sigma_e``. Nothing is estimated then.
    iterate : bool, default False
        Recompute the covariance matrices from the system residuals until
        the coefficients settle. For SUR the fixed point is the Gaussian
        maximum likelihood estimator on a balanced panel.
    maxiter, tol : int, float
        Iteration limit and relative change of the coefficients.
    constraints : list of str, optional
        Linear restrictions within or across equations, ``"[cost]pl =
        [share]Intercept"`` (as in ``sp.sureg``). The covariance matrices
        come from unrestricted first steps.
    vce : {'nonrobust', 'robust'}, default 'nonrobust'
        GLS variance, or robust to any correlation and heteroskedasticity
        within units (clustered on ``id``).
    alpha : float, default 0.05
    sigma_u_divisor : {'N', 'N-1'}, default 'N'
        How a known ``sigma_u`` divided the between sum of squares.
        ``'N-1'`` converts it to the divisor ``N`` before weighting. Stata
        ``xtsur`` reports ``e(sigma_u)`` with ``N - 1`` and weights with
        ``N``: pass ``sigma_e=e(sigma_e)``, ``sigma_u=e(sigma_u)`` and this to
        get its coefficients. Balanced panels only.

    Returns
    -------
    PanelSystemResult
        ``params`` labelled ``equation:variable``, ``vcov`` across
        equations for ``sp.test`` / ``sp.lincom``, ``sigma_e``,
        ``sigma_u``, and ``overid``, the overidentification test.

    Notes
    -----
    With one equation on a balanced panel the coefficients are those of
    ``sp.panel(method='re')`` or ``sp.xtivreg(ec2sls=True)``; their
    standard errors are scaled by the residual variance of the transformed
    regression, which the system leaves out because it estimates one. On an
    unbalanced panel the covariance of the unit means varies with ``T_i``
    and is inverted for each unit.

    Common instruments enter as ``(S^-1 kron X)'u = 0``, which asks each to
    be exogenous in every equation. Equation-specific instruments enter as
    ``X_j'u_j = 0``.

    R's ``plm`` takes the covariance of the unit means of the residuals for
    ``sigma_u``, without removing ``sigma_e / T``, and weights the unit
    means with ``T`` times that plus ``sigma_e``, so ``sigma_e`` is counted
    twice. Its coefficients are reproduced to 1e-9 with its two matrices
    passed as ``sigma_e=`` and ``sigma_u=``
    (``tests/reference_parity/test_panel_system_parity.py``). Both
    weightings are consistent; the one here is the efficient one.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> i = np.repeat(np.arange(200), 5)
    >>> n = len(i)
    >>> mu = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 200)[i]
    >>> nu = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    >>> df = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x1", "x2", "z"])
    >>> df["id"], df["t"] = i, np.tile(np.arange(5), 200)
    >>> df["y2"] = df["z"] + 0.5 * df["x2"] + mu[:, 1] + nu[:, 1]
    >>> df["y1"] = 0.8 * df["y2"] + df["x1"] + mu[:, 0] + nu[:, 0]
    >>> fit = sp.panel_system(
    ...     {"one": ("y1", ["x1"], ["y2"]), "two": ("y2", ["x2", "z"])},
    ...     df, id="id", time="t",
    ... )
    >>> bool(abs(fit.params["one:y2"] - 0.8) < 0.1)
    True

    References
    ----------
    [@avery1977error], [@baltagi1980seemingly], [@baltagi1981simultaneous],
    [@balestra1987full]
    """
    eqs_in = _parse_equations(equations)
    for value, allowed, name in (
        (model, ("re", "fe"), "model"),
        (inst_method, INSTRUMENT_METHODS, "inst_method"),
        (random_method, ("swar", "walhus", "amemiya"), "random_method"),
        (vce, ("nonrobust", "robust"), "vce"),
    ):
        if value not in allowed:
            raise MethodIncompatibility(
                f"{_FN}: {name} must be one of {list(allowed)}, got {value!r}.",
            )
    own = [e[3] is not None for e in eqs_in.values()]
    by_equation = isinstance(within_instruments, dict)
    common = not any(own) and not by_equation
    mixed = inst_method == "bvk" and model == "re"
    if mixed and not common:
        raise MethodIncompatibility(
            f"{_FN}: inst_method='bvk' takes one instrument list for all equations.",
            recovery_hint="Use inst_method='baltagi', or move the instruments "
            "to instruments=.",
        )
    w_sets = _within_sets(within_instruments, list(eqs_in))
    if any(w_sets.values()) and mixed:
        raise MethodIncompatibility(
            f"{_FN}: within_instruments= needs the within and between parts of "
            "the instruments separately; inst_method='bvk' mixes them.",
            recovery_hint="Use inst_method='baltagi'.",
        )
    union = list(
        dict.fromkeys([v for e in eqs_in.values() for v in e[1]] + _names(instruments))
    )
    lists: List[List[str]] = []
    for _, exog, _, specific in eqs_in.values():
        if common:
            lists.append(union)
        else:
            base = _names(instruments) if specific is None else specific
            lists.append(list(dict.fromkeys(exog + base)))
    if sigma_u is not None and (sigma_e is None or model == "fe"):
        raise MethodIncompatibility(
            f"{_FN}: pass sigma_u= together with sigma_e=, and only for " "model='re'.",
        )
    if sigma_u_divisor not in ("N", "N-1") or (
        sigma_u_divisor == "N-1" and sigma_u is None
    ):
        raise MethodIncompatibility(
            f"{_FN}: sigma_u_divisor must be 'N' or 'N-1', the latter with "
            f"sigma_u=; got {sigma_u_divisor!r}.",
            recovery_hint="It says how the sigma_u= you pass was computed.",
        )
    if sigma_e is not None and model == "re" and sigma_u is None:
        raise MethodIncompatibility(
            f"{_FN}: model='re' needs sigma_u= as well as sigma_e=.",
        )

    needs_time = model == "re" and inst_method in ("am", "bms")
    used = list(
        dict.fromkeys(
            [v for e in eqs_in.values() for v in [e[0]] + e[1] + e[2]]
            + [v for names in lists for v in names]
        )
    )
    key = [id] + ([time] if time is not None else [])
    check_columns(data, {"equations": used, "id": id, "time": time}, function=_FN)
    frame = data[list(dict.fromkeys(key + used))].dropna()
    unit, units = pd.factorize(frame[id], sort=True)
    Ti = np.bincount(unit, minlength=len(units)).astype(float)
    panel = Panel(unit, Ti)
    n, N, n_eq = panel.n, panel.N, len(eqs_in)
    if N < 2 or n <= N:
        raise DataInsufficient(
            f"{_FN}: {n} complete rows of {N} unit(s); the two error components "
            "need several units with two or more periods.",
            recovery_hint="Check id= and the missing values.",
            diagnostics={"n_obs": n, "n_units": N},
        )
    period = None
    if time is not None:
        if frame.duplicated([id, time]).any():
            raise MethodIncompatibility(
                f"{_FN}: a unit has several rows in one period.",
                recovery_hint="Aggregate or drop the duplicated rows.",
            )
        period, _ = pd.factorize(frame[time], sort=True)
    elif needs_time:
        raise MethodIncompatibility(
            f"{_FN}: inst_method={inst_method!r} needs time=.",
            recovery_hint="Pass time='<time column>'.",
        )

    root = np.sqrt(Ti)
    if not by_equation:  # unknown names are refused
        everywhere = list(dict.fromkeys(v for names in lists for v in names))
        split_exogeneity(everywhere, next(iter(w_sets.values())), _FN)
    cache: Dict[Any, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def instrument_sets(
        names: List[str], w_only: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ident = (tuple(names), tuple(w_only))
        if ident not in cache:
            X = frame[names].to_numpy(dtype=float).reshape(n, len(names))
            # every set below holds the constant, so the origin is free
            X = centred(np.column_stack([X, np.ones(n)])).Z[:, :-1]
            Xbar = panel.mean(X)
            double, single = split_exogeneity(names, w_only, _FN)
            if mixed:  # the same columns in both parts
                levels = span(np.column_stack([np.ones(n), X]))
                mean = panel.mean(levels)
                cache[ident] = levels - mean[unit], mean * root[:, None], levels
            else:
                method = inst_method if model == "re" else "baltagi"
                B = between_set(X, Xbar, unit, period, double, single, method, _FN)
                B = np.column_stack([np.ones(N), B])
                W = X - Xbar[unit]
                scale = np.maximum(np.abs(X).max(axis=0, initial=0.0), 1e-300)
                W[:, np.abs(W).max(axis=0, initial=0.0) <= 1e-10 * scale] = 0.0
                levels = np.column_stack([W, B[unit]] if single else [np.ones(n), X])
                cache[ident] = span(W), span(B * root[:, None]), levels
        return cache[ident]

    eqs: List[Equation] = []
    omitted: Dict[str, List[str]] = {}
    centring: List[Frame] = []  # of columns far from zero, undone in the result
    for (name, (dep, exog, endog, _)), ivs in zip(eqs_in.items(), lists):
        cols = endog + exog
        Z = np.column_stack(
            [np.ones(n)] + [frame[v].to_numpy(dtype=float) for v in cols]
        )
        centring.append(centred(Z))
        Z = centring[-1].Z
        w_eq = w_sets[name]
        if not by_equation:
            w_eq = [v for v in w_eq if v in ivs]
        W, B, levels = instrument_sets(ivs, w_eq)
        eq = Equation(
            name=name,
            y=frame[dep].to_numpy(dtype=float),
            Z=Z,
            columns=[INTERCEPT] + cols,
            W=W,
            B=B,
            levels=levels,
            panel=panel,
        )
        if model == "fe":
            omitted[name] = [
                c for c, v in zip(eq.columns, eq.varies) if not v and c != INTERCEPT
            ]
            keep = np.flatnonzero(eq.varies)
            if not len(keep):
                raise MethodIncompatibility(
                    f"{_FN}: no regressor of equation {name!r} varies within units.",
                    recovery_hint="Use model='re'.",
                )
            eq.columns = [eq.columns[j] for j in keep]
            eq.Z, eq.Zw, eq.Zbar = eq.Z[:, keep], eq.Zw[:, keep], eq.Zbar[:, keep]
            eq.varies = eq.varies[keep]
        eqs.append(eq)
    n_between = max(e.B.shape[1] for e in eqs)
    if model == "re" and n_between >= N:
        raise DataInsufficient(
            f"{_FN}: {n_between} between instruments for {N} units.",
            recovery_hint="Use inst_method='baltagi' or fewer instruments.",
        )

    Su: Optional[np.ndarray]
    if sigma_e is not None:
        Se = _fixed_sigma(sigma_e, n_eq, "sigma_e")
        Su = _fixed_sigma(sigma_u, n_eq, "sigma_u") if model == "re" else None
        if Su is not None and sigma_u_divisor == "N-1":
            if Ti.min() != Ti.max():
                raise MethodIncompatibility(
                    f"{_FN}: sigma_u_divisor='N-1' needs a balanced panel.",
                    recovery_hint="Convert sigma_u= yourself, or estimate it.",
                )
            Su = ((Ti[0] * Su + Se) * (N - 1) / N - Se) / Ti[0]
        source = "known"
    elif model == "fe":
        Se, Su = within_covariance(eqs, panel, random_method == "swar"), None
        source = "within"
    else:
        fixed = [
            f"{e.name}:{c}"
            for e in eqs
            for c, v in zip(e.columns, e.varies)
            if not v and c != INTERCEPT
        ]
        if random_method == "amemiya" and fixed:
            warn_within_constant(fixed, random_method, _FN)
        Se, Su = components(eqs, panel, random_method)
        Su = _nonnegative(Su)
        source = random_method

    labels = [f"{e.name}:{c}" for e in eqs for c in e.columns]
    k_list = [len(e.columns) for e in eqs]
    cut = np.cumsum(k_list)[:-1]
    T = None
    if model == "re":  # the slopes of the within model do not see an origin
        T = joint_map(sum(k_list), list(zip([0, *cut.tolist()], centring)))
    R = q = None
    if constraints:
        R, q = _constraint_matrix(list(constraints), labels, caller="panel_system")
        if T is not None:
            R = R @ T

    def fit(Se: np.ndarray, Su: Optional[np.ndarray]) -> Dict[str, Any]:
        system = moment_system(eqs, panel, Se, Su, common, mixed)
        G, g, V = system["G"], system["g"], system["V"]
        if G.shape[0] < G.shape[1] or _matrix_rank(G) < G.shape[1]:
            raise MethodIncompatibility(
                f"{_FN}: the system is not identified: {G.shape[0]} independent "
                f"moments for {G.shape[1]} coefficients, or collinear regressors.",
                recovery_hint="Add instruments or drop collinear regressors.",
            )
        VG = np.linalg.solve(V, G)
        A = G.T @ VG
        c = VG.T @ g
        if R is not None and q is not None:
            b, cov = _constrained_gls(A, c, R, q)
        else:
            cov = np.linalg.inv(A)
            b = cov @ c
        return {"b": b, "cov": cov, "system": system, "VG": VG}

    out = fit(Se, Su)
    n_iter, converged = 0, True
    if iterate:
        converged = False
        for n_iter in range(1, maxiter + 1):
            resid = [e.y - e.Z @ d for e, d in zip(eqs, np.split(out["b"], cut))]
            Se, S_new = residual_components(resid, panel)
            Su = None if Su is None else _nonnegative(S_new)
            new = fit(Se, Su)
            change = np.max(np.abs(new["b"] - out["b"]) / (np.abs(new["b"]) + 1e-3))
            out = new
            if change < tol:
                converged = True
                break
        if not converged:
            warnings.warn(
                f"{_FN}: no convergence in {maxiter} iterations.",
                ConvergenceWarning,
                stacklevel=2,
            )

    b, cov, system = out["b"], out["cov"], out["system"]
    parts = np.split(b, cut)
    r = system["g"] - system["G"] @ b
    df_over = len(r) - len(b) + (0 if R is None else R.shape[0])
    overid = None
    if df_over > 0:
        J = float(r @ np.linalg.solve(system["V"], r))
        overid = {
            "stat": J,
            "df": float(df_over),
            "p_value": float(stats.chi2.sf(J, df_over)),
        }
    if vce == "robust":
        score = unit_moments(system, parts, N) @ out["VG"]
        cov = cov @ (score.T @ score) @ cov * N / (N - 1)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    endogenous = any(e[2] for e in eqs_in.values())
    instrumented = endogenous or not common
    if model == "fe":
        method = "FE-3SLS" if instrumented else "FE-SUR"
        y_fit, X_fit = [e.yw for e in eqs], [e.Zw for e in eqs]
    else:
        method = "RE-SUR"
        if instrumented:
            method = {"baltagi": "EC3SLS", "bvk": "G3SLS"}.get(
                inst_method, f"EC3SLS-{inst_method.upper()}"
            )
        y_fit, X_fit = [e.y for e in eqs], [e.Z for e in eqs]
    names = [e.name for e in eqs]
    result = PanelSystemResult(
        equations=_equation_results(
            eqs_in, names, X_fit, y_fit, k_list, [e.columns for e in eqs], b, se
        ),
        sigma=pd.DataFrame(Se, index=names, columns=names),
        params_all=b,
        se_all=se,
        n_obs=n,
        n_equations=n_eq,
        method=method,
        breusch_pagan=None,
        var_cov=cov,
        df_resid=n_eq * n - len(b),
    )
    result.alpha = alpha  # type: ignore[attr-defined]
    result.constraints = list(constraints or [])  # type: ignore[attr-defined]
    result.sigma_e = pd.DataFrame(Se, index=names, columns=names)
    result.sigma_u = None if Su is None else pd.DataFrame(Su, names, names)
    result.overid = overid
    result.n_units, result.n_iter, result.converged = N, n_iter, converged
    result.random_method = source  # type: ignore[attr-defined]
    result.omitted = omitted  # type: ignore[attr-defined]
    result.vce = vce  # type: ignore[attr-defined]
    result.citation_key = (  # type: ignore[attr-defined]
        "baltagi1981simultaneous" if endogenous else "baltagi1980seemingly"
    )
    _uncentre(result, T)
    return result
