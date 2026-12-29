"""Maximum likelihood for a covariate measured with error."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ..regression._erm_build import _covariance, _design, _split, _vce, _words
from ..regression._gsem_build import Response, _single_fit, make_response
from ..regression._latent_ml import (
    Block,
    LatentModel,
    check_points,
    gaussian_density,
    jacobian,
    maximise_latent,
)
from ..regression._latent_result import LatentResult, warn_boundary
from ..regression._ml_engine import information_inverse
from ..regression._optim_helpers import se_from_vcov
from .rcal import _stack_replicates

_FAMILIES = (
    "gaussian",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "gamma",
    "ologit",
    "oprobit",
)


@records_call("cme")
@weight_rule("cme")
def cme(
    formula: str,
    data: pd.DataFrame,
    *,
    measurements: Mapping[str, Union[str, Sequence[str]]],
    family: str = "gaussian",
    covariates: Optional[str] = None,
    error_var: Optional[float] = None,
    dispersion: str = "mean",
    intpoints: int = 8,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 300,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> LatentResult:
    """
    Maximum likelihood for a generalized linear model with a covariate
    measured with error (Stata Journal ``cme``).

    Three submodels are estimated jointly::

        outcome       y | x, z  ~  family with index  z'b + beta x
        measurement   w_j = x + e_j,   e_j ~ N(0, s2)
        true covariate  x = g0 + z'g + v,   v ~ N(0, t2)

    with ``x`` integrated out by adaptive quadrature. Unlike regression
    calibration and SIMEX, the estimates are consistent for every family
    when the normality assumptions hold.

    Parameters
    ----------
    formula : str
        Outcome equation in the true covariate, ``"y ~ x + z"``, with ``x``
        the label used in ``measurements``.
    data : pd.DataFrame
        Rows need the outcome, the accurate covariates and at least one
        measurement.
    measurements : dict
        ``{"x": ["w1", "w2"]}``: one true covariate and its measurement
        columns; missing replicates are allowed.
    family : str, default "gaussian"
        ``"gaussian"``, ``"logit"``, ``"probit"``, ``"cloglog"``,
        ``"poisson"``, ``"nbreg"``, ``"gamma"`` (log link), ``"ologit"`` or
        ``"oprobit"``.
    covariates : str, optional
        Right-hand side of the model for the true covariate, e.g.
        ``"z1 + z2"`` (``tcovmod()``); ``"1"`` for a constant only
        (``simple``). The accurate covariates of the outcome equation when
        omitted.
    error_var : float, optional
        Measurement error variance when it is known (``mevar()``); needed
        with a single measurement.
    dispersion : {"mean", "constant"}, default "mean"
        ``"nbreg"`` variance function, NB2 or NB1.
    intpoints : int, default 8
        Quadrature points.
    vce : {"oim", "robust", "cluster"}, optional
        Covariance of the estimates.
    cluster : str, optional
        Cluster identifier.
    weights : str, optional
        Column of non-negative weights.
    weights_as : {"frequency", "sampling"}, optional
        How to read ``weights``; ``"sampling"`` selects a robust covariance.
    maxiter : int, default 300
        Iterations.
    tol : float, default 1e-8
        Convergence criterion on ``g'(-H)^{-1}g``.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    LatentResult
        ``params`` has the outcome equation (``"y:x"`` is the effect of the
        true covariate), the equation of the true covariate (``"x:z"``),
        ``"/var(e.x)"``, ``"/var(error)"`` and the ancillary parameters of
        the family. ``latent`` holds the posterior mean of the true
        covariate in every row and its standard deviation.

    Notes
    -----
    The likelihood is the one the Stata Journal command maximises with
    ``gllamm`` [@rabehesketh2003maximum] and equals that of Stata's ``gsem``
    with the measurement variances constrained to be equal. The normality of
    the true covariate given ``z`` matters: check it with a transformation,
    or compare with :func:`statspai.rcal` and :func:`statspai.simex`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, z = rng.normal(size=(2, 1500))
    >>> df = pd.DataFrame({"z": z, "w1": x + rng.normal(size=1500),
    ...                    "w2": x + rng.normal(size=1500)})
    >>> df["y"] = (x + 0.5 * z + rng.logistic(size=1500) > 0).astype(int)
    >>> res = sp.cme("y ~ x + z", df, measurements={"x": ["w1", "w2"]},
    ...              family="logit")
    >>> bool(abs(res.params["y:x"] - 1) < 0.25)
    True

    References
    ----------
    [@rabehesketh2003maximum; @carroll2006measurement]
    """
    who = "cme"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the data as a DataFrame.",
        )
    fam = {"normal": "gaussian", "binomial": "logit"}.get(
        str(family).lower(), str(family).lower()
    )
    if fam not in _FAMILIES or dispersion not in ("mean", "constant"):
        raise MethodIncompatibility(
            f"sp.{who}: family must be one of {list(_FAMILIES)} and dispersion "
            f"'mean' or 'constant'; got {family!r}, {dispersion!r}.",
            recovery_hint="Use family='poisson' for a count.",
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"sp.{who}: alpha must lie in (0, 1).")
    if len(measurements) != 1:
        raise MethodIncompatibility(
            f"sp.{who}: one covariate measured with error; got {list(measurements)}.",
            recovery_hint="sp.rcal and sp.simex take several; sp.gsem can write "
            "the joint model.",
        )
    if error_var is not None and not float(error_var) > 0:
        raise MethodIncompatibility(
            f"sp.{who}: error_var must be positive; got {error_var!r}.",
            recovery_hint="Fit the model without measurement error instead.",
        )
    from ..core._agent_summary import resolve_weights_as

    sampling = (
        resolve_weights_as(
            weights_as,
            has_weights=weights is not None,
            native="frequency",
            entry="sp.cme",
        )
        == "sampling"
    )
    vce_key = _vce(who, vce, cluster, sampling)
    points = check_points(intpoints, 1, who)
    (label,), R3 = _stack_replicates(measurements, data, who)
    dep, rhs = _split(formula, who, "formula")
    terms = [t.strip() for t in rhs.split("+")]
    if terms.count(label) != 1 or _words(rhs).count(label) != 1:
        raise MethodIncompatibility(
            f"sp.{who}: {label!r} must enter the formula once, as a plain term.",
            recovery_hint=f'For example "{dep} ~ {label} + z".',
        )
    zrhs = " + ".join(t for t in terms if t != label) or "1"
    xrhs = zrhs if covariates is None else str(covariates).lstrip("~ ")
    if label in _words(xrhs):
        raise MethodIncompatibility(
            f"sp.{who}: covariates= contains {label!r} itself.",
            recovery_hint="List accurate covariates only.",
        )
    named = [dep] + [c for c in (cluster, weights) if c is not None]
    lost = [c for c in named if c not in data.columns]
    if lost:
        raise ColumnNotFound(
            f"sp.{who}: column(s) {lost} not in data.",
            recovery_hint="Check the spelling against data.columns.",
            diagnostics={"missing": lost},
        )
    used = [c for c in _words(f"{zrhs} + {xrhs}") if c in data.columns] + named
    ok = data[used].notna().all(axis=1).to_numpy()
    R = R3[:, :, 0]
    ok = ok & np.isfinite(R).any(axis=1)
    frame, R = data.loc[ok], R[ok]
    n = len(frame)
    if error_var is None and not np.any(np.isfinite(R).sum(axis=1) > 1):
        raise IdentificationFailure(
            f"sp.{who}: no row has two measurements, so the error variance is not "
            "identified.",
            recovery_hint="Give a second measurement, or error_var=.",
        )
    options = {"dispersion": dispersion, "ll": None, "ul": None}
    y = make_response(
        dep, fam, [(zrhs, None)], frame, np.ones(n, dtype=bool), options, who
    )
    G, gnames, _ = _design(xrhs, frame, True, who)
    w = np.ones(n) if weights is None else frame[weights].to_numpy(dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise MethodIncompatibility(
            f"sp.{who}: weights must be finite and non-negative with a positive sum.",
            recovery_hint="Drop or fix the rows with negative weights.",
        )
    p, q, a = y.X.shape[1], G.shape[1], len(y.aux)
    free_error = error_var is None
    size = p + 1 + q + 1 + int(free_error) + a
    if n <= size:
        raise DataInsufficient(
            f"sp.{who}: {n} rows for {size} parameters.",
            recovery_hint="Use fewer covariates.",
        )
    at_row, at_col = np.nonzero(np.isfinite(R))
    engine = LatentModel(
        [
            Block(dep, np.arange(n), [np.hstack([y.X, G])], y.fn, y.aux),
            Block(
                label, at_row, [G[at_row]], gaussian_density(R[at_row, at_col]), ["s"]
            ),
        ],
        1,
        np.arange(n),
        w,
        points,
    )
    fixed = 0.0 if free_error else 0.5 * float(np.log(float(error_var or 1.0)))

    # theta = (b, beta_x, gamma, ln sd(v), [ln sd(e)], ancillaries)
    def reduced(t: np.ndarray) -> np.ndarray:
        bx, gam, sx = t[p], t[p + 1 : p + 1 + q], np.exp(t[p + 1 + q])
        aux = t[size - a :]
        su = t[p + 2 + q] if free_error else fixed + 0.0 * bx
        return np.concatenate(
            [t[:p], bx * gam, gam, np.array([bx * sx, sx]), aux, np.array([su])]
        )

    fit = maximise_latent(
        engine,
        reduced,
        _start(y, G, R, w, free_error, fixed),
        maxiter=int(maxiter),
        tol=float(tol),
        who=who,
    )
    bread = information_inverse(fit.hessian, who)
    groups = frame[cluster].to_numpy() if cluster is not None else None
    V = _covariance(bread, fit.scores, w, vce_key, sampling, groups)
    names: List[str] = [f"{dep}:{c}" for c in y.terms] + [f"{dep}:{label}"]
    names += [f"{label}:{c}" for c in gnames] + [f"/var(e.{label})"]
    names += ["/var(error)"] if free_error else []
    names += [f"/var(e.{dep})" if c == "var" else f"/{c}" for c in y.aux]
    logs = [i for i, v in enumerate(names) if v.startswith("/var(")]

    def report(t: np.ndarray) -> np.ndarray:
        out: np.ndarray = t.copy()
        out[logs] = np.exp(2.0 * t[logs])
        return out

    t = fit.theta
    J = jacobian(report, t)
    Vr = J @ V @ J.T
    est = report(t)
    warn_boundary(who, names, est, float(np.nanvar(R)))
    sx = float(np.exp(t[p + 1 + q]))
    xhat = G @ t[p + 1 : p + 1 + q] + sx * fit.centre[:, 0]
    x_sd = sx * fit.chol[:, 0, 0]
    su2 = float(np.exp(2.0 * t[p + 2 + q])) if free_error else float(error_var or 0.0)
    latent = pd.DataFrame({label: xhat, f"{label}_sd": x_sd}, index=frame.index)

    def post(kind: str) -> pd.DataFrame:
        if kind not in ("mu", "xb"):
            raise MethodIncompatibility(
                f"cme.predict: type must be 'mu' or 'xb'; got {kind!r}.",
                recovery_hint="Both are at the posterior mean of the true "
                "covariate, which is in .latent.",
            )
        eta = y.X @ t[:p] + t[p] * xhat
        if kind == "xb":
            return pd.DataFrame({dep: eta}, index=frame.index)
        return _mean_frame(y, eta, t[size - a :], frame.index)

    n_total = n if weights is None or sampling else int(round(w.sum()))
    return LatentResult(
        command=who,
        params=pd.Series(est, index=names),
        std_errors=pd.Series(se_from_vcov(Vr), index=names),
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        loglik=fit.ll,
        n_obs=n_total,
        n_groups=n_total,
        equations=[dep, label],
        vce=vce_key,
        alpha=float(alpha),
        converged=fit.converged,
        iterations=fit.n_iter,
        n_free=size,
        latent=latent,
        model_info={
            "model_type": "Generalized linear model with covariate measurement error",
            "formula": formula,
            "measurements": {k: v for k, v in measurements.items()},
            "family": fam,
            "covariates": xrhs,
            "error_var": su2,
            "reliability": sx * sx / (sx * sx + su2),
            "n_measurements": int(at_row.size),
            "intpoints": points,
            "cluster": cluster,
            "weights": weights,
        },
        _post=post,
    )


def _start(
    y: Response,
    G: np.ndarray,
    R: np.ndarray,
    w: np.ndarray,
    free_error: bool,
    fixed: float,
) -> np.ndarray:
    """Regression calibration by hand: moments for the variances, then the
    outcome model on the predicted covariate."""
    k = np.isfinite(R).sum(axis=1)
    mean = np.nanmean(R, axis=1)
    gam = _lstsq(G, mean, rcond=None)[0]
    e = mean - G @ gam
    if free_error:
        within = float(np.nansum((R - mean[:, None]) ** 2)) / max(int((k - 1).sum()), 1)
    else:
        within = float(np.exp(2.0 * fixed))
    sx2 = max(
        float(np.var(e)) - within * float(np.mean(1.0 / k)), 0.1 * float(np.var(e))
    )
    xhat = G @ gam + sx2 / (sx2 + within / k) * e
    import dataclasses

    both = dataclasses.replace(y, X=np.column_stack([y.X, xhat]))
    b, aux, _, _ = _single_fit(both, w)
    tail = [0.5 * np.log(sx2)] + ([0.5 * np.log(within)] if free_error else [])
    return np.concatenate([b, gam, np.array(tail), aux])


def _mean_frame(
    y: Response, eta: np.ndarray, aux: np.ndarray, index: pd.Index
) -> pd.DataFrame:
    if y.density is None:
        from ..regression._complex_special import expit

        mu: Any = {"gaussian": eta, "poisson": np.exp(eta)}.get(y.family)
        mu = expit(eta) if mu is None else mu
        return pd.DataFrame({y.name: mu}, index=index)
    out = y.density.mean(eta[:, None], aux[:, None])[:, 0]
    if out.ndim == 1:
        return pd.DataFrame({y.name: out}, index=index)
    table: Dict[Any, np.ndarray] = {
        (y.name, v): out[:, j] for j, v in enumerate(y.density.outcomes)
    }
    return pd.DataFrame(table, index=index)
