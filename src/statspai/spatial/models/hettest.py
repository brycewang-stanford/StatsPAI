"""Breusch-Pagan test for the residuals of spatial regression models."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..._deferred import stats as sp_stats
from ..._dict_result import DictResult
from ...core._call_record import get_call_record
from ...core._linalg import matrix_rank as _matrix_rank
from ...exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["spatial_hettest"]

_MODELS = ("SAR", "SEM", "SDM", "SDEM", "SAC", "GNS", "SLX")
_WX = ("SDM", "SDEM", "GNS", "SLX")


class SpatialHetTestResult(DictResult):
    """Result of :func:`spatial_hettest` (a ``dict`` with ``summary()``).

    Keys: ``statistic``, ``df``, ``p_value``, ``studentized``, ``variables``
    and ``model``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 40] for i in range(40)}
    >>> x = rng.normal(size=40)
    >>> df = pd.DataFrame({"x": x, "y": x + rng.normal(size=40)})
    >>> out = sp.spatial_hettest(sp.sar(sp.W(nb), df, "y ~ x"))
    >>> isinstance(out, sp.SpatialHetTestResult)
    True
    """

    _title = "Breusch-Pagan test after a spatial model"
    _citation_keys = ("breusch1979simple",)


def _regressors(result: Any, model: str, data: Optional[pd.DataFrame]) -> np.ndarray:
    """Design of the spatially filtered regression the residuals come from."""
    from .ml import _parse_formula

    record = get_call_record(result)
    if record is None:
        raise MethodIncompatibility(
            "spatial_hettest: the result does not record the call it came from.",
            recovery_hint="Refit the model, or name the regressors of the "
            "variance with variables= and pass data=.",
        )
    try:
        args, kwargs = record.restore(data)
    except LookupError as exc:
        raise MethodIncompatibility(
            f"spatial_hettest: {exc}",
            recovery_hint="Pass data= (the frame the model was fitted on).",
        ) from exc
    call = dict(zip(("W", "data", "formula"), args))
    call.update(kwargs)
    _, X, _, _ = _parse_formula(call["formula"], call["data"])
    M = result.data_info["W_sparse"]
    if X.shape[0] != M.shape[0]:
        raise MethodIncompatibility(
            f"spatial_hettest: data has {X.shape[0]} rows, the model {M.shape[0]}.",
            recovery_hint="Pass the frame the model was fitted on.",
        )
    if model in _WX:
        X = np.column_stack([X, M @ X[:, 1:]])
    if "lambda" in result.params.index:
        X = X - float(result.params["lambda"]) * np.asarray(M @ X)
    return np.asarray(X, dtype=float)


def spatial_hettest(
    result: Any,
    data: Optional[pd.DataFrame] = None,
    variables: Optional[Union[str, Sequence[str]]] = None,
    studentize: bool = True,
) -> SpatialHetTestResult:
    """Breusch-Pagan test of constant error variance after a spatial model.

    Regresses the squared residuals of a maximum-likelihood spatial model on
    the candidate drivers of the variance. Ordinary least-squares versions
    of the test do not apply to a model with a spatial lag or a spatial
    error, whose residuals are those of the filtered regression ``(I -
    lambda W)((I - rho W) y - X b)``. R ``spatialreg::bptest.Sarlm``.

    Parameters
    ----------
    result : EconometricResults
        Fit of ``sp.sar``, ``sp.sem``, ``sp.sdm``, ``sp.sdem``, ``sp.sac``,
        ``sp.gns`` or ``sp.slx``.
    data : pd.DataFrame, optional
        The frame the model was fitted on. Needed only if that frame no
        longer exists, or to look up ``variables``.
    variables : str or list of str, optional
        Columns the variance may depend on (``varformula``). By default the
        regressors of the filtered regression: ``X`` (with ``W X`` for the
        Durbin models), multiplied by ``I - lambda W`` when the model has a
        spatial error.
    studentize : bool, default True
        Koenker's version, ``n R^2`` of the auxiliary regression, valid
        without normal errors. ``False`` is the original score statistic,
        half the explained sum of squares of ``e^2 / sigma2``.

    Returns
    -------
    SpatialHetTestResult
        ``statistic``, ``df``, ``p_value`` (chi-squared), ``studentized``,
        ``variables`` and ``model``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)}
    >>> x = rng.uniform(0, 2, size=n)
    >>> df = pd.DataFrame({"x": x, "y": 1 + x + np.exp(x) * rng.normal(size=n)})
    >>> fit = sp.sar(sp.W(nb), df, "y ~ x")
    >>> out = sp.spatial_hettest(fit)
    >>> out["df"], bool(out["p_value"] < 0.05)
    (1, True)

    See Also
    --------
    estat : ``hettest`` after an ordinary regression.

    References
    ----------
    [@breusch1979simple], [@koenker1981studentizing],
    [@anselin1988spatial].
    """
    info = getattr(result, "model_info", None)
    model = str((info or {}).get("model_type", "")).split(" ")[0].upper()
    if model not in _MODELS:
        raise MethodIncompatibility(
            "spatial_hettest: needs a fit of sp.sar / sem / sdm / sdem / sac / "
            f"gns / slx; got {model or type(result).__name__!r}.",
            recovery_hint="After an ordinary regression use sp.estat(fit, 'hettest').",
        )
    e = np.asarray(result.data_info["residuals"], dtype=float).ravel()
    n = e.size
    names: List[str]
    if variables is None:
        Z = _regressors(result, model, data)
        names = ["regressors of the model"]
    else:
        names = [variables] if isinstance(variables, str) else list(variables)
        if data is None:
            record = get_call_record(result)
            frames = [] if record is None else list(record.frames().values())
            data = frames[0].get() if len(frames) == 1 else None
        if data is None:
            raise MethodIncompatibility(
                "spatial_hettest: the frame the model was fitted on no longer "
                "exists, so variables= cannot be looked up.",
                recovery_hint="Pass data=.",
            )
        missing = [v for v in names if v not in data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing, list(data.columns), context="spatial_hettest"
            )
        if len(data) != n:
            raise MethodIncompatibility(
                f"spatial_hettest: data has {len(data)} rows, the model {n}.",
                recovery_hint="Pass the frame the model was fitted on.",
            )
        V = data[names].to_numpy(dtype=float)
        if not np.all(np.isfinite(V)):
            raise DataInsufficient(
                "spatial_hettest: variables has missing or infinite values.",
                recovery_hint="Use variables observed for every unit.",
            )
        Z = np.column_stack([np.ones(n), V])
    Q, R = np.linalg.qr(Z)
    d = np.abs(np.diag(R))
    rank = int(_matrix_rank(Z))
    if rank < Z.shape[1] or d.min() == 0:
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        Q = U[:, :rank]
    df = rank - 1
    if df < 1 or n <= rank:
        raise DataInsufficient(
            "spatial_hettest: no variable left to explain the variance.",
            recovery_hint="Name at least one column that varies in variables=.",
        )
    s2 = float(e @ e) / n
    if not s2 > 0:
        raise DataInsufficient(
            "spatial_hettest: the residuals are all zero.",
            recovery_hint="The model fits exactly; there is no variance to test.",
        )
    g = e**2 / s2 - 1.0
    fitted = Q @ (Q.T @ g)
    ess = float(fitted @ fitted)
    stat = n * ess / float(g @ g) if studentize else 0.5 * ess
    return SpatialHetTestResult(
        statistic=float(stat),
        df=df,
        p_value=float(sp_stats.chi2.sf(stat, df)),
        studentized=bool(studentize),
        variables=", ".join(names),
        model=model,
    )
