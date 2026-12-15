"""
Predictions of mixed models, with the random effects and standard errors.

Shared by ``MixedResult.predict`` and ``MEGLMResult.predict``.  With random
effects the linear predictor is ``x'b + z'u_hat``.  Two standard errors:

* ``se_type="joint"``: estimation error of ``b`` and ``u`` together (lme4
  ``predict(se.fit = TRUE, re.form = NULL)``), see :mod:`._ranef_system`;
* ``se_type="fixed"``: the fixed effects only, the random effects taken as
  known (R ``marginaleffects``).

A level that was not in the estimation sample has ``u = 0``; its prior
variance ``z'Gz`` enters the joint standard error.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = [
    "fixed_design",
    "glmm_predict",
    "linear_prediction",
    "mixed_predict",
    "prediction_frame",
    "require_columns",
]


def require_columns(data: Any, columns: Sequence[str], what: str) -> None:
    """``data`` is a DataFrame holding ``columns``."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"predict() requires a pandas DataFrame for {what}.",
            recovery_hint="Pass a DataFrame with the model's columns.",
            diagnostics={"data_type": data.__class__.__name__},
        )
    missing = [c for c in dict.fromkeys(columns) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"predict(): missing column(s) {missing}",
            recovery_hint=(
                "Pass fixed-effect columns for marginal prediction; add "
                "random-effect, group and offset columns when the prediction "
                "uses them."
            ),
            diagnostics={"missing_columns": missing},
        )


def numeric_columns(
    data: pd.DataFrame, columns: Sequence[str], role: str
) -> np.ndarray:
    """``data[columns]`` as finite floats."""
    try:
        out = np.column_stack(
            [np.zeros((len(data), 0))]
            + [data[c].to_numpy(dtype=float) for c in columns]
        )
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"prediction {role} columns must be numeric.",
            recovery_hint="Use the columns and coding the model was fitted on.",
            diagnostics={"columns": list(columns), "error": str(exc)},
        ) from exc
    if not np.isfinite(out).all():
        raise MethodIncompatibility(
            f"prediction {role} columns must be finite.",
            recovery_hint="Drop rows with missing values first.",
            diagnostics={"columns": list(columns)},
        )
    return out


def fixed_design(result: Any, data: pd.DataFrame) -> np.ndarray:
    """Fixed-effect design of new rows, columns as ``result.params``."""
    names = list(result.params.index)
    formula = (getattr(result, "model_info", None) or {}).get("formula")
    if formula is None:
        cols = [n for n in names if n != "_cons"]
        require_columns(data, cols, "new data")
        X = numeric_columns(data, cols, "fixed-effect")
        return np.column_stack([np.ones(len(data)), X]) if "_cons" in names else X
    from ..postestimation._design import design_for
    from ..postestimation._design_levels import reject_unseen_levels

    require_columns(data, result.model_info.get("formula_columns", []), "new data")
    reject_unseen_levels(result.data_info.get("factor_levels"), data)
    X = np.asarray(design_for(result, data).build(data), dtype=float)
    if not np.isfinite(X).all():
        raise MethodIncompatibility(
            "prediction fixed-effect columns must be finite.",
            recovery_hint="Drop rows with missing values first.",
        )
    return X


def _check_se_type(se_type: str) -> None:
    if se_type not in ("joint", "fixed"):
        raise MethodIncompatibility(
            f"predict(): se_type must be 'joint' or 'fixed', got {se_type!r}.",
            recovery_hint="'joint' is lme4's, 'fixed' is marginaleffects'.",
        )


def _standard_error(
    result: Any, system: Any, X: np.ndarray, Z: Any, extra: Any, se_type: str
) -> np.ndarray:
    """Standard error of ``Xb`` (``Z=None``) or ``Xb + Zu``."""
    V = np.asarray(result._cov_fixed, dtype=float)
    if Z is None or se_type == "fixed":
        var = np.einsum("ni,ij,nj->n", X, V, X)
    else:
        # lme4 holds the variance parameters fixed; a robust or
        # Kenward-Roger fit puts its matrix in the place of that covariance
        own = getattr(result, "_vce", "oim") != "oim" or (
            getattr(result, "_df", None) is not None
        )
        var = system.variance(X, Z, extra, V if own else None)
    return np.asarray(np.sqrt(np.clip(var, 0.0, None)))


def linear_prediction(
    result: Any,
    data: pd.DataFrame,
    include_random: bool,
    offset: Optional[str],
    se: bool,
    se_type: str,
) -> Any:
    """``(eta, standard error or None)`` for the rows of ``data``."""
    _check_se_type(se_type)
    system = result._random_system() if include_random else None
    X = fixed_design(result, data)
    eta = X @ np.asarray(result.fixed_effects, dtype=float)
    if offset:
        require_columns(data, [offset], "new data")
        eta = eta + numeric_columns(data, [offset], "offset")[:, 0]
    Z: Any = None
    extra: Any = None
    if system is not None:
        from ._formula import add_interaction_keys

        keys = [c for t in system.terms for c in t.key_cols]
        slopes = [n for t in system.terms for n in t.names if n != "_cons"]
        data = add_interaction_keys(data, keys)
        require_columns(data, slopes + keys, "new data")
        numeric_columns(data, slopes, "random-effect")
        Z, extra, _ = system.design(data)
        eta = eta + system.effect(Z)
    if not se:
        return eta, None
    return eta, _standard_error(result, system, X, Z, extra, se_type)


def mixed_predict(
    result: Any,
    data: Optional[pd.DataFrame],
    include_random: bool,
    se: bool,
    se_type: str,
) -> Any:
    """Body of ``MixedResult.predict`` beyond the stored fitted values."""
    if data is not None:
        eta, sd = linear_prediction(result, data, include_random, None, se, se_type)
        index = data.index
    else:
        _check_se_type(se_type)
        index = result._row_labels
        eta = result.predict(include_random=include_random).to_numpy()
        system = result._random_system()
        if system is None:
            raise MethodIncompatibility(
                "predict(): standard errors for a model without random effects "
                "need the data.",
                recovery_hint="Pass the DataFrame: res.predict(df, se=True).",
            )
        Z = system.Z if include_random else None
        zero = np.zeros(eta.size)
        sd = _standard_error(result, system, system.X, Z, zero, se_type)
    if se:
        return prediction_frame(index, eta, sd)
    return pd.Series(eta, index=index, name="yhat")


def glmm_predict(
    result: Any,
    data: pd.DataFrame,
    include_random: bool,
    type_: str,
    se: bool,
    se_type: str,
) -> Any:
    """Body of ``MEGLMResult.predict``."""
    ordinal = result.family == "ordinal"
    if ordinal and type_ == "response" and se:
        raise MethodIncompatibility(
            "predict(): standard errors of category probabilities are not "
            "available.",
            recovery_hint="Use type='linear' with se=True, or se=False.",
        )
    eta, sd = linear_prediction(
        result, data, include_random, result._offset_name, se, se_type
    )
    if ordinal and type_ == "response":
        from ._ordinal_model import category_probabilities

        return category_probabilities(result, data, eta)
    name = "eta"
    if type_ == "response":
        name = "mu"
        eta, slope = result._mean_and_slope(eta)
        sd = None if sd is None else np.abs(slope) * sd
    if sd is not None:
        return prediction_frame(data.index, eta, sd)
    return pd.Series(eta, index=data.index, name=name)


def prediction_frame(index: Any, fit: np.ndarray, se: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"fit": fit, "se": se}, index=index)
