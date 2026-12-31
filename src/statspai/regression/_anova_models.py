"""Comparison of nested fitted models: R's ``anova(m1, m2, ...)``.

Three tables, chosen by what the fits are:

* linear regressions (``sp.regress``, ``sp.feols``): residual sums of
  squares and F tests (R ``anova.lm``);
* generalised linear models (``sp.glm``, ``sp.logit``, ``sp.probit``,
  ``sp.poisson``): residual deviances, with a chi-squared test when the
  family fixes the dispersion and an F test when it is estimated
  (R ``anova.glm``);
* other maximum-likelihood fits: log-likelihoods and likelihood-ratio
  tests (:func:`statspai.lrtest` on each consecutive pair).

In the first two the denominator is the dispersion of the model with the
fewest residual degrees of freedom, whatever pair a row compares.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility, StatsPAIWarning

__all__ = ["anova_models", "is_fitted_model"]

_TESTS = (None, "F", "chi2")
_FIXED_DISPERSION = ("binomial", "bernoulli", "poisson")


def is_fitted_model(obj: Any) -> bool:
    """A StatsPAI estimation result (not a formula, frame or number)."""
    return hasattr(obj, "params") and hasattr(obj, "model_info")


def _info(m: Any) -> Dict[str, Any]:
    return getattr(m, "model_info", None) or {}


def _data(m: Any) -> Dict[str, Any]:
    return getattr(m, "data_info", None) or {}


def _kind(m: Any) -> str:
    mtype = str(_info(m).get("model_type", "")).lower()
    if mtype.startswith(("ols", "wls")):
        return "linear"
    if mtype == "glm" or mtype in ("logit", "probit", "cloglog", "poisson"):
        return "glm"
    return "ml"


def _absorbed(m: Any) -> bool:
    return bool(_info(m).get("fixed_effects"))


def _rss_df(m: Any) -> Tuple[float, int]:
    d = _data(m)
    rss = d.get("rss")
    if rss is None:
        e = d.get("residuals")
        if e is None or _info(m).get("weights_name"):
            raise MethodIncompatibility(
                "anova: a model does not store its residual sum of squares.",
                recovery_hint="Fit the models with sp.regress.",
            )
        e = np.asarray(e, dtype=float)
        rss = float(e @ e)
    return float(rss), int(d["df_resid"])


def _deviance_df(m: Any) -> Tuple[float, int, float, bool, str]:
    """Residual deviance, its df, the dispersion, whether the dispersion is
    estimated, and the family with its link."""
    info, diag = _info(m), getattr(m, "diagnostics", None) or {}
    mtype = str(info.get("model_type", "")).lower()
    if mtype == "glm":
        dev, family = float(diag["Deviance"]), str(info["family"]).lower()
        scale = float(diag.get("Dispersion", 1.0))
        estimated = family not in _FIXED_DISPERSION and "neg" not in family
        label = f"{family}({info.get('link')})"
    elif mtype == "poisson":
        dev, scale, estimated = float(diag["Deviance"]), 1.0, False
        label = f"poisson({info.get('link')})"
    else:  # a 0/1 outcome: the saturated log-likelihood is zero
        dev, scale, estimated = -2.0 * float(info["ll"]), 1.0, False
        label = f"binomial({info.get('link', mtype)})"
    return dev, int(_data(m)["df_resid"]), scale, estimated, label


def _design(m: Any) -> Optional[np.ndarray]:
    X = _data(m).get("X")
    if X is None or _absorbed(m):
        return None
    X = np.asarray(X, dtype=float)
    return X if X.ndim == 2 else None


def _refuse_unrelated(models: Sequence[Any]) -> None:
    """Same outcome, same rows, and each consecutive pair nested."""
    ns = [_data(m).get("nobs", getattr(m, "n_obs", None)) for m in models]
    if len({int(n) for n in ns if n is not None}) > 1:
        raise MethodIncompatibility(
            f"anova: the models were not all fitted to the same rows ({ns} "
            "observations).",
            recovery_hint="Refit the smaller model on the rows the larger one "
            "uses (drop rows with a missing value in any of its variables).",
            diagnostics={"nobs": ns},
        )
    ys = [_data(m).get("y") for m in models]
    a: Optional[np.ndarray]
    b: Optional[np.ndarray]
    for j, y in enumerate(ys[1:], start=2):
        if (
            y is None
            or ys[0] is None
            or _absorbed(models[0]) != _absorbed(models[j - 1])
        ):
            continue
        a, b = np.asarray(ys[0], dtype=float), np.asarray(y, dtype=float)
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-10, atol=0.0):
            raise MethodIncompatibility(
                f"anova: model 1 and model {j} have different outcomes or rows.",
                recovery_hint="Compare models of the same outcome on the same rows.",
            )
    designs = [_design(m) for m in models]
    for j in range(1, len(models)):
        a, b = designs[j - 1], designs[j]
        if a is None or b is None or a.shape[0] != b.shape[0]:
            continue
        small, big = (a, b) if a.shape[1] <= b.shape[1] else (b, a)
        size = np.sqrt(np.einsum("ij,ij->j", small, small))
        size = np.where(size > 0, size, 1.0)
        fitted = big @ _lstsq(big, small / size, rcond=None)[0]
        gap = np.sqrt(np.max(np.sum((small / size - fitted) ** 2, axis=0)))
        if gap > 1e-6:
            raise MethodIncompatibility(
                f"anova: models {j} and {j + 1} are not nested: a regressor of "
                "the smaller model is not in the larger one.",
                recovery_hint="Compare nested models, or use sp.nnest / "
                "sp.vuong for non-nested ones.",
            )


def _warn_robust(models: Sequence[Any], what: str) -> None:
    robust = [
        str(_info(m).get("robust", _info(m).get("vcov_type", "nonrobust"))).lower()
        for m in models
    ]
    if any(r not in ("nonrobust", "iid", "none", "oim", "classical") for r in robust):
        warnings.warn(
            StatsPAIWarning(
                f"anova: the table compares {what}; the robust or clustered "
                "covariance the fits asked for does not enter it. Use "
                "result.test('b = 0, c = 0') on the larger model for a robust "
                "Wald test.",
                diagnostics={"vce": robust},
            ),
            stacklevel=4,
        )


def _tail(stat: str, value: float, df: int, df_scale: float) -> float:
    if not np.isfinite(value) or value < 0:
        return float("nan")
    if stat == "F":
        return float(stats.f.sf(value, abs(df), df_scale))
    return float(stats.chi2.sf(value, abs(df)))


def _scaled_table(
    fit: List[float],
    df_resid: List[int],
    scale: float,
    df_scale: float,
    stat: str,
    columns: Tuple[str, str],
) -> pd.DataFrame:
    """Rows of ``anova.lm`` / ``anova.glm``: each model against the one
    before it, over a common dispersion."""
    rows = []
    for j, (value, dfr) in enumerate(zip(fit, df_resid)):
        row: Dict[str, float] = {"df_resid": float(dfr), columns[0]: value}
        if j == 0:
            row.update({"df": np.nan, columns[1]: np.nan, stat: np.nan})
            row["pvalue"] = np.nan
        else:
            df = df_resid[j - 1] - dfr
            drop = fit[j - 1] - value
            if df == 0:
                s = np.nan
            elif stat == "F":
                s = drop / df / scale
            else:
                s = float(np.sign(df)) * drop / scale
            row.update({"df": float(df), columns[1]: drop, stat: s})
            row["pvalue"] = _tail(stat, s, df, df_scale)
        rows.append(row)
    return pd.DataFrame(rows)


def anova_models(models: Sequence[Any], test: Optional[str] = None) -> pd.DataFrame:
    """The table of ``sp.anova(m1, m2, ...)``; see :func:`statspai.anova`."""
    if test not in _TESTS:
        raise MethodIncompatibility(
            f"anova: test must be 'F', 'chi2' or None; got {test!r}.",
            recovery_hint="None picks F for linear models and for GLMs with an "
            "estimated dispersion, chi2 otherwise.",
        )
    bad = [j for j, m in enumerate(models, start=1) if not is_fitted_model(m)]
    if bad:
        j = bad[0]
        raise MethodIncompatibility(
            f"anova: argument {j} is a {type(models[j - 1]).__name__}, not a "
            "fitted model.",
            recovery_hint="sp.anova(m1, m2, ...) compares fitted models; "
            "sp.anova('y ~ C(a) * C(b)', data=df) tabulates one formula.",
        )
    if len(models) < 2:
        raise MethodIncompatibility("anova: a comparison needs two or more models.")
    kinds = {_kind(m) for m in models}
    if len(kinds) > 1:
        names = [str(_info(m).get("model_type")) for m in models]
        raise MethodIncompatibility(
            f"anova: the models are of different kinds ({names}).",
            recovery_hint="Fit all of them with the same estimator.",
        )
    _refuse_unrelated(models)
    kind = kinds.pop()
    if kind == "ml":
        out = _likelihood_table(models, test)
    elif kind == "linear":
        _warn_robust(models, "residual sums of squares")
        pairs = [_rss_df(m) for m in models]
        rss, dfr = [p[0] for p in pairs], [p[1] for p in pairs]
        big = int(np.argmin(dfr))
        stat = test or "F"
        scale = rss[big] / dfr[big]
        out = _scaled_table(rss, dfr, scale, dfr[big], stat, ("rss", "sum_sq"))
        out.attrs.update({"scale": scale, "df_scale": dfr[big], "test": stat})
    else:
        _warn_robust(models, "deviances")
        parts = [_deviance_df(m) for m in models]
        labels = sorted({p[4] for p in parts})
        if len(labels) > 1:
            raise MethodIncompatibility(
                f"anova: the models have different families or links ({labels}).",
                recovery_hint="Deviances are comparable within one family and "
                "link only.",
            )
        dev, dfr = [p[0] for p in parts], [p[1] for p in parts]
        big = int(np.argmin(dfr))
        scale, estimated = (parts[big][2], parts[big][3])
        stat = test or ("F" if estimated else "chi2")
        if stat == "F" and not estimated:
            warnings.warn(
                StatsPAIWarning(
                    f"anova: test='F' with the {labels[0]} family, whose "
                    "dispersion is fixed at 1; the chi-squared test is the "
                    "usual one.",
                ),
                stacklevel=3,
            )
        # R refers F to chi2 / df when the dispersion is not estimated
        df_scale = dfr[big] if estimated else np.inf
        out = _scaled_table(
            dev, dfr, scale, df_scale, stat, ("deviance_resid", "deviance")
        )
        out.attrs.update({"scale": scale, "df_scale": df_scale, "test": stat})
    out.index = [f"Model {j + 1}" for j in range(len(models))]
    out.attrs.update(
        {
            "kind": kind,
            "n": _data(models[0]).get("nobs"),
            "formulas": [_info(m).get("formula") for m in models],
        }
    )
    return out


def _likelihood_table(models: Sequence[Any], test: Optional[str]) -> pd.DataFrame:
    from ..multilevel.comparison import _n_estimated, _stored_loglik, lrtest

    if test == "F":
        raise MethodIncompatibility(
            "anova: test='F' needs linear models or GLMs; these fits are "
            "compared by their likelihoods.",
            recovery_hint="Use test='chi2' (the default here).",
        )
    rows: List[Dict[str, float]] = []
    previous: Optional[Tuple[Any, int]] = None
    for m in models:
        ll = _stored_loglik(m)
        if ll is None:
            raise MethodIncompatibility(
                "anova: a model stores neither a residual sum of squares nor a "
                "log-likelihood.",
                recovery_hint="Compare its coefficients with sp.test instead.",
            )
        k = _n_estimated(m, ll)
        row = {"n_params": float(k), "log_likelihood": ll}
        if previous is None:
            row.update({"df": np.nan, "chi2": np.nan, "pvalue": np.nan})
        else:
            small, big = (previous[0], m) if previous[1] <= k else (m, previous[0])
            lr = lrtest(small, big)
            sign = 1.0 if previous[1] <= k else -1.0
            row.update(
                {"df": sign * float(lr.df), "chi2": lr.chi2, "pvalue": lr.p_value}
            )
        rows.append(row)
        previous = (m, k)
    out = pd.DataFrame(rows)
    out.attrs.update({"scale": 1.0, "df_scale": np.inf, "test": "chi2"})
    return out
