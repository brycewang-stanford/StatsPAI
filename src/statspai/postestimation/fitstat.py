"""Scalar measures of fit (SPost ``fitstat``).

``sp.fitstat(result)`` reports, after ``logit`` / ``probit``, ``ologit`` /
``oprobit``, ``mlogit``, ``poisson`` / ``nbreg``, the zero-inflated,
hurdle and zero-truncated count models and ``tobit`` (and any result
carrying its model and intercept-only log-likelihoods), the measures of
Long and Freese's ``fitstat``: deviance and LR chi2, the pseudo-R2 family
(McFadden and adjusted, Cox-Snell / ML, Cragg-Uhler / Nagelkerke,
McKelvey-Zavoina, Efron, Tjur, count and adjusted count) and AIC / BIC
(including ``BIC'``).

Conventions are ``fitstat``'s: ``K`` counts every estimated parameter
(cut points and ``ln alpha`` included); ``AIC = -2 LL + 2K``,
``BIC = -2 LL + K ln N``, ``BIC' = -LR + df ln N``; the variance of the
linear prediction in McKelvey-Zavoina uses ``N - 1``; the count R2
predicts the outcome with the largest probability (``p > 0.5`` for a
binary outcome).

Two-part count models are compared with the model that has a constant in
*both* equations, as SPost's ``fitstat`` and R's ``pscl::pR2`` do; Stata's
own ``LR chi2`` and ``e(ll_0)`` after ``zip`` / ``zinb`` keep the
inflation regressors. After ``tobit``, ``K`` counts ``sigma``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["fitstat"]


def _first(mapping: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = mapping.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _kind(result: Any) -> str:
    mi = getattr(result, "model_info", None) or {}
    mt = str(mi.get("model_type", ""))
    table = {
        "Logit": "logit",
        "Probit": "probit",
        "Ordered Logit": "ologit",
        "Ordered Probit": "oprobit",
        "Multinomial Logit": "mlogit",
        "Poisson": "poisson",
    }
    if mt in table:
        return table[mt]
    if mt.startswith("NegBin (NB2)"):
        return "nbreg"
    if mt == "Truncated Poisson":
        return "tpoisson"
    if mt == "Truncated negative binomial":
        return "tnbreg"
    zi = (getattr(result, "data_info", None) or {}).get("zi_kind")
    if zi:
        return str(zi)
    state = getattr(result, "_ml_state", None)
    if isinstance(state, dict) and state.get("model") == "tobit":
        return "tobit"
    return "other"


def _null_loglik(result: Any, kind: str) -> Optional[float]:
    """Intercept-only log-likelihood of a model that does not store it."""
    from ._fitstat_null import tobit_null_loglik, twopart_null_loglik

    if kind == "tobit":
        design = getattr(result, "_cm_design", None)
        if design is None:
            raise MethodIncompatibility(
                "fitstat: not available after a weighted tobit, whose "
                "pseudo-likelihood has no likelihood-ratio measures.",
                recovery_hint="Refit without weights=, or test the regressors "
                "with sp.test.",
            )
        if "Intercept" not in design["names"]:
            raise MethodIncompatibility(
                "fitstat: the tobit has no constant, so the constant-only "
                "model it is measured against is not nested in it.",
                recovery_hint="Refit with a constant.",
            )
        return tobit_null_loglik(design["y"], design["ll"], design["ul"])
    if kind.startswith(("zip", "zinb", "hurdle")):
        y = (getattr(result, "data_info", None) or {}).get("y")
        if y is None:
            return None
        # with a constant mean the NB1 and NB2 forms are the same model
        return twopart_null_loglik(
            np.asarray(y, dtype=float),
            negbin=not kind.endswith(("zip", "poisson")),
            inflated=not kind.startswith("hurdle"),
        )
    return None


def _ordered_xb(result: Any) -> Optional[np.ndarray]:
    """``x'b`` of an ordered fit on its estimation sample, if rebuildable."""
    from ._ldv_models import ldv_model
    from .marginaleffects import _fitted_frame

    model = ldv_model(result)
    frame = _fitted_frame(result)
    idx = (getattr(result, "data_info", None) or {}).get("sample_index")
    if model is None or frame is None or idx is None:
        return None
    rows = frame.loc[list(idx)]
    X = model.designs(rows)[0].build(rows)
    return np.asarray(X @ model.theta[model.eq_pos[0]], dtype=float)


def fitstat(result: Any, *, mz_divisor: Literal["n-1", "n"] = "n-1") -> pd.Series:
    """Scalar measures of fit of a maximum-likelihood model (SPost ``fitstat``).

    Parameters
    ----------
    result : fitted result
        From ``sp.logit``, ``sp.probit``, ``sp.ologit``, ``sp.oprobit``,
        ``sp.mlogit``, ``sp.poisson``, ``sp.nbreg``, ``sp.zip_model``,
        ``sp.zinb``, ``sp.hurdle``, ``sp.tpoisson``, ``sp.tnbreg`` or
        ``sp.tobit``; other results work when they store the model and
        intercept-only log-likelihoods (``model_info['ll']`` / ``'ll_null'``
        or ``'log_likelihood'`` / ``'log_likelihood_0'``), giving the
        likelihood-based measures.
    mz_divisor : {'n-1', 'n'}, default 'n-1'
        Divisor of the variance of ``x'b`` in ``r2_mz`` and ``var_ystar``:
        ``'n-1'`` as SPost13, ``'n'`` as R ``DescTools::PseudoR2``.

    Returns
    -------
    pd.Series
        ``ll``, ``ll_0``, ``N``, ``K`` (parameters), ``deviance``,
        ``deviance_df``, ``lr_chi2``, ``lr_df``, ``lr_pvalue``,
        ``r2_mcfadden``, ``r2_mcfadden_adj``, ``r2_ml`` (Cox-Snell),
        ``r2_cu`` (Cragg-Uhler / Nagelkerke), ``aic``, ``aic_n``,
        ``bic``, ``bic_prime``; after binary and ordinal models
        and ``tobit`` ``r2_mz`` (McKelvey-Zavoina; SPost 4.1 leaves it out
        after ``tobit``), ``var_ystar``, ``var_error``; after
        binary models ``r2_efron`` and ``r2_tjur``; after binary,
        ordinal and multinomial models ``r2_count`` and
        ``r2_count_adj``. Measures that do not apply are absent.

    Raises
    ------
    MethodIncompatibility
        When the result carries no log-likelihoods.

    Notes
    -----
    ``ll_0`` is the maximized likelihood of the model with constants only:
    in **both** equations after the zero-inflated and hurdle models (SPost
    and ``pscl::pR2`` in R; Stata's own ``e(ll_0)`` after ``zip`` keeps the
    inflation regressors), and with ``sigma`` free after ``tobit``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=400)})
    >>> df["y"] = (0.3 + df["x"] + rng.logistic(size=400) > 0).astype(int)
    >>> fs = sp.fitstat(sp.logit("y ~ x", data=df))
    >>> bool(0 < fs["r2_mcfadden"] < 1)
    True
    """
    from .._deferred import stats

    if mz_divisor not in ("n-1", "n"):
        raise MethodIncompatibility(
            f"fitstat: mz_divisor must be 'n-1' or 'n'; got {mz_divisor!r}."
        )
    dd = 1 if mz_divisor == "n-1" else 0
    mi = getattr(result, "model_info", None) or {}
    di = getattr(result, "data_info", None) or {}
    dg = getattr(result, "diagnostics", None) or {}
    kind = _kind(result)
    if kind in ("tpoisson", "tnbreg"):
        # model_info["ll"] is the truncation point of these two
        ll = _first(dg, "log_likelihood")
    else:
        ll = _first(mi, "ll", "log_likelihood")
        if ll is None:
            ll = _first(dg, "log_likelihood", "Log-Likelihood")
    ll0 = _first(mi, "ll_null", "log_likelihood_0", "ll_0")
    if ll0 is None:
        ll0 = _first(dg, "ll_null", "Log-Likelihood_0", "Log-Lik. (null)")
    if ll0 is None and ll is not None:
        ll0 = _null_loglik(result, kind)
    if ll is None or ll0 is None:
        raise MethodIncompatibility(
            "fitstat: this result stores no model and intercept-only "
            "log-likelihoods.",
            recovery_hint="Use it after sp.logit / probit / ologit / oprobit / "
            "mlogit / poisson / nbreg / zip_model / zinb / hurdle / tobit.",
        )
    N = int(_first(di, "nobs", "n_obs") or 0)
    if N <= 0:
        raise MethodIncompatibility(
            "fitstat: the result does not record its number of observations.",
            recovery_hint="Refit with the current estimator.",
        )
    K = len(result.params)
    if kind == "nbreg":
        K += 1  # ln alpha, which params does not list
    cats = list(mi.get("categories") or [])
    k0 = {
        "logit": 1,
        "probit": 1,
        "poisson": 1,
        "nbreg": 2,
        "ologit": len(cats) - 1,
        "oprobit": len(cats) - 1,
        "mlogit": len(cats) - 1,
        "tpoisson": 1,
        "tnbreg": 2,
        "tobit": 2,
        "zip": 2,
        "hurdle_poisson": 2,
    }.get(kind)
    if k0 is None and kind.startswith(("zinb", "hurdle")):
        k0 = 3  # two constants and the dispersion
    lr = 2.0 * (ll - ll0)
    lr_df = int(K - k0) if k0 is not None else int(_first(mi, "lr_df") or K - 1)
    out: Dict[str, float] = {
        "ll": ll,
        "ll_0": ll0,
        "N": float(N),
        "K": float(K),
        "deviance": -2.0 * ll,
        "deviance_df": float(N - K),
        "lr_chi2": lr,
        "lr_df": float(lr_df),
        "lr_pvalue": float(stats.chi2.sf(lr, lr_df)),
        "r2_mcfadden": 1.0 - ll / ll0,
        "r2_mcfadden_adj": 1.0 - (ll - K) / ll0,
    }
    r2_ml = 1.0 - np.exp(2.0 * (ll0 - ll) / N)
    out["r2_ml"] = float(r2_ml)
    out["r2_cu"] = float(r2_ml / (1.0 - np.exp(2.0 * ll0 / N)))

    y = di.get("y")
    if kind in ("logit", "probit") and y is not None and di.get("X") is not None:
        yv = np.asarray(y, dtype=float)
        X = np.asarray(di["X"], dtype=float)
        xb = X @ result.params.to_numpy(dtype=float)
        p = 1.0 / (1.0 + np.exp(-xb)) if kind == "logit" else stats.norm.cdf(xb)
        v_err = np.pi**2 / 3.0 if kind == "logit" else 1.0
        v_xb = float(np.var(xb, ddof=dd))
        out["r2_mz"] = v_xb / (v_xb + v_err)
        out["var_ystar"] = v_xb + v_err
        out["var_error"] = v_err
        out["r2_efron"] = 1.0 - float(np.sum((yv - p) ** 2)) / float(
            np.sum((yv - yv.mean()) ** 2)
        )
        out["r2_tjur"] = float(p[yv == 1].mean() - p[yv == 0].mean())
        correct = float(np.sum((p > 0.5) == (yv == 1)))
        n_mode = float(max(yv.sum(), N - yv.sum()))
        out["r2_count"] = correct / N
        out["r2_count_adj"] = (correct - n_mode) / (N - n_mode)
    elif kind in ("ologit", "oprobit", "mlogit"):
        if kind in ("ologit", "oprobit"):
            xb_o = _ordered_xb(result)
            if xb_o is not None:
                v_err = np.pi**2 / 3.0 if kind == "ologit" else 1.0
                v_xb = float(np.var(xb_o, ddof=dd))
                out["r2_mz"] = v_xb / (v_xb + v_err)
                out["var_ystar"] = v_xb + v_err
                out["var_error"] = v_err
            else:
                warnings.warn(
                    f"fitstat: the data {kind} was fitted on are no longer "
                    "reachable, so McKelvey-Zavoina R2 is omitted; keep the "
                    "DataFrame alive while calling fitstat.",
                    UserWarning,
                    stacklevel=2,
                )
        probs = getattr(result, "predicted_probs", None)
        if probs is not None and y is not None and cats:
            # ologit / oprobit / mlogit store the outcome as category codes
            # 0..J-1 (the column order of predicted_probs), not as labels
            P = np.asarray(probs, dtype=float)
            yv = np.asarray(y)
            correct = float(np.sum(np.argmax(P, axis=1) == yv))
            n_mode = float(pd.Series(yv).value_counts().max())
            out["r2_count"] = correct / N
            out["r2_count_adj"] = (correct - n_mode) / (N - n_mode)
    elif kind == "tobit":
        design = getattr(result, "_cm_design")
        xb_t = design["X"] @ result.params.to_numpy(dtype=float)[:-1]
        v_err = float(result.params.iloc[-1]) ** 2
        v_xb = float(np.var(xb_t, ddof=dd))
        out["r2_mz"] = v_xb / (v_xb + v_err)
        out["var_ystar"] = v_xb + v_err
        out["var_error"] = v_err
    out["aic"] = -2.0 * ll + 2.0 * K
    out["aic_n"] = out["aic"] / N
    out["bic"] = -2.0 * ll + K * np.log(N)
    out["bic_prime"] = -lr + lr_df * np.log(N)
    s = pd.Series(out, name=kind)
    s.attrs["model"] = kind
    return s
