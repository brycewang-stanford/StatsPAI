"""Stata / fixest small-sample conventions for ``sp.panel`` standard errors.

``sp.panel`` fits its static models through linearmodels, whose covariance
scaling follows linearmodels' own ``debiased`` / ``count_effects`` rules and
matches neither Stata's ``xtreg`` nor R's ``fixest`` once standard errors are
robust or clustered. ``ssc="stata"`` / ``ssc="fixest"`` recompute the covariance from
the transformed design on the same estimation sample and apply the reference
package's factor and reference distribution. Every rule below is pinned
against Stata 18 and fixest 0.14 on an unbalanced panel by
``tests/reference_parity/test_panel_ssc_stata_parity.py``.

Notation: ``N`` observations used, ``k`` slope regressors (plus the constant
where the model has one), ``G`` clusters, ``K_full`` every estimated
parameter including absorbed fixed-effect levels.

Stata (the command each method corresponds to):

* ``fe`` -> ``xtreg, fe``; ``twoway`` -> ``xtreg ... i.t, fe``;
  ``pooled`` -> ``regress``; ``fd`` -> ``regress D.y D.x, nocons``;
  ``re`` -> ``xtreg, re``; ``be`` -> ``xtreg, be``.
* Unadjusted: ``s^2 = e'e / (N - K_full)``, t(N - K_full); ``re`` uses z.
* ``robust``: for ``fe`` / ``twoway`` / ``re`` Stata's ``vce(robust)`` *is*
  clustering on the panel variable; ``pooled`` / ``fd`` get HC1,
  ``N / (N - K_full)``.
* Cluster: ``G/(G-1) * (N-1)/(N-K)``, t(G - 1) (z for ``re``). When the
  cluster nests the panel variable (``xtreg``), the unit effects are not
  counted beyond the constant: ``K = K_full - (G_unit - 1)``. When it does
  not, ``xtreg`` refuses and ``areg, absorb(id)`` counts everything:
  ``K = K_full``.

fixest (``ssc(adj=TRUE, fixef.K="nested", cluster.adj=TRUE, t.df="min")``):

* Unadjusted and ``hetero``: ``N - K_full``, t(N - K_full).
* Cluster: ``G/(G-1) * (N-1)/(N-K)`` with every fixed-effect dimension
  nested in the cluster counted as one level:
  ``K = K_full - sum(levels_d - 1)`` over nested dimensions; t(G - 1).

None (``ssc="none"``, R ``plm``'s ``vcovHC`` default):

* No finite-sample factor on the robust and cluster sandwiches: cluster is
  CR0 (``vcovHC(method="arellano", type="HC0")``), ``robust`` without a
  cluster is HC0 on the transformed design (``method="white1"``).
  Unadjusted is ``e'e / (N - K_full)`` as everywhere. Reference
  distribution t(N - K_full), the residual degrees of freedom ``lmtest::
  coeftest`` uses after ``plm``; never z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ._fd_periods import FD_CLOCK_COLUMN

SSC_CHOICES = ("stata", "fixest", "none")

_STATA_COMMAND = {
    "fe": "xtreg, fe",
    "twoway": "xtreg ... i.t, fe",
    "pooled": "regress",
    "fd": "regress D.y D.x, nocons",
    "re": "xtreg, re",
    "be": "xtreg, be",
    "mundlak": "xtreg ... (unit means), re",
    "chamberlain": "xtreg ... (x of every period), re",
}


def resolve_ssc(ssc: Optional[str], method: str) -> Optional[str]:
    """Validate an explicit ``ssc=`` for ``method``.

    ``None`` and ``'linearmodels'`` return ``None`` (linearmodels' scaling);
    the caller turns a default ``None`` into ``'stata'`` where
    :func:`default_change_applies`.
    """
    if ssc is None:
        return None
    key = str(ssc).lower()
    if key == "linearmodels":
        return None
    if key not in SSC_CHOICES:
        raise MethodIncompatibility(
            f"ssc={ssc!r} is not supported; use 'stata', 'fixest', "
            "'linearmodels' or 'none'.",
            diagnostics={"ssc": ssc, "choices": [*SSC_CHOICES, "linearmodels"]},
            recovery_hint=(
                "ssc='stata': xtreg / regress, G/(G-1)*(N-1)/(N-K) for "
                "clusters; 'fixest': R fixest's default ssc(); "
                "'linearmodels': linearmodels' own scaling; 'none': no "
                "small-sample factor (CR0 / HC0, R plm's vcovHC default). "
                "Omitting ssc= uses 'stata' where it differs from "
                "linearmodels and linearmodels' scaling elsewhere."
            ),
        )
    supported = (
        {"fe", "twoway", "pooled", "fd"} if key == "fixest" else set(_STATA_COMMAND)
    )
    if method not in supported:
        raise MethodIncompatibility(
            f"ssc={key!r} is not defined for method={method!r}.",
            diagnostics={"ssc": key, "method": method},
            recovery_hint=(
                "fixest has no random-effects or between estimator; use "
                "ssc='stata' for those."
                if key == "fixest"
                else "Drop ssc= for this method."
            ),
        )
    return key


#: Methods whose t / z, cluster factor or meaning of ``robust`` differ
#: between linearmodels and the Stata command (measured 2026-10-24 on the
#: data of ``test_inference_conventions_stata_parity.py``).
_ROBUST_IS_CLUSTER = {"fe", "twoway", "re", "mundlak", "chamberlain"}
_Z_METHODS = {"re", "mundlak", "chamberlain"}


def default_change_applies(method: str, robust: Any, cluster: Any) -> bool:
    """Does the default ``ssc=None`` resolve to ``'stata'`` for this fit?

    It does (since 1.42) where ``'stata'`` changes the standard errors or
    the reference distribution and is defined: one-way clustering (all methods but
    ``be``), ``robust='robust'`` where ``xtreg`` clusters on the panel
    variable, and the random-effects family (z rather than t). The
    classical ``fe`` / ``twoway`` / ``pooled`` / ``fd`` / ``be`` fits are
    the same number under both conventions; kernel, Driscoll-Kraay and
    two-way clustering have no Stata counterpart and keep linearmodels'.
    """
    if method not in _STATA_COMMAND:
        return False
    rob = str(robust).lower() if robust not in (None, False) else "nonrobust"
    if rob not in ("nonrobust", "unadjusted", "robust"):
        return False
    if cluster is not None:
        if isinstance(cluster, (list, tuple)) or str(cluster) == "twoway":
            return False
        return method != "be"
    if rob == "robust":
        # pooled / fd: HC1 in both conventions
        return method in _ROBUST_IS_CLUSTER
    return method in _Z_METHODS


@dataclass
class SSCInference:
    """Covariance and reference distribution under a named convention."""

    vcov: pd.DataFrame
    df_inference: Optional[float]  # None -> z
    vce: str  # 'unadjusted' | 'robust' | 'cluster'
    n_clusters: Optional[int]
    reference: str
    convention: str = "stata"  # 'stata' | 'fixest' | 'none'


def _cluster_groups(
    cluster: Any, entity: str, time: str, frame: pd.DataFrame
) -> Optional[np.ndarray]:
    if cluster is None or cluster is False:
        return None
    if cluster == "twoway" or isinstance(cluster, (list, tuple)):
        raise MethodIncompatibility(
            "ssc= supports one-way clustering only.",
            diagnostics={"cluster": cluster},
            recovery_hint="Cluster on one variable, or use "
            "sp.feols(..., vcov={'CRV1': 'a+b'}) for two-way clustering.",
        )
    if cluster is True or cluster in ("entity", entity):
        col = entity
    elif cluster in ("time", time):
        col = time
    else:
        col = cluster
    if col not in frame.columns:
        from ..exceptions import ColumnNotFound

        # the same error as the linearmodels path (a bare KeyError before,
        # reached by default since ssc='stata' became the default in 1.42)
        raise ColumnNotFound.from_missing(
            {"cluster": cluster},
            list(frame.columns),
            message=f"cluster column {cluster!r} not found in data.",
            extra_hint="Or pass 'entity', 'time' or 'twoway'.",
            extra_diagnostics={"cluster": cluster},
        )
    codes: np.ndarray = pd.factorize(frame[col])[0]
    return codes


def _nests(inner: np.ndarray, outer: np.ndarray) -> bool:
    """True when every level of ``inner`` sits inside one level of ``outer``."""
    pairs = pd.DataFrame({"i": inner, "o": outer}).drop_duplicates()
    return bool(pairs["i"].is_unique)


def _ols(Xw: np.ndarray, yw: np.ndarray) -> np.ndarray:
    coef: np.ndarray = _lstsq(Xw, yw, rcond=None)[0]
    return coef


def _check_params(
    b: np.ndarray, reference: pd.Series, names: List[str], method: str
) -> None:
    if b.size == 0:  # intercept-only fixed effects: nothing to compare
        return
    ref = reference.reindex(names).to_numpy(dtype=float)
    scale = max(1.0, float(np.max(np.abs(ref))))
    gap = float(np.max(np.abs(b - ref)))
    # Two-way demeaning is iterative on both sides; 1e-7 is far above either
    # tolerance and far below any real disagreement.
    if not np.isfinite(gap) or gap > 1e-7 * scale:
        raise RuntimeError(
            f"sp.panel(ssc=...): the transformed {method} design reproduces "
            f"the coefficients only to {gap:.2e}; the covariance would not "
            "describe the reported estimates."
        )


def _dk_lag(dk_lags: Optional[int], n_periods: int) -> int:
    """Bartlett truncation lag: the one asked for, or the plug-in
    ``floor(4 (T/100)^(2/9))`` that xtscc and linearmodels both default to."""
    if dk_lags is None:
        return int(np.floor(4.0 * (n_periods / 100.0) ** (2.0 / 9.0)))
    if isinstance(dk_lags, bool) or int(dk_lags) != dk_lags or dk_lags < 0:
        raise MethodIncompatibility(
            f"dk_lags must be a non-negative integer; got {dk_lags!r}.",
            recovery_hint="Pass e.g. dk_lags=4 (xtscc's lag(4)).",
        )
    if dk_lags >= n_periods:
        raise MethodIncompatibility(
            f"dk_lags={dk_lags} needs more than {n_periods} periods.",
            diagnostics={"dk_lags": int(dk_lags), "n_periods": n_periods},
            recovery_hint="Use a lag below the number of periods.",
        )
    return int(dk_lags)


def panel_ssc_inference(
    *,
    ssc: str,
    method: str,
    data: pd.DataFrame,
    dep_var: str,
    exog: List[str],
    entity: str,
    time: str,
    robust: str,
    cluster: Any,
    weights: Optional[str],
    lm_result: Any,
    dk_lags: Optional[int] = None,
) -> SSCInference:
    """Covariance of ``lm_result.params`` under ``ssc`` (see module doc)."""
    driscoll_kraay = robust in ("kernel", "driscoll-kraay")
    if driscoll_kraay and (
        ssc != "stata" or method not in ("pooled", "fe") or weights is not None
    ):
        raise MethodIncompatibility(
            "ssc= with Driscoll-Kraay standard errors is Stata's xtscc: "
            "ssc='stata', method='pooled' or 'fe', no weights "
            f"(got ssc={ssc!r}, method={method!r}"
            + (", weights" if weights is not None else "")
            + ").",
            diagnostics={"robust": robust, "ssc": ssc, "method": method},
            recovery_hint="Drop ssc= for linearmodels' Driscoll-Kraay scaling.",
        )
    # the time (or entity) column may also be a regressor: list it once
    cols = list(dict.fromkeys([dep_var, *exog, entity, time]))
    extra = [
        c
        for c in (weights, cluster)
        if isinstance(c, str) and c in data.columns and c not in cols
    ]
    if method == "fd" and FD_CLOCK_COLUMN in data.columns:
        extra.append(FD_CLOCK_COLUMN)
    frame = data[cols + extra].dropna().sort_values([entity, time], kind="stable")
    frame = frame.reset_index(drop=True)
    params = lm_result.params
    names = list(params.index)
    has_const = "const" in names
    w = (
        frame[weights].to_numpy(dtype=float)
        if weights is not None
        else np.ones(len(frame))
    )

    y = frame[dep_var].to_numpy(dtype=float)
    # a text / category regressor enters the fit as linearmodels' indicators
    # (``g.10``, first level dropped); rebuild the same columns, not a cast
    from linearmodels.panel.data import convert_columns

    if exog:
        Xf = pd.concat(
            [convert_columns(frame[c], drop_first=True) for c in exog], axis=1
        )
        exog = [str(c) for c in Xf.columns]
        X = Xf.to_numpy(dtype=float)
    else:  # intercept-only model
        X = np.empty((len(frame), 0))
    unit = pd.factorize(frame[entity])[0]
    period = pd.factorize(frame[time])[0]
    n_unit = int(unit.max()) + 1
    n_period = int(period.max()) + 1
    fe_dims: Dict[str, np.ndarray] = {}

    if method in ("fe", "twoway"):
        from .hdfe import Absorber

        fe = pd.DataFrame({"u": unit})
        fe_dims["u"] = unit
        if method == "twoway":
            fe["t"] = period
            fe_dims["t"] = period
        ab = Absorber(
            fe,
            weights=w,
            drop_singletons=False,
            tol=1e-13,
            maxiter=100_000,
            n_obs=len(frame),
        )
        Xt = ab.demean(X)
        yt = ab.demean(y)
        k_full = X.shape[1] + n_unit + (n_period - 1 if method == "twoway" else 0)
    elif method == "fd":
        # the same pairs as the fit: one step apart on its clock
        # (_fd_periods), not adjacent among the periods left in the sample
        if FD_CLOCK_COLUMN in frame.columns:
            pos = frame[FD_CLOCK_COLUMN].to_numpy(dtype=float)
        else:
            levels = np.sort(frame[time].unique())
            pos = np.searchsorted(levels, frame[time].to_numpy()).astype(float)
        same = np.r_[False, unit[1:] == unit[:-1]]
        consecutive = np.r_[False, np.abs(pos[1:] - pos[:-1] - 1.0) <= 1e-9]
        keep = same & consecutive
        Xt = (X[1:] - X[:-1])[keep[1:]]
        yt = (y[1:] - y[:-1])[keep[1:]]
        frame = frame.loc[keep].reset_index(drop=True)
        w = w[keep]
        unit = unit[keep]
        k_full = X.shape[1]
    elif method in ("re", "mundlak", "chamberlain"):
        Xc = np.column_stack([np.ones(len(frame)), X]) if has_const else X
        re_transform = getattr(lm_result, "re_transform", None)
        if re_transform is not None:
            # plm's random_method / effect: the fit's own quasi-demeaning
            Xt = re_transform(Xc, unit, period)
            yt = re_transform(y, unit, period)
        else:
            theta = lm_result.theta.iloc[:, 0]
            th = theta.reindex(frame[entity]).to_numpy(dtype=float)
            means_X = pd.DataFrame(Xc).groupby(unit).transform("mean").to_numpy()
            means_y = pd.Series(y).groupby(unit).transform("mean").to_numpy()
            Xt = Xc - th[:, None] * means_X
            yt = y - th * means_y
        k_full = Xc.shape[1]
    elif method == "be":
        Xc = np.column_stack([np.ones(len(frame)), X])
        Xt = pd.DataFrame(Xc).groupby(unit).mean().to_numpy()
        yt = pd.Series(y).groupby(unit).mean().to_numpy()
        w = np.ones(len(yt))
        k_full = Xc.shape[1]
    else:  # pooled
        Xt = np.column_stack([np.ones(len(frame)), X]) if has_const else X
        yt = y
        k_full = Xt.shape[1]

    if method in ("re", "mundlak", "chamberlain", "be", "pooled") and has_const:
        order = ["const", *exog]
    else:
        order = list(exog)

    n = len(yt)
    if n != int(lm_result.nobs):
        raise RuntimeError(
            f"sp.panel(ssc=...): rebuilt {n} observations but the fit used "
            f"{int(lm_result.nobs)}."
        )
    w_norm = w * (n / w.sum())  # Stata aweights sum to N
    sw = np.sqrt(w_norm)
    Xw = Xt * sw[:, None]
    yw = yt * sw
    b = _ols(Xw, yw)
    _check_params(b, params, order, method)
    e = yw - Xw @ b
    bread = np.linalg.inv(Xw.T @ Xw)

    if driscoll_kraay:
        # xtscc (Hoechle): the scores are summed within period, the
        # Newey-West sum over periods uses Bartlett weights 1 - j/(m + 1),
        # and the factor is T/(T-1) * (N-1)/(N-K) with K the slopes plus
        # the constant (the absorbed unit effects are not counted);
        # inference is t(T - 1).
        levels = np.sort(frame[time].unique())
        pos = np.searchsorted(levels, frame[time].to_numpy())
        n_t = len(levels)
        if n_t < 2:
            raise MethodIncompatibility(
                "Driscoll-Kraay standard errors need at least two periods.",
                diagnostics={"n_periods": n_t},
                recovery_hint="Use a panel with several periods.",
            )
        m = _dk_lag(dk_lags, n_t)
        h = np.zeros((n_t, Xw.shape[1]))
        np.add.at(h, pos, Xw * e[:, None])
        meat = h.T @ h
        for j in range(1, m + 1):
            gamma = h[j:].T @ h[:-j]
            meat += (1.0 - j / (m + 1.0)) * (gamma + gamma.T)
        k_dk = Xw.shape[1] + (1 if method == "fe" else 0)
        factor = (n_t / (n_t - 1.0)) * ((n - 1.0) / (n - k_dk))
        V = factor * (bread @ meat @ bread)
        return SSCInference(
            vcov=pd.DataFrame(V, index=order, columns=order).loc[names, names],
            df_inference=float(n_t - 1),
            vce="driscoll-kraay",
            n_clusters=None,
            reference=f"Stata xtscc{', fe' if method == 'fe' else ''}, lag({m})",
            convention=ssc,
        )

    groups = _cluster_groups(cluster, entity, time, frame)
    if method == "be" and (groups is not None or robust != "nonrobust"):
        raise MethodIncompatibility(
            "Stata's xtreg, be has conventional standard errors only.",
            diagnostics={"method": method, "robust": robust, "cluster": cluster},
            recovery_hint="Drop robust= / cluster= for method='be'.",
        )
    z_dist = ssc == "stata" and method in ("re", "mundlak", "chamberlain")
    if ssc == "none" and robust == "robust" and groups is None:
        S = Xw * e[:, None]
        V = bread @ (S.T @ S) @ bread
        return SSCInference(
            vcov=pd.DataFrame(V, index=order, columns=order).loc[names, names],
            df_inference=float(n - k_full),
            vce="robust",
            n_clusters=None,
            reference=_reference(ssc, method, "robust"),
            convention=ssc,
        )
    if groups is None and robust == "robust":
        if ssc == "stata" and method in (
            "fe",
            "twoway",
            "re",
            "mundlak",
            "chamberlain",
        ):
            groups = unit  # xtreg: vce(robust) is vce(cluster panelvar)
        else:
            S = Xw * e[:, None]
            V = (n / (n - k_full)) * (bread @ (S.T @ S) @ bread)
            return SSCInference(
                vcov=pd.DataFrame(V, index=order, columns=order).loc[names, names],
                df_inference=None if z_dist else float(n - k_full),
                vce="robust",
                n_clusters=None,
                reference=_reference(ssc, method, "robust"),
                convention=ssc,
            )

    if groups is None:
        V = (float(e @ e) / (n - k_full)) * bread
        return SSCInference(
            vcov=pd.DataFrame(V, index=order, columns=order).loc[names, names],
            df_inference=None if z_dist else float(n - k_full),
            vce="unadjusted",
            n_clusters=None,
            reference=_reference(ssc, method, "unadjusted"),
            convention=ssc,
        )

    G = int(groups.max()) + 1
    if G < 2:
        raise MethodIncompatibility(
            "Cluster-robust SEs need at least two clusters.",
            diagnostics={"n_clusters": G},
            recovery_hint="Cluster on a variable with more than one value.",
        )
    k_c = k_full
    if ssc == "stata" and method in ("fe", "twoway") and _nests(unit, groups):
        k_c = k_full - (n_unit - 1)
    elif ssc == "fixest":
        for dim in fe_dims.values():
            if _nests(dim, groups):
                k_c -= int(dim.max())  # levels - 1
    S = Xw * e[:, None]
    sg = np.zeros((G, S.shape[1]))
    np.add.at(sg, groups, S)
    factor = 1.0 if ssc == "none" else (G / (G - 1)) * ((n - 1) / (n - k_c))
    V = factor * (bread @ (sg.T @ sg) @ bread)
    if ssc == "none":
        df_cluster: Optional[float] = float(n - k_full)
    else:
        df_cluster = None if z_dist else float(G - 1)
    return SSCInference(
        vcov=pd.DataFrame(V, index=order, columns=order).loc[names, names],
        df_inference=df_cluster,
        vce="cluster",
        n_clusters=G,
        reference=_reference(ssc, method, "cluster"),
        convention=ssc,
    )


def _reference(ssc: str, method: str, vce: str) -> str:
    if ssc == "none":
        v = {
            "unadjusted": "vcov()",
            "robust": "vcovHC(method='white1', type='HC0')",
            "cluster": "vcovHC(method='arellano', type='HC0')",
        }[vce]
        return f"R plm {v}, no small-sample factor, t(N - K)"
    if ssc == "fixest":
        v = {"unadjusted": "iid", "robust": "hetero", "cluster": "cluster"}[vce]
        return f"R fixest::feols(vcov='{v}') default ssc()"
    return f"Stata {_STATA_COMMAND[method]} ({vce})"
