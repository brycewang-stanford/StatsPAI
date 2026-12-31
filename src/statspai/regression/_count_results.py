"""Result object of ``sp.count_reg`` and how a finished fit becomes one."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility
from ._count_fit import CountFit, CountSample, fit_count
from ._count_observe import Observation
from ._optim_helpers import se_from_vcov

__all__ = ["CountRegResults", "assemble_count_result", "nested_power_tests"]


class CountRegResults(EconometricResults):
    """Result of :func:`count_reg` and its Stata-named entries.

    ``params`` holds every estimated parameter: the coefficients of the log
    mean under their plain names, then the ancillary ones (``lnalpha``, or
    ``lnalpha:z`` when the dispersion has regressors), then ``inflate:z`` or
    ``heap5:z``. ``model_info['ancillary']`` has the ancillary parameters on
    their natural scale.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=500)})
    >>> df["y"] = rng.poisson(np.exp(0.5 + 0.3 * df["x"]) * rng.gamma(2, 0.5, 500))
    >>> fit = sp.count_reg("y ~ x", data=df, dist="gpoisson")
    >>> type(fit).__name__
    'CountRegResults'
    >>> list(fit.params.index)
    ['Intercept', 'x', 'atanhdelta']
    >>> p0 = fit.predict(what="pr(0)")
    >>> bool(abs(p0.mean() - (df["y"] == 0).mean()) < 0.05)
    True
    """

    _count: Observation
    _fitted_indices: List[np.ndarray]
    _margins_adapter: Callable[..., Any]

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "n",
        *,
        newdata: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Predictions on the estimation rows or on ``data``.

        Parameters
        ----------
        data, newdata : pd.DataFrame, optional
            New rows holding the regressors (and the exposure or offset).
        what : str, default 'n'
            ``'n'`` expected count, exposure and structural zeros included
            (Stata ``predict, n``); ``'ir'`` the same at exposure 1;
            ``'mu'`` the mean of the count distribution alone; ``'xb'`` the
            linear prediction with the offset; ``'pr(k)'`` / ``'pr(a,b)'``
            probabilities, ``b`` may be ``.``; ``'cm'`` and ``'cpr(k)'`` the
            mean and probabilities inside the truncation limits; ``'pinfl'``
            the probability of a structural zero; ``'var'`` the variance of
            the latent count.

        Returns
        -------
        numpy.ndarray
        """
        from ..postestimation._ldv_count_reg import CountRegModel

        if data is not None and newdata is not None:
            raise MethodIncompatibility(
                "CountRegResults.predict: pass data= or newdata=, not both.",
                recovery_hint="Use one of them.",
            )
        model = CountRegModel(self)
        opt = model.parse(what)
        frame = data if data is not None else newdata
        if frame is None:
            idx = self._fitted_indices
        else:
            idx = [
                D.build(frame) @ model.theta[p]
                for D, p in zip(model.designs(frame), model.eq_pos)
            ]
        return np.asarray(model.predict(model.theta, idx, opt)[:, 0], dtype=float)

    def irr(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Incidence-rate ratios ``exp(b)`` of the mean equation.

        Standard errors by the delta method, intervals as ``exp`` of those
        of ``b`` (Stata's ``irr`` option).
        """
        a = self.alpha if alpha is None else float(alpha)
        z = float(stats.norm.ppf(1 - a / 2))
        k = len(self.model_info["mean_terms"])
        b, se = self.params.iloc[:k], self.std_errors.iloc[:k]
        r = np.exp(b)
        return pd.DataFrame(
            {
                "irr": r,
                "std_error": r * se,
                "z": b / se,
                "p_value": 2 * stats.norm.sf(np.abs(b / se)),
                "ci_low": np.exp(b - z * se),
                "ci_high": np.exp(b + z * se),
            }
        )


def refuse_count(who: str, message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"{who}: {message}", recovery_hint=hint)


def _ancillary_table(
    ob: Observation,
    theta: np.ndarray,
    V: np.ndarray,
    pos: List[np.ndarray],
    alpha: float,
) -> Optional[pd.DataFrame]:
    """Ancillary parameters on their natural scale (delta method; interval
    transformed from the estimation scale)."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    rows = {}
    for name, (a, f, df) in ob.dist.natural.items():
        p = pos[1 + a]
        if p.size != 1:
            return None
        t, se = float(theta[p[0]]), float(np.sqrt(V[p[0], p[0]]))
        with np.errstate(all="ignore"):
            rows[name] = {
                "estimate": float(f(t)),
                "std_error": float(abs(df(t)) * se),
                "ci_low": float(f(t - z * se)),
                "ci_high": float(f(t + z * se)),
            }
    if not rows:
        return None
    return pd.DataFrame(rows).T


def nested_power_tests(
    s: CountSample, ob: Observation, ll: float, maxiter: int, who: str
) -> Dict[str, Any]:
    """LR tests of ``P = 1`` (NB1) and ``P = 2`` (NB2) in the NB-P model."""
    import warnings
    from dataclasses import replace

    from ._count_pmf import DISTS

    out = {}
    for label, name in (("P=1", "nb1"), ("P=2", "nb2")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sub = fit_count(replace(ob, dist=DISTS[name]), s, maxiter=maxiter, who=who)
        c = max(2.0 * (ll - sub.fit.ll), 0.0)
        out[label] = {"chi2": c, "df": 1, "p_value": float(stats.chi2.sf(c, 1))}
    return out


def assemble_count_result(
    who: str,
    ob: Observation,
    s: CountSample,
    res: CountFit,
    V: np.ndarray,
    n_obs: int,
    info: Dict[str, Any],
    alpha: float,
) -> CountRegResults:
    """The result object of a finished fit."""
    theta, ll = res.fit.theta, res.fit.ll
    k_par = len(theta)
    etas = [D @ theta[p] for (D, p) in zip(_designs(ob, s, res), res.positions)]
    fitted = np.asarray(
        ob.statistic("n", 0, 0.0, [etas[0] + s.offset] + etas[1:]), dtype=float
    )
    aic, bic = -2 * ll + 2 * k_par, -2 * ll + np.log(n_obs) * k_par
    table = _ancillary_table(ob, theta, V, res.positions, alpha)
    model_info: Dict[str, Any] = {
        "family": ob.dist.label,
        "link": "log",
        "method": "Maximum likelihood",
        "dist": ob.dist.name,
        "mean_terms": list(s.eqs["mean"][1]),
        "ancillary_names": list(ob.dist.anc),
        "ancillary": table,
        "converged": bool(res.fit.converged),
        "n_iter": res.fit.n_iter,
        "dispersion_at_boundary": res.at_boundary,
        "ll": ll,
        **res.tests,
        "aic": aic,
        "bic": bic,
        "omitted": s.omitted,
        "alpha": alpha,
        **info,
    }
    if res.at_boundary:
        model_info["se_unavailable"] = {
            ob.dist.anc[0]: "The dispersion is at its boundary; use dist='poisson'."
        }
    diagnostics: Dict[str, Any] = {
        "Log-Likelihood": ll,
        "Log-Lik (null)": res.tests["ll_null"],
        "LR chi2": res.tests["lr_chi2"],
        "Prob > chi2": res.tests["lr_pvalue"],
        "Pseudo R2": res.tests["pseudo_r2"],
        "AIC": aic,
        "BIC": bic,
    }
    if table is not None:
        for name, row in table.iterrows():
            diagnostics[str(name)] = float(row["estimate"])
    if res.lr_poisson is not None:
        model_info["lr_poisson"] = res.lr_poisson
        diagnostics["LR test vs Poisson (chi2)"] = res.lr_poisson["chi2"]
        diagnostics["LR test vs Poisson (p)"] = res.lr_poisson["p_value"]
    names = res.names
    out = CountRegResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se_from_vcov(V), index=names),
        model_info=model_info,
        data_info={
            "nobs": n_obs,
            "df_model": len(s.eqs["mean"][1]) - 1,
            "df_resid": n_obs - k_par,
            "dependent_var": s.dep_var,
            "fitted_values": fitted,
            "residuals": s.y - fitted,
            "y": s.y,
            "X": s.eqs["mean"][0],
            "var_cov": V,
            "var_names": list(names),
            "n_params": k_par,
            "inference": "z",
            "llobs": res.fit.llobs,
            "sample_index": s.index,
        },
        diagnostics=diagnostics,
    )
    out._count = ob
    out._fitted_indices = etas + [s.offset]
    out._count_terms = {  # type: ignore[attr-defined]
        "eqs": {e: list(c) for e, (_, c) in s.eqs.items()},
        "written": s.terms,
        "positions": res.positions,
        "index_names": res.index_names,
    }

    def adapter(predict: Optional[str] = None) -> Any:
        from ..postestimation._ldv_count_reg import CountRegModel

        return CountRegModel(out)

    out._margins_adapter = adapter
    return out


def _designs(ob: Observation, s: CountSample, res: CountFit) -> List[np.ndarray]:
    one = np.ones((s.y.size, 1))
    return [s.eqs[e][0] if e in s.eqs else one for e in res.index_names]
