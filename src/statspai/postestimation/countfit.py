"""Compare count models fitted to the same data (SPost ``countfit``).

``sp.countfit`` fits the Poisson, negative binomial, zero-inflated Poisson
and zero-inflated negative binomial regressions of one outcome on one set
of regressors and puts side by side what Long and Freese use to choose
among them: the coefficients, the observed share of each count against the
model's average predicted probability, and AIC, BIC and likelihood-ratio
comparisons.
"""

from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._table_exports import TableExports, with_interval

__all__ = ["countfit", "CountFitResult"]

_LABELS = {
    "poisson": "PRM",
    "nbreg": "NBRM",
    "zip": "ZIP",
    "zinb": "ZINB",
}
#: restricted model, model with a free dispersion
_LR_PAIRS = (("poisson", "nbreg"), ("zip", "zinb"))
#: model, its zero-inflated counterpart
_VUONG_PAIRS = (("poisson", "zip"), ("nbreg", "zinb"))


class CountFitResult(TableExports):
    """Result of :func:`countfit`.

    Attributes
    ----------
    models : dict
        The fitted results, by name ('poisson', 'nbreg', 'zip', 'zinb').
    estimates : pd.DataFrame
        Coefficients of all models in long form.
    probabilities : pd.DataFrame
        Per model and count: ``observed`` share, average ``predicted``
        probability, their ``difference`` (observed minus predicted) and
        the ``pearson`` contribution ``N * difference^2 / predicted``.
    differences : pd.DataFrame
        Per model: the largest difference, the count it occurs at and the
        mean absolute difference.
    fit : pd.DataFrame
        Log-likelihood, number of parameters, AIC and BIC per model.
    tests : pd.DataFrame
        Pairwise comparisons: differences in BIC and AIC, the
        likelihood-ratio tests of no overdispersion and, if asked for,
        Vuong statistics.
    nobs : int
        Observations used by every model.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=600)})
    >>> d["y"] = rng.poisson(np.exp(0.5 + 0.4 * d.x) * rng.gamma(1.5, 1 / 1.5, 600))
    >>> out = sp.countfit("y ~ x", data=d, models=["poisson", "nbreg"])
    >>> out.fit["bic"].idxmin()
    'nbreg'
    """

    method = "Comparison of count models (countfit)"
    _citation_keys = ("long2014regression",)

    def _tables(self) -> Dict[str, pd.DataFrame]:
        return {
            "fit": self.fit.reset_index(),
            "tests": self.tests,
            "estimates": self.estimates,
            "probabilities": self.probabilities,
            "differences": self.differences.reset_index(),
        }

    def to_dict(self, *, detail: str = "standard", detail_head: int = 5) -> Any:
        """JSON-safe dict; see ``ResultProtocolMixin.to_dict``."""
        out = super().to_dict(detail=detail, detail_head=detail_head)
        for name in ("fit", "differences"):  # the model is their index
            if name in out:
                for row, model in zip(out[name], self.fit.index):
                    row["model"] = str(model)
        return out

    def __init__(
        self,
        models: Dict[str, Any],
        estimates: pd.DataFrame,
        probabilities: pd.DataFrame,
        fit: pd.DataFrame,
        tests: pd.DataFrame,
        nobs: int,
        outcome: str,
    ) -> None:
        self.models = models
        self.estimates = estimates
        self.probabilities = probabilities
        self.fit = fit
        self.tests = tests
        self.nobs = nobs
        self.outcome = outcome
        rows = []
        for name, block in probabilities.groupby("model", sort=False):
            diff = block["difference"].to_numpy()
            at = int(np.argmax(np.abs(diff)))
            rows.append(
                {
                    "model": name,
                    "max_difference": float(diff[at]),
                    "at_count": int(block["count"].iloc[at]),
                    "mean_abs_difference": float(np.mean(np.abs(diff))),
                    "pearson": float(block["pearson"].sum()),
                }
            )
        self.differences = pd.DataFrame(rows).set_index("model")

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Coefficients of all models, one row per model and term.

        ``conf_level`` adds (or resets) ``conf_low`` and ``conf_high`` of the
        coefficient.
        """
        return with_interval(self.estimates, "coefficient", conf_level, float("inf"))

    def summary(self) -> str:
        wide = self.estimates.pivot_table(
            index=["equation", "term"], columns="model", values="exp_b", sort=False
        )
        prob = self.probabilities.pivot(
            index="count", columns="model", values="predicted"
        )[list(self.models)]
        shares = self.probabilities.groupby("count")["observed"].first()
        prob.insert(0, "observed", shares)
        num = {"float_format": lambda v: f"{v:.3f}", "na_rep": ""}
        blocks = [
            f"Count models of {self.outcome} (N={self.nobs})",
            "exp(b); the alpha row is the dispersion itself",
            wide.to_string(**num),
            "Observed shares and average predicted probabilities",
            prob.to_string(**num),
            "Observed minus predicted",
            self.differences.to_string(**num),
            "Fit",
            self.fit.to_string(**num),
            "Comparisons (a positive difference favours the second model)",
            self.tests.to_string(index=False, **num),
        ]
        return "\n\n".join(blocks)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        return str(self.fit.to_html())

    def plot(self, ax: Any = None) -> Any:
        """Observed minus predicted probability of each count, by model."""
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.subplots(figsize=(7, 4.5))[1]
        for name, block in self.probabilities.groupby("model", sort=False):
            ax.plot(
                block["count"],
                block["difference"],
                marker="o",
                label=_LABELS.get(str(name), str(name)),
            )
        ax.axhline(0.0, color="0.5", linewidth=0.8)
        ax.set_xlabel("Count")
        ax.set_ylabel("Observed minus predicted")
        ax.legend(frameon=False)
        return ax


@contextmanager
def _quiet_boundary() -> Iterator[None]:
    """Mute the margins' note on an ``alpha`` at zero.

    It is about the margins' standard errors, which are not used here; the
    fit itself has already warned.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"margins: ln\(alpha\)")
        yield


def _common_sample(
    data: pd.DataFrame, y: str, parts: Sequence[str]
) -> Tuple[pd.DataFrame, int]:
    """Rows complete on every column a model uses, so all fits share them."""
    text = " ".join(parts)
    used = [
        c
        for c in data.columns
        if c == y
        or re.search(rf"(?<![\w.]){re.escape(str(c))}(?!\w)", text) is not None
    ]
    keep = data[used].notna().all(axis=1)
    return data.loc[keep], int((~keep).sum())


def _fit_one(name: str, formula: str, data: pd.DataFrame, inflate: Any) -> Any:
    from ..regression.count import nbreg, poisson
    from ..regression.zeroinflated import zinb, zip_model

    if name == "poisson":
        return poisson(formula, data=data)
    if name == "nbreg":
        return nbreg(formula, data=data)
    fit = zip_model if name == "zip" else zinb
    return fit(formula, data=data, inflate=inflate)


def _mean_probabilities(result: Any, data: pd.DataFrame, top: int) -> np.ndarray:
    """Average ``Pr(y = k)``, ``k = 0..top``, over the estimation sample."""
    from ._ldv_count import count_model
    from ._ldv_margins import _Context
    from ._ldv_models import ldv_model

    model: Any = ldv_model(result) or count_model(result, "pr(0)")
    ctx = _Context(model, data, None, None, "pr(0)", None)
    Xs = ctx.build(ctx.frame)
    out = np.empty(top + 1)
    for k in range(top + 1):
        ctx.opt = ctx.model.parse(f"pr({k})")
        out[k] = float(ctx.mean(ctx.prediction(ctx.model.theta, Xs))[0])
    return out


def _estimates(name: str, result: Any) -> pd.DataFrame:
    """Long coefficient table; ``lnalpha`` gets an ``alpha`` equation."""
    from ._listcoef_equations import read_model

    model, _ = read_model(result)
    from .listcoef import _wald

    rows = []
    for eq in model.equations:
        se = np.sqrt(np.clip(np.diag(eq.vcov), 0.0, None))
        block = pd.DataFrame({"term": eq.terms, **_wald(eq.coef, se, np.inf)})
        block.insert(0, "equation", eq.name or "count")
        block["exp_b"] = np.exp(eq.coef)
        rows.append(block)
    if model.ancillary:
        rows.append(
            pd.DataFrame(
                {
                    "equation": ["lnalpha"],
                    "term": ["alpha"],
                    "coefficient": [model.ancillary["lnalpha"]],
                    "exp_b": [model.ancillary["alpha"]],
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "model", name)
    return out


def _evidence(difference: float) -> str:
    """Raftery's (1995) grades of a difference in BIC."""
    d = abs(difference)
    for bound, label in ((2.0, "weak"), (6.0, "positive"), (10.0, "strong")):
        if d <= bound:
            return label
    return "very strong"


def _tests(models: Dict[str, Any], fit: pd.DataFrame, vuong: bool) -> pd.DataFrame:
    from .._deferred import stats

    names = list(models)
    rows: List[Dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for crit in ("bic", "aic"):
                diff = float(fit.loc[a, crit] - fit.loc[b, crit])
                rows.append(
                    {
                        "model": a,
                        "versus": b,
                        "criterion": crit.upper(),
                        "statistic": diff,
                        "p_value": np.nan,
                        "prefer": b if diff > 0 else a,
                        "evidence": _evidence(diff) if crit == "bic" else "",
                    }
                )
            if (a, b) in _LR_PAIRS:
                lr = max(2.0 * float(fit.loc[b, "ll"] - fit.loc[a, "ll"]), 0.0)
                # alpha = 0 is on the boundary: half chi2(0), half chi2(1)
                p = 0.5 * float(stats.chi2.sf(lr, 1)) if lr > 0 else 1.0
                rows.append(
                    {
                        "model": a,
                        "versus": b,
                        "criterion": "LR",
                        "statistic": lr,
                        "p_value": p,
                        "prefer": b if p < 0.05 else a,
                        "evidence": "",
                    }
                )
            if vuong and (a, b) in _VUONG_PAIRS:
                from ..diagnostics.vuong import vuong as _vuong

                z = float(_vuong(models[b], models[a])["statistic"])
                rows.append(
                    {
                        "model": a,
                        "versus": b,
                        "criterion": "Vuong",
                        "statistic": z,
                        "p_value": float(stats.norm.sf(abs(z))),
                        "prefer": b if z > 0 else a,
                        "evidence": "",
                    }
                )
    cols = [
        "model",
        "versus",
        "criterion",
        "statistic",
        "p_value",
        "prefer",
        "evidence",
    ]
    return pd.DataFrame(rows, columns=cols)


def countfit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    inflate: Optional[List[str]] = None,
    *,
    models: Optional[Sequence[str]] = None,
    max_count: int = 9,
    vuong: bool = False,
) -> CountFitResult:
    """Fit and compare the Poisson, NB, ZIP and ZINB regressions.

    The counterpart of ``countfit`` in Long and Freese's SPost for Stata.
    All models are fitted by maximum likelihood on the same rows: those
    complete on the outcome and on the regressors of both equations.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"``: the outcome and the regressors of the count
        equation. Alternatively pass ``y`` and ``x``.
    data : pd.DataFrame
        The data.
    y : str, optional
        Outcome column, when ``formula`` is not used.
    x : list of str, optional
        Regressors of the count equation, when ``formula`` is not used.
    inflate : list of str, optional
        Regressors of the zero-inflation equation. Default: those of the
        count equation.
    models : list of {'poisson', 'nbreg', 'zip', 'zinb'}, optional
        Models to fit (default: all four).
    max_count : int, default 9
        Observed shares and predicted probabilities are compared for the
        counts ``0, ..., max_count``.
    vuong : bool, default False
        Add the Vuong statistics of each zero-inflated model against its
        plain counterpart (positive: the zero-inflated model fits closer;
        one-sided p-values, as in Stata). The plain model is the
        zero-inflated one at the boundary of its parameter space, so the
        statistic is not standard normal and this is not a test for zero
        inflation.

    Returns
    -------
    CountFitResult
        ``.estimates``, ``.probabilities``, ``.differences``, ``.fit``,
        ``.tests``, ``.models``, ``.summary()`` and ``.plot()``.

    Raises
    ------
    MethodIncompatibility
        Unknown model name, or a negative ``max_count``.
    DataInsufficient
        No complete row.

    Notes
    -----
    The likelihood-ratio tests of ``alpha = 0`` (Poisson against negative
    binomial, ZIP against ZINB) use the mixture ``chibar2(01)``, half the
    chi-squared(1) tail, because the null is on the boundary. The evidence
    attached to a BIC difference follows Raftery: up to 2 weak, 2 to 6
    positive, 6 to 10 strong, above 10 very strong. ``prefer`` names the
    model with the smaller criterion, the less restricted model when a
    likelihood-ratio test rejects at 5%, and the model a Vuong statistic
    points to whatever its p-value.

    References
    ----------
    [@long2014regression]; [@raftery1995bayesian]; [@vuong1989likelihood];
    [@wilson2015misuse].

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 800
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> zero = rng.uniform(size=n) < 1 / (1 + np.exp(0.5 - d.z))
    >>> d["y"] = np.where(zero, 0, rng.poisson(np.exp(0.7 + 0.4 * d.x)))
    >>> out = sp.countfit("y ~ x", data=d, inflate=["z"])
    >>> out.fit["bic"].idxmin()
    'zip'
    """
    if data is None:
        raise MethodIncompatibility(
            "countfit: data= is required.", recovery_hint="Pass a DataFrame."
        )
    names = list(_LABELS) if models is None else [str(m).lower() for m in models]
    unknown = [m for m in names if m not in _LABELS]
    if unknown or not names or len(set(names)) != len(names):
        raise MethodIncompatibility(
            f"countfit: models= must list distinct names among {list(_LABELS)}, "
            f"got {models!r}.",
            recovery_hint="Drop models= to fit all four.",
        )
    if int(max_count) != max_count or max_count < 0:
        raise MethodIncompatibility(
            f"countfit: max_count must be a non-negative integer, got {max_count!r}.",
            recovery_hint="max_count=9 compares the counts 0 to 9.",
        )
    if formula is None:
        if y is None or not x:
            raise MethodIncompatibility(
                "countfit: give a formula, or y= and x=.",
                recovery_hint='sp.countfit("y ~ x1 + x2", data=df).',
            )
        formula = f"{y} ~ {' + '.join(x)}"
    outcome = formula.split("~", 1)[0].strip()
    top = int(max_count)
    sample, _ = _common_sample(data, outcome, [formula, *(inflate or [])])
    if sample.empty:
        raise DataInsufficient(
            "countfit: no row is complete on the outcome and the regressors.",
            recovery_hint="Check the columns for missing values.",
        )

    fitted = {m: _fit_one(m, formula, sample, inflate) for m in names}
    counts = np.asarray(sample[outcome], dtype=float)
    n = counts.size
    observed = np.array([float(np.mean(counts == k)) for k in range(top + 1)])
    parts, fit_rows = [], []
    for m, res in fitted.items():
        with _quiet_boundary():
            predicted = _mean_probabilities(res, sample, top)
        diff = observed - predicted
        with np.errstate(divide="ignore", invalid="ignore"):
            pearson = np.where(predicted > 0, n * diff**2 / predicted, np.nan)
        parts.append(
            pd.DataFrame(
                {
                    "model": m,
                    "count": np.arange(top + 1),
                    "observed": observed,
                    "predicted": predicted,
                    "difference": diff,
                    "pearson": pearson,
                }
            )
        )
        ll = float(res.model_info["ll"])
        k = len(res.params) + (1 if m == "nbreg" else 0)
        fit_rows.append(
            {
                "model": m,
                "ll": ll,
                "n_params": k,
                "aic": -2.0 * ll + 2.0 * k,
                "bic": -2.0 * ll + k * np.log(n),
            }
        )
    fit = pd.DataFrame(fit_rows).set_index("model")
    with _quiet_boundary():
        estimates = [_estimates(m, r) for m, r in fitted.items()]
    return CountFitResult(
        fitted,
        pd.concat(estimates, ignore_index=True),
        pd.concat(parts, ignore_index=True),
        fit,
        _tests(fitted, fit, vuong),
        n,
        outcome,
    )
