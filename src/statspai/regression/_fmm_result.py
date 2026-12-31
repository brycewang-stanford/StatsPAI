"""Result object of ``sp.fmm``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin

_PREDICT_TYPES = ("mu", "marginal", "classpr", "classposteriorpr")


@dataclass
class FMMResult(ResultProtocolMixin):
    """Output of :func:`statspai.fmm` (finite mixture of regressions).

    Attributes
    ----------
    params, std_errors : pd.Series
        Every free parameter, named as Stata's ``e(b)`` names them, with the
        intercept written ``_cons``: ``"2.Class:z"`` (class membership,
        class 1 is the base unless ``lcbase`` says otherwise),
        ``"y:2.Class#x1"`` (outcome equation of class 2; ``"[b]x1"`` is the
        equation of category ``b`` of a multinomial logit),
        ``"/var(e.y)#2.Class"`` (Gaussian or tobit error variance) and the
        other ancillary parameters on Stata's scale, e.g.
        ``"/lnalpha#2.Class"``, ``"/logs#2.Class"``, ``"/cut1#2.Class"``.
        With several responses each has its own equation (``"y1:2.Class#x"``)
        and ancillary parameters (``"/y1:lnalpha#2.Class"``).
    vcov : pd.DataFrame
        Covariance of ``params`` (OIM, robust or cluster).
    class_probs : pd.DataFrame
        Marginal class probabilities (Stata ``estat lcprob``): the sample
        average of each observation's prior class probability, with
        delta-method standard errors and a logit-scale interval.
    class_means : pd.DataFrame
        Class-specific marginal means of the outcome (``estat lcmean``).
    posterior : pd.DataFrame
        Posterior class probabilities of each estimation-sample row
        (``predict, classposteriorpr``), indexed like ``data``.
    prior : pd.DataFrame
        Prior class probabilities ``pi_k(z_i)`` (``predict, classpr``).
    fitted : pd.DataFrame
        Class-specific predicted means (``predict, mu``); for an ordered or
        multinomial outcome, the outcome probabilities in each class, with
        ``(class, outcome)`` columns.
    loglik, aic, bic : float
        Log-likelihood at the maximum; AIC and BIC with ``N`` the number of
        observations (the sum of frequency weights), as ``estat ic``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=500)
    >>> c = rng.uniform(size=500) < 0.5
    >>> y = np.where(c, 5 + x, -x) + 0.5 * rng.normal(size=500)
    >>> res = sp.fmm("y ~ x", pd.DataFrame({"y": y, "x": x}), k=2, seed=0)
    >>> type(res).__name__
    'FMMResult'
    >>> list(res.coef_table(1).index)
    ['_cons', 'x', 'var(e.y)']
    >>> res.posterior.shape
    (500, 2)
    """

    formula: str
    depvar: str
    family: str
    k: int
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    class_probs: pd.DataFrame
    class_means: pd.DataFrame
    class_tables: Dict[int, pd.DataFrame]
    membership_table: pd.DataFrame
    posterior: pd.DataFrame
    prior: pd.DataFrame
    fitted: pd.DataFrame
    loglik: float
    aic: float
    bic: float
    n_obs: int
    n_ic: float
    df_model: int
    vce: str
    converged: bool
    iterations: int
    alpha: float
    class_order: str
    start_logliks: List[float]
    model_info: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    _predictor: Any = field(default=None, repr=False)
    _margins: Any = field(default=None, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "mclachlan2000finite",
        "dempster1977maximum",
    )

    # ------------------------------------------------------------------
    @property
    def method(self) -> str:
        return f"Finite mixture model ({self.k} classes, {self.family})"

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = self.params / self.std_errors
        p = 2.0 * stats.norm.sf(np.abs(z))
        out = pd.Series(p, index=self.params.index)
        out[self._is_variance()] = np.nan
        return out

    def _is_variance(self) -> np.ndarray:
        """Ancillary parameters: no test against zero, as Stata prints them."""
        return np.array([n.startswith("/") for n in self.params.index])

    # ------------------------------------------------------------------
    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter: ``equation`` (``class`` / ``outcome`` /
        ``variance`` / ``ancillary``), ``class``, ``term``, estimate, standard
        error, z, p-value and interval. Variance intervals are on the log
        scale; variances and ancillary parameters carry no test, as Stata
        prints them."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        crit = float(stats.norm.ppf(0.5 + level / 2.0))
        rows = []
        for name in self.params.index:
            b = float(self.params[name])
            s = float(self.std_errors[name])
            eq, cls, term = _split_name(name)
            if eq == "outcome" and ", " in self.depvar:
                term = f"{name.split(':', 1)[0]}:{term}"
            if eq == "variance":
                half = crit * s / b if b > 0 else np.nan
                lo, hi = b * np.exp(-half), b * np.exp(half)
                z = p = np.nan
            elif eq == "ancillary":
                lo, hi = b - crit * s, b + crit * s
                z = p = np.nan
            else:
                lo, hi = b - crit * s, b + crit * s
                z = b / s if s > 0 else np.nan
                p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
            rows.append(
                {
                    "equation": eq,
                    "class": cls,
                    "term": term,
                    "estimate": b,
                    "std_error": s,
                    "statistic": z,
                    "p_value": p,
                    "conf_low": lo,
                    "conf_high": hi,
                }
            )
        return pd.DataFrame(rows)

    def coef_table(self, cls: int) -> pd.DataFrame:
        """Outcome equation (and variance) of class ``cls`` (1-based)."""
        if cls not in self.class_tables:
            raise KeyError(
                f"class must be one of {sorted(self.class_tables)}; got {cls!r}"
            )
        return self.class_tables[cls].copy()

    @accepts_frames
    def predict(
        self,
        newdata: Optional[pd.DataFrame] = None,
        type: str = "mu",
        cls: Optional[int] = None,
    ) -> Union[pd.DataFrame, pd.Series]:
        """Predictions, as Stata's ``predict`` after ``fmm``.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            Rows to predict for; the estimation sample when omitted. It
            needs the outcome column only for ``type='classposteriorpr'``.
        type : {"mu", "marginal", "classpr", "classposteriorpr"}
            ``"mu"``: class-specific means, one column per class.
            ``"marginal"``: the mixture mean ``sum_k pi_k mu_k``.
            ``"classpr"``: prior class probabilities. ``"classposteriorpr"``:
            posterior class probabilities given the observed outcome.
            For an ordered or multinomial outcome a "mean" is the
            probability of each category.
        cls : int, optional
            Return one class only (Stata ``predict, class(#)``): a Series,
            or one column per category for a categorical outcome. Not with
            ``type="marginal"``.
        """
        key = str(type).lower()
        if key not in _PREDICT_TYPES:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"fmm.predict: type must be one of {list(_PREDICT_TYPES)}; "
                f"got {type!r}.",
                recovery_hint="Use type='mu', 'marginal', 'classpr' or "
                "'classposteriorpr'.",
            )
        if cls is not None and (key == "marginal" or cls not in self.class_tables):
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"fmm.predict: cls={cls!r} is not a class of type={key!r}.",
                recovery_hint=f"Use a class of {sorted(self.class_tables)} with "
                "type='mu', 'classpr' or 'classposteriorpr'.",
            )
        if newdata is not None:
            out = self._predictor(newdata, key)
        elif key == "marginal":
            from ._fmm_inference import mixture_frame, mixture_mean

            mu = self.fitted.to_numpy()
            if self.fitted.columns.nlevels == 2:
                mu = mu.reshape(len(mu), self.k, -1)
            out = mixture_frame(
                self._margins.model,
                mixture_mean(self.prior.to_numpy(), mu),
                self.fitted.index,
            )
        else:
            out = {
                "mu": self.fitted,
                "classpr": self.prior,
                "classposteriorpr": self.posterior,
            }[key].copy()
        return out if cls is None else out[f"{int(cls)}.Class"]

    def margins(
        self,
        dydx: Optional[Union[str, Sequence[str]]] = None,
        *,
        at: Optional[Dict[str, Any]] = None,
        predict: str = "marginal",
        cls: Optional[int] = None,
        outcome: Any = None,
        atmeans: bool = False,
        alpha: Optional[float] = None,
    ) -> pd.DataFrame:
        """Predictive margins and marginal effects (Stata ``margins`` after
        ``fmm``), with delta-method standard errors.

        Parameters
        ----------
        dydx : str or list of str, optional
            Covariates whose average marginal effect is wanted, ``"*"`` for
            all: the derivative for a numeric covariate, the discrete change
            from the first level for a factor (``C(x)`` in the formula).
            Omitted, the average prediction itself is returned.
        at : dict, optional
            Covariate values, e.g. ``{"x": [0, 1]}``; one row per
            combination.
        predict : {"marginal", "mu", "classpr"}, default "marginal"
            ``"marginal"``: the mixture mean (Stata's default, ``predict(mu)``);
            ``"mu"``: the mean in each class (``predict(mu class(#))``);
            ``"classpr"``: the class probabilities.
        cls : int, optional
            Keep one class only; implies ``predict="mu"`` unless
            ``"classpr"`` is asked for.
        outcome : optional
            Keep one category of an ordered or multinomial outcome.
        atmeans : bool, default False
            Evaluate at the sample means of the covariates instead of
            averaging over the sample.
        alpha : float, optional
            Level of the intervals; the one of the fit when omitted.

        Returns
        -------
        pd.DataFrame
            One row per effect, with ``estimate``, ``std_error``,
            ``statistic``, ``p_value``, ``conf_low`` and ``conf_high``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=500)
        >>> y = np.where(rng.uniform(size=500) < 0.5, 5 + x, -x)
        >>> df = pd.DataFrame({"y": y + 0.5 * rng.normal(size=500), "x": x})
        >>> res = sp.fmm("y ~ x", df, k=2, seed=0)
        >>> res.margins(dydx="x", predict="mu")["estimate"].round(0).tolist()
        [-1.0, 1.0]
        """
        return self._margins.table(
            dydx, at, str(predict).lower(), cls, outcome, bool(atmeans), alpha
        )

    # ------------------------------------------------------------------
    def summary(self) -> str:
        rule = "-" * 78
        pct = f"{100 * (1 - self.alpha):g}"
        se_label = {"oim": "OIM", "robust": "Robust", "cluster": "Robust"}[self.vce]
        head = [
            f"Finite mixture model ({self.family})",
            "=" * 78,
            f"  Classes: {self.k}{'':<16}Number of obs = {self.n_obs}",
            f"  Log likelihood = {self.loglik:.4f}{'':<6}AIC = {self.aic:.3f}"
            f"   BIC = {self.bic:.3f}",
            f"  Std. err.: {se_label}"
            + (
                f" (adjusted for {self.model_info.get('n_clusters')} clusters)"
                if self.vce == "cluster"
                else ""
            ),
            f"  Classes ordered by {self._order_text()}",
        ]

        def block(title: str, table: pd.DataFrame) -> List[str]:
            t = table.copy()
            fmt = t.to_string(float_format=lambda v: f"{v: .6g}")
            return [rule, f"  {title}", rule, fmt]

        lines = list(head)
        if not self.membership_table.empty:
            lines += block(
                "Class membership (multinomial logit, class "
                f"{self.model_info.get('lcbase', 1)} = base)",
                self.membership_table,
            )
        for cls, table in self.class_tables.items():
            lines += block(f"Class {cls}: {self.depvar} ({self.family})", table)
        lines += block(
            f"Marginal class probabilities (delta method, {pct}% CI on logit scale)",
            self.class_probs,
        )
        lines += block("Class-specific marginal means", self.class_means)
        lines.append(rule)
        return "\n".join(lines)

    def _order_text(self) -> str:
        if self.class_order == "share":
            return "descending marginal class probability"
        if self.class_order == "none":
            return "the labels of the best start (no reordering)"
        return "ascending class-specific mean of the outcome"

    def __repr__(self) -> str:
        shares = ", ".join(f"{v:.3f}" for v in self.class_probs["estimate"])
        return (
            f"<FMMResult {self.family}, k={self.k}, n={self.n_obs}, "
            f"ll={self.loglik:.4f}, class shares=[{shares}]>"
        )

    def __str__(self) -> str:
        return self.summary()


def _split_name(name: str) -> Tuple[str, Optional[int], str]:
    """``(equation, class, term)`` from a parameter name."""
    if name.startswith("/var("):
        cls = int(name.split("#")[1].split(".")[0])
        return "variance", cls, name.split("#")[0].lstrip("/")
    if name.startswith("/"):
        aux, rest = name[1:].split("#", 1)
        return "ancillary", int(rest.split(".")[0]), aux
    head, term = name.split(":", 1)
    if head.endswith(".Class"):
        return "class", int(head.split(".")[0]), term
    cls_str, term = term.split("#", 1)
    return "outcome", int(cls_str.split(".")[0]), term
