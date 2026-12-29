"""
Options of ``sp.bayes_regress`` beyond the normal prior and independent,
equal-variance errors: which model class they need and how they are read.

``ExtOptions`` holds the arguments, checks which models they apply to
before the data are touched, and builds the model. A call that uses none
of them never reaches this module's samplers, so its seeded draws are the
same as before the options existed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from . import _approx as A
from . import _models as M
from ._coef_prior import CoefPrior
from ._composite import GAUSSIAN, CompositeModel
from ._core import design_for
from ._error_blocks import ARMABlock, DofBlock, VarianceBlock, check_order
from ._models_ext import (
    AdjacentModel,
    LogitExt,
    MultinomialExt,
    NegBinExt,
    OrderedExt,
    PoissonExt,
)
from ._priors import Prior

#: models sampled by the composable Gibbs sampler when an option is used
COMPOSITE = ("normal", "t", "skewnormal", "probit", "tobit", "quantile")


def intercept_first(X: np.ndarray, xnames: List[str]) -> Tuple[np.ndarray, List[str]]:
    """The design of an ordered model with its intercept in column 0."""
    if "Intercept" not in xnames:
        raise MethodIncompatibility(
            "An ordered model needs the default intercept term in the "
            "formula (it is absorbed into the cutpoints).",
            recovery_hint="Write 'y ~ x', without '- 1'.",
        )
    order = [xnames.index("Intercept")] + [
        i for i, c in enumerate(xnames) if c != "Intercept"
    ]
    if order != list(range(len(xnames))):
        X = X[:, order]
        xnames = [xnames[i] for i in order]
    return X, xnames


#: default prior of the degrees of freedom of Student-t errors
DOF_PRIOR = "exponential(mean=25)"


def _refuse(text: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"sp.bayes_regress: {text}", recovery_hint=hint)


@dataclass
class ExtOptions:
    """The extension arguments of one call."""

    model: str
    coef_prior: Any = None
    constraints: Any = None
    weights: Any = None
    variance: Optional[str] = None
    variance_link: str = "exp"
    variance_prior: Any = None
    ar: int = 0
    ma: int = 0
    arma_prior: Any = None
    ar_start: str = "stationary"
    time: Optional[str] = None
    dof: Any = 5.0
    dof_prior: Any = None
    cut_prior: Any = None
    subsample: Optional[int] = None
    inference: str = "mcmc"
    # filled by ``prepare``
    w: Optional[np.ndarray] = None
    Z: Optional[np.ndarray] = None
    znames: Tuple[str, ...] = ()
    zinfo: Any = None

    def __post_init__(self) -> None:
        self.ar, self.ma = check_order(self.ar, "ar"), check_order(self.ma, "ma")
        self.dof_estimated = self.dof_prior is not None
        if isinstance(self.dof, str):
            if self.dof.strip().lower() not in ("estimate", "estimated"):
                raise _refuse(
                    f"dof must be a number or 'estimate'; got {self.dof!r}.",
                    "dof='estimate' samples the degrees of freedom.",
                )
            self.dof_estimated = True
        m = self.model

        def only(cond: Any, arg: str, models: Sequence[str]) -> None:
            if cond and m not in models:
                raise _refuse(
                    f"{arg} is for model "
                    + " / ".join(repr(v) for v in models)
                    + f"; got model={m!r}.",
                    "Drop the argument or change model=.",
                )

        anything = [v for v in M.MODELS if v != "conjugate"]
        only(self.coef_prior is not None, "coef_prior", anything)
        only(self.constraints is not None, "constraints", anything)
        only(self.weights is not None, "weights", GAUSSIAN)
        only(self.variance is not None, "variance", GAUSSIAN)
        only(self.ar or self.ma, "ar / ma", ("normal",))
        only(self.dof_estimated, "an estimated dof", ("t",))
        only(self.cut_prior is not None, "cut_prior", M.ORDERED)
        if self.ar and self.ma:
            raise _refuse(
                "errors are either AR(p) or MA(q), not both.",
                "Use ar= or ma=; sp.bayes_arima fits ARMA models.",
            )
        if self.variance is None and self.variance_prior is not None:
            raise _refuse("variance_prior needs variance=.", "Pass variance='z'.")
        if not (self.ar or self.ma):
            if self.arma_prior is not None or self.time is not None:
                raise _refuse(
                    "arma_prior and time are for AR or MA errors.", "Pass ar= or ma=."
                )
        if self.variance_link not in ("exp", "square"):
            raise _refuse(
                f"variance_link must be 'exp' or 'square'; got {self.variance_link!r}.",
                "'exp': sigma2 exp(z'g); 'square': sigma2 (1 + z'a)^2.",
            )
        if self.variance is not None and self.variance_link == "square":
            only(True, "variance_link='square'", ("normal", "t"))
        if self.ar_start not in ("stationary", "conditional"):
            raise _refuse(
                f"ar_start must be 'stationary' or 'conditional'; got "
                f"{self.ar_start!r}.",
                "'conditional' conditions on the first ar rows.",
            )
        if self.inference == "subsample":
            if m not in A.SUBSAMPLE_MODELS:
                raise _refuse(
                    "inference='subsample' is for models logit, probit and poisson; "
                    f"got model={m!r}.",
                    "Use inference='mcmc'.",
                )
        elif self.subsample is not None:
            raise _refuse(
                "subsample is for inference='subsample'.",
                "Pass inference='subsample' as well.",
            )
        if self.inference == "vb" and self.used:
            raise _refuse(
                "inference='vb' takes the normal prior and the plain model only.",
                "Drop the extra options, or use inference='mcmc'.",
            )

    @property
    def structured(self) -> bool:
        """Whether the errors depart from iid with one variance."""
        return bool(
            self.weights is not None or self.variance is not None or self.ar or self.ma
        )

    @property
    def used(self) -> bool:
        """Whether the call needs a model of this module."""
        return bool(
            self.coef_prior is not None
            or self.constraints is not None
            or self.structured
            or self.dof_estimated
            or self.cut_prior is not None
            or self.inference == "subsample"
            or self.model in ("skewnormal", "acat")
        )

    # ------------------------------------------------------------------
    def rows(self, data: pd.DataFrame) -> pd.DataFrame:
        """The rows with the weight and time columns present, in time
        order when the errors are autocorrelated."""
        cols = [
            c for c in (self.weights, self.time) if isinstance(c, str) and c is not None
        ]
        for c in cols:
            check_columns(data, {"weights / time": c}, message=f"{c!r} is not in data.")
        if self.weights is not None and not isinstance(self.weights, str):
            arr = np.asarray(self.weights, dtype=float).reshape(-1)
            if arr.size != len(data):
                raise _refuse(
                    f"weights has {arr.size} entries for {len(data)} rows.",
                    "Pass a column name, or one weight per row of data.",
                )
            data = data.assign(_spai_w=arr)
            cols.append("_spai_w")
        if cols:
            full = data[cols].notna().all(axis=1)
            if not full.all():
                shown = ["weights" if c == "_spai_w" else c for c in cols]
                warnings.warn(
                    f"sp.bayes_regress: {int((~full).sum())} of {len(data)} rows "
                    f"have a missing value in {shown} and are dropped.",
                    AssumptionWarning,
                    stacklevel=3,
                )
                data = data.loc[full]
        if self.time is not None:
            if data[self.time].duplicated().any():
                raise _refuse(
                    f"time={self.time!r} has repeated values; AR and MA errors are "
                    "for one time series.",
                    "Use a panel estimator, or one series at a time.",
                )
            data = data.sort_values(self.time)
        return data

    def variance_design(self, lhs: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Read ``variance=``; returns the rows of ``frame`` with complete
        variance regressors."""
        if self.variance is None:
            return frame
        rhs = str(self.variance).strip().lstrip("~")
        _, Z_df = create_design_matrices(f"{lhs} ~ {rhs}", frame)
        cols = [str(c) for c in Z_df.columns]
        keep = [i for i, c in enumerate(cols) if c != "Intercept"]
        if not keep:
            raise _refuse(
                "variance= has no regressor.", "Write the variance regressors, 'z1'."
            )
        Z = np.asarray(Z_df, dtype=float)
        if _matrix_rank(np.column_stack([np.ones(len(Z)), Z[:, keep]])) < (
            1 + len(keep)
        ):
            raise _refuse(
                "the variance regressors are collinear or constant.",
                "Drop the redundant ones; sigma2 is the level of the variance.",
            )
        self.Z = Z[:, keep]
        self.znames = tuple(cols[i] for i in keep)
        self.zinfo = (getattr(Z_df, "design_info", None), tuple(cols), tuple(keep))
        return frame.loc[Z_df.index]

    def finish_rows(self, frame: pd.DataFrame, data: pd.DataFrame) -> None:
        """Weights on the estimation sample; check that a time series has
        no holes."""
        if self.weights is not None:
            col = self.weights if isinstance(self.weights, str) else "_spai_w"
            w = frame[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(w)) or np.any(w <= 0):
                raise _refuse(
                    "weights must be positive.",
                    "They are precisions: Var(e_i) = sigma2 / w_i. Drop rows with "
                    "zero weight.",
                )
            self.w = w
        if self.ar or self.ma:
            hole = False
            if self.time is not None:
                t = frame[self.time]
                if pd.api.types.is_numeric_dtype(t):
                    step = np.diff(t.to_numpy(dtype=float))
                    hole = bool(step.size and step.max() > step.min() * (1 + 1e-9))
            if len(frame) < len(data):
                pos = np.flatnonzero(data.index.isin(frame.index))
                hole = hole or bool(np.any(np.diff(pos) > 1))
            if hole:
                raise DataInsufficient(
                    "sp.bayes_regress: the series has gaps on the estimation sample; "
                    "AR and MA errors need consecutive periods.",
                    recovery_hint="Fill or drop the incomplete stretch so that the "
                    "periods used are consecutive.",
                )

    def aux_for(self, data: Optional[pd.DataFrame]) -> Any:
        """Weights and variance design of new rows; None for the sample."""
        if data is None or not (self.weights is not None or self.variance is not None):
            return None
        w = Z = None
        if isinstance(self.weights, str):
            check_columns(
                data,
                {"weights": self.weights},
                message=f"The new data lack the weights column {self.weights!r}.",
            )
            w = data[self.weights].to_numpy(dtype=float)
        elif self.weights is not None:
            raise _refuse(
                "the weights were passed as an array, so they cannot be rebuilt for "
                "new data.",
                "Fit with weights='<column>'.",
            )
        if self.variance is not None:
            info, cols, keep = self.zinfo
            Z = design_for(info, cols, data)[:, list(keep)]
        return w, Z

    # ------------------------------------------------------------------
    def build(
        self,
        y: np.ndarray,
        X: np.ndarray,
        xnames: List[str],
        prior_mean: Any,
        prior_var: Any,
        *,
        sigma2_prior: Tuple[float, float],
        sigma_rate: Optional[float],
        tune: Optional[float],
        levels: List[Any],
        size_prior: Tuple[float, float],
        cut_prior_var: float,
        trials: Any,
        lower: Optional[float],
        upper: Optional[float],
        quantile: float,
        scale: Optional[float],
        scale_prior: Tuple[float, float],
        prior_info: Dict[str, Any],
        info: Dict[str, Any],
    ) -> Any:
        """The model object; records the prior and the model settings."""
        mdl = self._build(
            y,
            X,
            xnames,
            prior_mean,
            prior_var,
            sigma2_prior,
            sigma_rate,
            tune,
            levels,
            size_prior,
            cut_prior_var,
            trials,
            lower,
            upper,
            quantile,
            scale,
            scale_prior,
            prior_info,
            info,
        )
        # read by the fingerprint that guards continue_from=
        mdl.settings = repr((sorted(prior_info.items(), key=str), info))
        if self.Z is not None:
            mdl.Z_design = self.Z
        return mdl

    def _build(
        self,
        y: np.ndarray,
        X: np.ndarray,
        xnames: List[str],
        prior_mean: Any,
        prior_var: Any,
        sigma2_prior: Tuple[float, float],
        sigma_rate: Optional[float],
        tune: Optional[float],
        levels: List[Any],
        size_prior: Tuple[float, float],
        cut_prior_var: float,
        trials: Any,
        lower: Optional[float],
        upper: Optional[float],
        quantile: float,
        scale: Optional[float],
        scale_prior: Tuple[float, float],
        prior_info: Dict[str, Any],
        info: Dict[str, Any],
    ) -> Any:
        m = self.model
        if m in COMPOSITE and self.inference != "subsample":
            mdl: Any = self._composite(
                y,
                X,
                xnames,
                prior_mean,
                prior_var,
                sigma2_prior,
                sigma_rate,
                lower,
                upper,
                quantile,
                scale,
                scale_prior,
                prior_info,
                info,
            )
            prior_info.update(mdl.prior.describe())
            return mdl
        if m in M.ORDERED:
            slopes = xnames[1:]
            if not slopes:
                raise _refuse("an ordered model needs a regressor.", "Add one.")
            b0, B0, _ = M.normal_prior(len(xnames), prior_mean, prior_var, xnames)
            cp = CoefPrior(
                slopes, b0[1:], B0[1:, 1:], self.coef_prior, self.constraints
            )
            if m == "acat":
                mdl = AdjacentModel(
                    y, X, xnames, b0, B0, tune, levels, cp, self.cut_prior
                )
                cuts = f"N({-b0[0]:g}, {B0[0, 0]:g}) on every cutpoint"
            else:
                mdl = OrderedExt(
                    "logit" if m == "ologit" else "probit",
                    y,
                    X,
                    xnames,
                    b0,
                    B0,
                    tune,
                    cut_prior_var,
                    levels,
                    cp,
                    self.cut_prior,
                )
                cuts = (
                    f"log increments ~ N(0, {cut_prior_var:g}); minus the first "
                    "cutpoint shares the coefficient prior"
                )
            prior_info["cutpoints"] = cuts
            if mdl.cut_prior is not None:
                prior_info["cutpoints"] = mdl.cut_prior.describe()
                prior_info["cut_prior"] = True
            info["levels"] = [str(v) for v in levels]
        else:
            args: Dict[str, Any] = {"tune": tune}
            cls: Any = {
                "logit": LogitExt,
                "poisson": PoissonExt,
                "negbin": NegBinExt,
                "mlogit": MultinomialExt,
            }.get(m)
            if self.inference == "subsample":
                cls = A.SUBSAMPLE_MODELS[m]
            names = xnames
            if m == "logit":
                args["trials"] = trials
            elif m == "negbin":
                args["shape"], args["rate"] = size_prior
                prior_info["size"] = (
                    f"Gamma({size_prior[0]:g}, rate {size_prior[1]:g}) on 1 / alpha"
                )
            elif m == "mlogit":
                args["levels"] = levels
                names = [f"{lv}:{c}" for lv in levels[1:] for c in xnames]
                info["levels"] = [str(v) for v in levels]
                info["base_level"] = str(levels[0])
            elif m == "probit":
                args = {}
            mdl = cls(y, X, xnames, prior_mean, prior_var, **args)
            cp = CoefPrior(
                names, prior_mean, prior_var, self.coef_prior, self.constraints
            )
            mdl.coef_prior = cp
            if self.inference == "subsample":
                mdl.subsample = A.check_subsample(self.subsample, mdl.n)
                info["subsample"] = mdl.subsample
                info["inference"] = "subsample"
            if m in ("logit", "probit") and not cp.proper:
                self._flat_separation(mdl)
        prior_info.update(mdl.coef_prior.describe())
        return mdl

    @staticmethod
    def _flat_separation(mdl: Any) -> None:
        from ..regression.logit_probit import _separating_direction

        y = mdl.y if getattr(mdl, "trials", None) is None else None
        if y is not None and _separating_direction(y, mdl.X):
            raise DataInsufficient(
                "sp.bayes_regress: the regressors separate the binary outcome, so "
                "the posterior under a flat prior does not exist.",
                recovery_hint="Use a proper prior, for instance "
                "coef_prior='cauchy(0, 2.5)'.",
            )

    def _composite(
        self,
        y: np.ndarray,
        X: np.ndarray,
        xnames: List[str],
        prior_mean: Any,
        prior_var: Any,
        sigma2_prior: Tuple[float, float],
        sigma_rate: Optional[float],
        lower: Any,
        upper: Any,
        quantile: float,
        scale: Any,
        scale_prior: Tuple[float, float],
        prior_info: Dict[str, Any],
        info: Dict[str, Any],
    ) -> CompositeModel:
        m = self.model
        b0, B0, _ = M.normal_prior(len(xnames), prior_mean, prior_var, xnames)
        names = list(xnames)
        if m == "skewnormal":
            # the skewness coefficient has the prior width of an intercept
            sd = float(np.std(y, ddof=1))
            var = (2.5 * sd) ** 2 if sigma_rate is not None else float(np.max(B0))
            names = names + ["delta"]
            b0 = np.append(b0, 0.0)
            big = np.zeros((b0.size, b0.size))
            big[:-1, :-1], big[-1, -1] = B0, var
            B0 = big
            prior_info["delta"] = f"normal(0, var={var:.5g})"
        cp = CoefPrior(names, b0, B0, self.coef_prior, self.constraints)
        variance = arma = dof_block = None
        if self.variance is not None:
            assert self.Z is not None
            if self.variance_prior is None:
                # five log points per standard deviation of the regressor
                pv = [
                    Prior.parse(f"normal(0, sd={5.0 / sd:.6g})")
                    for sd in np.std(self.Z, axis=0, ddof=1)
                ]
            else:
                spec = self.variance_prior
                if not isinstance(spec, dict):
                    spec = {nm: spec for nm in self.znames}
                if set(spec) != set(self.znames):
                    raise _refuse(
                        f"variance_prior has the terms {sorted(map(str, spec))}; "
                        f"variance= has {list(self.znames)}.",
                        "Give one prior for all terms, or one for each.",
                    )
                pv = [Prior.parse(spec[nm]) for nm in self.znames]
            variance = VarianceBlock(self.Z, list(self.znames), self.variance_link, pv)
            info["variance_link"] = self.variance_link
            prior_info["variance"] = {nm: p.label for nm, p in zip(variance.names, pv)}
        if self.weights is not None:
            info["weights"] = self.weights if isinstance(self.weights, str) else "array"
        if self.ar or self.ma:
            kind, order = ("ar", self.ar) if self.ar else ("ma", self.ma)
            apr = self.arma_prior
            uniform = apr is None or str(apr).strip().lower() in (
                "uniform",
                "uniform()",
                "flat",
            )
            arma = ARMABlock(
                order, kind, None if uniform else Prior.parse(apr), self.ar_start
            )
            region = "stationary" if kind == "ar" else "invertible"
            prior_info[kind] = (
                f"uniform on the {region} region"
                if uniform
                else f"{apr}, restricted to the {region} region"
            )
            info["errors"] = f"{kind.upper()}({order})"
            if arma.lost:
                info["conditioned_on"] = arma.lost
        if m == "t":
            if self.dof_estimated:
                pr = Prior.parse(self.dof_prior or DOF_PRIOR)
                if not pr.proper:
                    raise _refuse(
                        "the prior of the degrees of freedom must be proper: the "
                        "likelihood does not vanish as they grow.",
                        f"For example dof_prior={DOF_PRIOR!r}.",
                    )
                dof_block = DofBlock(pr)
                prior_info["dof"] = pr.label
            else:
                info["dof"] = float(self.dof)
        if m == "quantile":
            info["quantile"] = float(quantile)
            if scale is None:
                prior_info["sigma"] = (
                    f"InvGamma({scale_prior[0] / 2:g}, {scale_prior[1] / 2:g})"
                )
            else:
                info["scale"] = float(scale)
        elif m != "probit":
            if sigma_rate is not None:
                prior_info["sigma"] = f"Exponential(rate {sigma_rate:.5g})"
            else:
                prior_info["sigma2"] = (
                    f"InvGamma({sigma2_prior[0] / 2:g}, {sigma2_prior[1] / 2:g})"
                )
        mdl = CompositeModel(
            m,
            y,
            X,
            xnames,
            cp,
            sigma2_prior=sigma2_prior,
            sigma_rate=sigma_rate,
            weights=self.w,
            variance=variance,
            arma=arma,
            dof=5.0 if self.dof_estimated else float(self.dof),
            dof_block=dof_block,
            lower=lower,
            upper=upper,
            quantile=quantile,
            scale=scale,
            scale_prior=scale_prior,
        )
        if m == "tobit":
            info.update(
                {
                    "lower": mdl.lower,
                    "upper": mdl.upper,
                    "n_left_censored": int(mdl.left.sum()),
                    "n_right_censored": int(mdl.right.sum()),
                }
            )
        return mdl
