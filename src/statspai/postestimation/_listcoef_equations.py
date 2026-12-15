"""Equations, designs and error scales behind ``sp.listcoef``.

:func:`read_model` turns a fitted result into a list of :class:`Equation`
(coefficients, their covariance, the design columns on the estimation
sample) plus what the standardizations need: the averaging weights, the
outcome and the variance of the latent error.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility
from ._design import _fitted_frame

__all__ = ["Equation", "Model", "read_model", "weighted_sd"]

#: variance of the latent error when the scale is fixed by the link
_LINK_VAR = {"logit": np.pi**2 / 3.0, "probit": 1.0, "cloglog": np.pi**2 / 6.0}

_COUNT = "expected count"


@dataclass
class Equation:
    """One linear index of a model."""

    name: str
    terms: List[str]
    coef: np.ndarray
    vcov: np.ndarray
    X: np.ndarray
    #: what ``exp(b)`` multiplies ("odds", "expected count" ...), or None
    factor_of: Optional[str]


@dataclass
class Model:
    """A fitted model as ``sp.listcoef`` sees it."""

    kind: str
    equations: List[Equation]
    nobs: int
    df: float = np.inf
    weights: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    error_var: Optional[float] = None
    #: standard deviation of the outcome is the y scale (linear regression)
    observed_y: bool = False
    categories: List[Any] = field(default_factory=list)
    base_pos: int = 0
    ancillary: Dict[str, float] = field(default_factory=dict)


def weighted_sd(values: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """Column standard deviations, ``N - 1`` (Stata ``summarize [aw=]``)."""
    values = np.asarray(values, dtype=float)
    if weights is None:
        return np.asarray(np.std(values, axis=0, ddof=1))
    w = np.asarray(weights, dtype=float)
    used = w > 0
    w, values = w[used], values[used]
    w = w / w.sum()
    dev = values - np.tensordot(w, values, axes=(0, 0))
    n = w.size
    return np.asarray(np.sqrt(np.tensordot(w, dev**2, axes=(0, 0)) * n / (n - 1)))


def _outcome(result: Any, frame: Any) -> Optional[np.ndarray]:
    from .margins import _outcome_name

    name = _outcome_name(result)
    if not isinstance(name, str) or name not in frame.columns:
        return None
    try:
        return np.asarray(frame[name], dtype=float)
    except (TypeError, ValueError):
        return None


def _stored_outcome(result: Any, frame: Any) -> Optional[np.ndarray]:
    """The outcome on the rows of ``frame``: the column, else the fit's copy."""
    y = _outcome(result, frame)
    if y is None:
        stored = (getattr(result, "data_info", None) or {}).get("y")
        if stored is not None and len(stored) == len(frame):
            y = np.asarray(stored, dtype=float)
    return y


def _is_constant(term: str) -> bool:
    return term in ("Intercept", "_cons", "const", "1")


_REFUSED = (
    "listcoef: not available after {what}.",
    "It covers sp.regress, logit, probit, cloglog, ologit, oprobit, mlogit, "
    "clogit, poisson, nbreg, tpoisson, tnbreg, zip_model, zinb, hurdle, tobit "
    "and intreg.",
)


def _refuse(what: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        _REFUSED[0].format(what=what), recovery_hint=_REFUSED[1]
    )


def _from_ldv(model: Any, data: Any) -> Model:
    """Limited-dependent-variable and two-part count models."""
    from ._ldv_margins import _Context

    kind = str(model.kind)
    ctx = _Context(model, data, None, None, None, None)
    Xs = ctx.build(ctx.frame)

    def equation(i: int, name: str, factor_of: Optional[str]) -> Equation:
        pos = model.eq_pos[i]
        return Equation(
            name,
            list(model.eq_terms[i]),
            model.theta[pos],
            model.V[np.ix_(pos, pos)],
            Xs[i],
            factor_of,
        )

    out = Model(
        kind,
        [],
        len(ctx.frame),
        weights=ctx.weights,
        y=_outcome(model.result, ctx.frame),
    )
    if kind in ("ologit", "oprobit"):
        logit = kind == "ologit"
        out.equations = [
            equation(0, "", "odds of a higher category" if logit else None)
        ]
        out.error_var = _LINK_VAR["logit" if logit else "probit"]
    elif kind == "mlogit":
        # one index per non-base outcome, in the order of the categories
        pos = np.concatenate(model.eq_pos)
        out.equations = [
            Equation(
                "",
                list(model.eq_terms[0]),
                model.theta[pos],
                model.V[np.ix_(pos, pos)],
                Xs[0],
                "odds",
            )
        ]
        out.categories = list(model.categories)
        out.base_pos = int(model.base_pos)
    elif kind in ("zip", "zinb", "hurdle"):
        hurdle = kind == "hurdle"
        out.equations = [
            equation(
                0,
                "count",
                (
                    f"untruncated {_COUNT}"
                    if hurdle
                    else f"{_COUNT} of those not always 0"
                ),
            ),
            equation(
                1,
                "hurdle" if hurdle else "inflate",
                "odds of a positive count" if hurdle else "odds of always 0",
            ),
        ]
    elif kind in ("tpoisson", "tnbreg"):
        out.equations = [equation(0, "", f"untruncated {_COUNT}")]
    elif kind in ("tobit", "intreg"):
        out.equations = [equation(0, "", None)]
        ln_sigma = float(model.theta[-1])
        out.error_var = float(np.exp(2.0 * ln_sigma))
    else:
        raise _refuse(f"a {kind} model")
    pos_alpha = getattr(model, "lnalpha_pos", None)
    if pos_alpha is not None:
        ln_alpha = float(model.theta[pos_alpha])
        out.ancillary = {"lnalpha": ln_alpha, "alpha": float(np.exp(ln_alpha))}
    return out


def _clogit_design(result: Any) -> Optional[np.ndarray]:
    """The estimation-sample design ``sp.clogit`` keeps for ``predict``."""
    predict = getattr(result, "predict", None)
    if isinstance(predict, functools.partial):
        for arg in predict.args:
            if isinstance(arg, np.ndarray) and arg.ndim == 2:
                return arg
    return None


def _from_clogit(result: Any) -> Model:
    X = _clogit_design(result)
    if X is None or X.shape[1] != len(result.params):
        raise _refuse("this conditional logit (its design is not stored)")
    eq = Equation(
        "",
        [str(t) for t in result.params.index],
        result.params.to_numpy(dtype=float),
        np.asarray(result.data_info["var_cov"], dtype=float),
        X,
        "odds",
    )
    return Model("clogit", [eq], X.shape[0])


def _from_index(result: Any, data: Any) -> Model:
    """Single-index models: linear, binary and count."""
    from .margins import _MarginsContext

    frame = data
    if frame is None:
        # the fit's own DataFrame carries the outcome and the weights, which
        # the stored design does not
        frame = _fitted_frame(result)
    ctx = _MarginsContext(result, frame)
    link = ctx.link
    info = getattr(result, "model_info", None) or {}
    if link == "log":
        kind, factor_of = "count", _COUNT
        if str(info.get("model_type", "")).startswith("NegBin"):
            kind = "nbreg"
        elif str(info.get("model_type", "")) == "Poisson":
            kind = "poisson"
    elif link in ("logit", "cloglog"):
        kind = str(link)
        factor_of = "odds" if link == "logit" else "hazard"
    elif link in ("identity", "probit"):
        kind, factor_of = ("regress" if link == "identity" else "probit"), None
    else:
        raise _refuse(f"a model with a {link} link")
    weights = ctx.weights
    if isinstance(weights, str):
        raise MethodIncompatibility(
            f"listcoef: the fit used weights={weights!r}, and that column is "
            "not in the data.",
            recovery_hint="Pass data= containing the weight column.",
        )
    X = np.asarray(ctx.design.build(ctx.frame), dtype=float)
    eq = Equation(
        "",
        [str(t) for t in result.params.index],
        np.asarray(ctx.beta, dtype=float),
        np.asarray(ctx.vcov(), dtype=float),
        X,
        factor_of,
    )
    out = Model(
        kind,
        [eq],
        X.shape[0],
        df=float(ctx.df),
        weights=weights,
        y=_stored_outcome(result, ctx.frame),
        error_var=_LINK_VAR.get(str(link)),
        observed_y=link == "identity",
    )
    alpha = info.get("dispersion")
    if kind == "nbreg" and alpha:
        out.ancillary = {"lnalpha": float(np.log(alpha)), "alpha": float(alpha)}
    return out


def read_model(result: Any, data: Any = None) -> Tuple[Model, List[List[bool]]]:
    """The model behind ``result`` and, per equation, which terms are the
    constant."""
    from ._choice_margins import choice_state
    from ._ldv_count import count_model
    from ._ldv_models import ldv_model

    info = getattr(result, "model_info", None) or {}
    if info.get("model_type") == "Conditional Logit":
        model = _from_clogit(result)
    elif choice_state(result) is not None:
        raise _refuse("this choice model")
    else:
        ldv = ldv_model(result) or count_model(result)
        model = _from_index(result, data) if ldv is None else _from_ldv(ldv, data)
    return model, [[_is_constant(t) for t in eq.terms] for eq in model.equations]
