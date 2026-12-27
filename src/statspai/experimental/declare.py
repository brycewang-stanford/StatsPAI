"""Declare a research design, then diagnose it by simulation.

:func:`declare_design` collects the parts of a design (model, inquiry,
sampling, assignment, measurement, estimator), :func:`redesign` changes its
parameters, and :func:`diagnose_design` simulates it and reports bias, RMSE,
power and coverage with their Monte Carlo errors.
"""

from __future__ import annotations

import inspect
import itertools
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["declare_design", "redesign", "ResearchDesign"]

_WHO = "declare_design"
_STAGES = ("population", "sample", "assigned", "measured")

Step = Union[Callable[..., Any], Mapping[str, Any], None]


def _refuse(message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"{_WHO}: {message}", recovery_hint=hint)


@lru_cache(maxsize=256)
def _signature(step: Callable[..., Any]) -> Optional[inspect.Signature]:
    try:
        return inspect.signature(step)
    except (TypeError, ValueError):
        return None


def _call(
    step: Callable[..., Any], given: Dict[str, Any], params: Dict[str, Any]
) -> Any:
    """Call a step with the arguments its signature names.

    A step may take any of ``data``, ``rng`` and the design's parameters, by
    name. A first argument with another name receives the data.
    """
    known = {**params, **given}
    signature = _signature(step)
    if signature is None:  # a builtin: the data only
        return step(given["data"])
    kwargs: Dict[str, Any] = {}
    lead: List[Any] = []
    for position, (name, p) in enumerate(signature.parameters.items()):
        if p.kind is p.VAR_KEYWORD:
            kwargs.update({k: v for k, v in params.items() if k not in kwargs})
        elif p.kind is p.VAR_POSITIONAL:
            continue
        elif name in known:
            if p.kind is p.POSITIONAL_ONLY:
                lead.append(known[name])
            else:
                kwargs[name] = known[name]
        elif position == 0 and "data" in given:
            lead.append(given["data"])
        elif p.default is p.empty:
            raise _refuse(
                f"the step {getattr(step, '__name__', step)!r} asks for {name!r}, "
                "which is neither 'data', 'rng' nor a parameter of the design.",
                f"Declare it: sp.declare_design(..., {name}=<value>), or give the "
                "argument a default.",
            )
    return step(*lead, **kwargs)


def _filled(options: Mapping[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Options with ``"$name"`` replaced by the parameter ``name``."""

    def value(v: Any) -> Any:
        if isinstance(v, str) and v.startswith("$"):
            if v[1:] not in params:
                raise _refuse(
                    f"{v!r} names no parameter of the design.",
                    f"Declare it: sp.declare_design(..., {v[1:]}=<value>).",
                )
            return params[v[1:]]
        if isinstance(v, list):
            return [value(x) for x in v]
        return v

    return {k: value(v) for k, v in options.items()}


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _inquiry_value(step: Any, data: pd.DataFrame, params: Dict[str, Any]) -> float:
    if isinstance(step, (int, float, np.number)):
        return float(step)
    if isinstance(step, str):
        values = data.eval(step, local_dict=dict(params))
        return float(np.mean(values))
    return float(_call(step, {"data": data}, params))


def _first(result: Any, names: Sequence[str]) -> Any:
    for name in names:
        value = getattr(result, name, None)
        if value is not None and not callable(value):
            return value
    return None


def _read_estimate(result: Any, term: Optional[str]) -> Dict[str, float]:
    """Estimate, standard error, interval and p-value of one fitted object."""
    blank = dict.fromkeys(["std_error", "ci_lower", "ci_upper", "pvalue"], np.nan)
    if isinstance(result, (int, float, np.number)):
        return {"estimate": float(result), **blank}
    if isinstance(result, Mapping):
        unknown = set(result) - {"estimate", *blank}
        if "estimate" not in result or unknown:
            raise _refuse(
                "an estimator that returns a dict must use the keys 'estimate', "
                "'std_error', 'ci_lower', 'ci_upper' and 'pvalue' (the first is "
                f"required); got {sorted(map(str, result))}.",
                "Rename the keys of the returned dict.",
            )
        return {**blank, **{k: float(v) for k, v in result.items()}}
    if hasattr(result, "params") and hasattr(result, "std_errors"):
        params = result.params
        if term is None:
            slopes = [n for n in params.index if n not in ("Intercept", "_cons")]
            term = slopes[0] if slopes else params.index[0]
        if term not in params.index:
            raise _refuse(
                f"the fitted model has no coefficient {term!r}; it has "
                f"{list(params.index)[:8]}.",
                "Name the coefficient with term=.",
            )
        ci = result.conf_int
        ci = np.asarray((ci() if callable(ci) else ci).loc[term], dtype=float)
        return {
            "estimate": float(params[term]),
            "std_error": float(result.std_errors[term]),
            "ci_lower": float(ci[0]),
            "ci_upper": float(ci[1]),
            "pvalue": float(result.pvalues[term]),
        }
    estimate = _first(result, ("estimate", "statistic"))
    if estimate is None:
        raise _refuse(
            f"cannot read an estimate from a {type(result).__name__}.",
            "Let the estimator return a number, a dict with 'estimate' (and "
            "'std_error', 'ci_lower', 'ci_upper', 'pvalue'), or a StatsPAI result.",
        )
    ci = _first(result, ("ci", "conf_int"))
    se = _first(result, ("se", "std_error"))
    p = _first(result, ("pvalue", "p_value"))
    return {
        "estimate": float(estimate),
        "std_error": np.nan if se is None else float(se),
        "ci_lower": np.nan if ci is None else float(ci[0]),
        "ci_upper": np.nan if ci is None else float(ci[1]),
        "pvalue": np.nan if p is None else float(p),
    }


@dataclass(frozen=True)
class ResearchDesign:
    """A declared design; returned by :func:`declare_design`.

    Attributes
    ----------
    label : str
        Name of the design.
    parameters : dict
        Values that :func:`redesign` can change.
    inquiry, estimator : dict
        Inquiries and estimators by name.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> def model(rng, n, tau):
    ...     u = rng.normal(size=n)
    ...     return pd.DataFrame({"Y0": u, "Y1": u + tau})
    >>> design = sp.declare_design(model, "Y1 - Y0", "Y ~ Z",
    ...                            assignment={"prob": [0.5, 0.5]},
    ...                            measurement={"Y": ("Y0", "Y1")}, n=50, tau=1.0)
    >>> data = design.draw(seed=1)
    >>> sorted(data.columns), int(data["Z"].sum())
    (['Y', 'Y0', 'Y1', 'Z'], 25)
    >>> design.run(seed=1)["estimand"].tolist()
    [1.0]
    """

    model: Callable[..., pd.DataFrame]
    inquiry: Dict[str, Any]
    estimator: Dict[str, Any]
    sampling: Step = None
    assignment: Step = None
    measurement: Step = None
    inquiry_stage: str = "population"
    targets: Optional[Dict[str, List[str]]] = None
    term: Optional[Union[str, Dict[str, str]]] = None
    label: str = "design"
    parameters: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        values = ", ".join(f"{k}={v!r}" for k, v in self.parameters.items())
        return (
            f"ResearchDesign({self.label!r}, inquiries={list(self.inquiry)}, "
            f"estimators={list(self.estimator)}, {values})"
        )

    def _stages(self, rng: np.random.Generator) -> Dict[str, pd.DataFrame]:
        """The data after every step."""
        p = self.parameters
        data = _call(self.model, {"rng": rng}, p)
        if not isinstance(data, pd.DataFrame):
            raise _refuse(
                f"the model must return a DataFrame, not {type(data).__name__}.",
                "Return pandas.DataFrame({...}) with one row per unit.",
            )
        out = {"population": data}
        out["sample"] = data = self._sample(data, rng)
        out["assigned"] = data = self._assign(data, rng)
        out["measured"] = self._measure(data, rng)
        return out

    def _sample(self, data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        step = self.sampling
        if step is None:
            return data
        if isinstance(step, Mapping):
            from .sampling import random_sample

            options = _filled(step, self.parameters)
            drawn = random_sample(data, seed=_seed(rng), **options)
        else:
            drawn = _call(step, {"data": data, "rng": rng}, self.parameters)
            if isinstance(drawn, pd.DataFrame):
                return drawn
        keep = np.asarray(drawn).astype(bool)
        if keep.shape != (len(data),):
            raise _refuse(
                "sampling must return a data frame or one 0/1 value per unit.",
                "Return data.loc[chosen], or a boolean array.",
            )
        return data.loc[keep]

    def _assign(self, data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        step = self.assignment
        if step is None:
            return data
        if isinstance(step, Mapping):
            from .design import randomize

            options: Dict[str, Any] = {"method": "complete", "treatment_col": "Z"}
            options.update(_filled(step, self.parameters))
            return randomize(data, seed=_seed(rng), **options).data
        out = _call(step, {"data": data, "rng": rng}, self.parameters)
        return out if isinstance(out, pd.DataFrame) else data.assign(Z=np.asarray(out))

    def _measure(self, data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        step = self.measurement
        if step is None:
            return data
        if isinstance(step, Mapping):
            column = "Z"
            if isinstance(self.assignment, Mapping):
                column = str(self.assignment.get("treatment_col", "Z"))
            arm = data[column].to_numpy().astype(int)
            new = {}
            for name, potential in step.items():
                table = data[list(potential)].to_numpy()
                if arm.min(initial=0) < 0 or arm.max(initial=0) >= table.shape[1]:
                    raise _refuse(
                        f"{name!r} lists {table.shape[1]} potential outcomes, but "
                        f"{column!r} takes the value {arm.max()}.",
                        "Give one potential-outcome column per arm 0, 1, ...",
                    )
                new[name] = table[np.arange(len(data)), arm]
            return data.assign(**new)
        out = _call(step, {"data": data, "rng": rng}, self.parameters)
        if not isinstance(out, pd.DataFrame):
            raise _refuse(
                "measurement must return the data frame the estimator sees.",
                "Return data.assign(Y=...).",
            )
        return out

    def draw(self, seed: Optional[int] = None) -> pd.DataFrame:
        """One simulated data set, as the estimators see it."""
        return self._stages(np.random.default_rng(seed))["measured"]

    def estimate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply every estimator to ``data``, simulated or real."""
        return pd.DataFrame(self._estimates(data))

    def _estimates(self, data: pd.DataFrame) -> List[Dict[str, Any]]:
        rows = []
        for name, step in self.estimator.items():
            term = self.term.get(name) if isinstance(self.term, dict) else self.term
            if isinstance(step, str):
                from ..regression.ols import regress

                result: Any = regress(step, data=data, vce="hc2")
            else:
                result = _call(step, {"data": data}, self.parameters)
            rows.append({"estimator": name, **_read_estimate(result, term)})
        return rows

    def run(self, seed: Any = None) -> pd.DataFrame:
        """Simulate once: one row per estimator and inquiry."""
        return pd.DataFrame(self._records(seed))

    def _records(self, seed: Any) -> List[Dict[str, Any]]:
        stages = self._stages(np.random.default_rng(seed))
        at = stages[self.inquiry_stage]
        truth = {
            name: _inquiry_value(step, at, self.parameters)
            for name, step in self.inquiry.items()
        }
        rows = []
        for row in self._estimates(stages["measured"]):
            aims = (self.targets or {}).get(row["estimator"], list(truth))
            for name in aims:
                rows.append({"inquiry": name, **row, "estimand": truth[name]})
        return rows


def declare_design(
    model: Callable[..., pd.DataFrame],
    inquiry: Any,
    estimator: Any,
    *,
    sampling: Step = None,
    assignment: Step = None,
    measurement: Step = None,
    inquiry_stage: str = "population",
    targets: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
    term: Optional[Union[str, Mapping[str, str]]] = None,
    label: str = "design",
    **parameters: Any,
) -> ResearchDesign:
    """Declare a research design as model, inquiry, data strategy and estimator.

    A design is a set of assumptions about the world (the model), a question
    with an answer under those assumptions (the inquiry), a way to obtain data
    (sampling, assignment, measurement) and an answer strategy (the estimator).
    Once declared it can be simulated, see :func:`diagnose_design`
    [@blair2019declaring].

    Parameters
    ----------
    model : callable
        ``model(rng, ...)`` returns the population as a DataFrame, usually with
        the potential outcomes as columns. ``rng`` is a NumPy generator.
    inquiry : str, float, callable or dict
        The quantity of interest. A string is an expression in the columns and
        the parameters (as ``"@tau"``) whose mean is taken, such as
        ``"Y1 - Y0"``; a callable gets the data and returns a number; a number
        is a known truth. A dict names several inquiries.
    estimator : str, callable or dict
        A formula string is OLS with HC2 standard errors (the default of R
        ``DeclareDesign``). A callable gets the data and returns a StatsPAI
        result, a number, or a dict with ``estimate`` and optionally
        ``std_error``, ``ci_lower``, ``ci_upper`` and ``pvalue``. A dict names
        several estimators.
    sampling : callable or dict, optional
        A callable ``(data, rng)`` that returns the sampled rows or one 0/1
        value per unit, or the options of :func:`random_sample`.
    assignment : callable or dict, optional
        A callable ``(data, rng)`` that returns the data with the treatment
        added, or the treatment values (stored as ``Z``), or the options of
        :func:`randomize` (complete assignment to column ``Z`` unless stated).
    measurement : callable or dict, optional
        A callable ``(data, rng)`` that returns the data the estimator sees, or
        ``{"Y": ("Y0", "Y1")}`` to reveal the potential outcome of the assigned
        arm.
    inquiry_stage : {"population", "sample", "assigned", "measured"}, \
default "population"
        The data on which the inquiry is computed: ``"sample"`` gives the
        sample average treatment effect.
    targets : dict, optional
        Inquiry or list of inquiries of each estimator. By default every
        estimator is compared with every inquiry.
    term : str or dict, optional
        Coefficient to read from a regression, for all estimators or by name;
        default the first one that is not the intercept.
    label : str, default "design"
        Name of the design.
    **parameters
        Values the steps use. A step receives those its arguments name. In the
        dict form of ``sampling`` and ``assignment`` a string ``"$n"`` stands
        for the parameter ``n``. :func:`redesign` changes them.

    Returns
    -------
    ResearchDesign
        With ``.draw(seed)`` (one data set), ``.estimate(data)`` (the planned
        analysis on simulated or real data) and ``.run(seed)``.

    Notes
    -----
    This is the declaration framework of R ``DeclareDesign``: ``model`` stands
    for ``declare_model``, ``inquiry`` for ``declare_inquiry``, and so on. Steps
    are Python functions instead of objects joined with ``+``, in the fixed
    order model, sampling, assignment, measurement.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> def model(rng, n, tau):
    ...     x = rng.normal(size=n)
    ...     u = 0.7 * x + rng.normal(size=n)
    ...     return pd.DataFrame({"x": x, "Y0": u, "Y1": u + tau})
    >>> design = sp.declare_design(
    ...     model,
    ...     inquiry={"ATE": "Y1 - Y0"},
    ...     estimator={"plain": "Y ~ Z", "adjusted": "Y ~ Z + x"},
    ...     assignment={"prob": [0.5, 0.5]},
    ...     measurement={"Y": ("Y0", "Y1")},
    ...     n=100, tau=0.5)
    >>> design.run(seed=2)[["estimator", "estimate", "estimand"]].round(3)
      estimator  estimate  estimand
    0     plain     0.656       0.5
    1  adjusted     0.556       0.5

    References
    ----------
    [@blair2019declaring]
    """
    if not callable(model):
        raise _refuse(
            "model must be a function that returns a DataFrame.",
            "Wrap fixed data: model=lambda rng: data.copy().",
        )
    inquiries = dict(inquiry) if isinstance(inquiry, Mapping) else {"inquiry": inquiry}
    estimators = (
        dict(estimator) if isinstance(estimator, Mapping) else {"estimator": estimator}
    )
    if not inquiries or not estimators:
        raise _refuse(
            "a design needs at least one inquiry and one estimator.",
            "Pass inquiry='Y1 - Y0' and estimator='Y ~ Z', for example.",
        )
    for name, step in estimators.items():
        if not (callable(step) or isinstance(step, str)):
            raise _refuse(
                f"estimator {name!r} must be a formula or a function.",
                "Pass 'Y ~ Z' or lambda data: sp.regress('Y ~ Z', data=data).",
            )
    if {"data", "rng"} & set(parameters):
        raise _refuse(
            "a parameter cannot be called 'data' or 'rng'.",
            "These names stand for the current data and the random generator.",
        )
    if inquiry_stage not in _STAGES:
        raise _refuse(
            f"inquiry_stage must be one of {_STAGES}; got {inquiry_stage!r}.",
            "Use 'population' for the population effect, 'sample' for the sample's.",
        )
    aims: Optional[Dict[str, List[str]]] = None
    if targets is not None:
        aims = {k: [v] if isinstance(v, str) else list(v) for k, v in targets.items()}
        odd = set(aims) - set(estimators)
        odd |= {v for values in aims.values() for v in values} - set(inquiries)
        if odd:
            raise _refuse(
                f"targets= uses unknown names {sorted(odd)}.",
                "Keys are estimator names, values are inquiry names.",
            )
    if isinstance(term, Mapping) and set(term) - set(estimators):
        raise _refuse(
            f"term= uses unknown estimators {sorted(set(term) - set(estimators))}.",
            f"Its keys are estimator names: {list(estimators)}.",
        )
    return ResearchDesign(
        model=model,
        inquiry=inquiries,
        estimator=estimators,
        sampling=sampling,
        assignment=assignment,
        measurement=measurement,
        inquiry_stage=inquiry_stage,
        targets=aims,
        term=dict(term) if isinstance(term, Mapping) else term,
        label=label,
        parameters=dict(parameters),
    )


def redesign(
    design: ResearchDesign, *, expand: bool = True, **parameters: Any
) -> List[ResearchDesign]:
    """Versions of a design with other parameter values.

    Parameters
    ----------
    design : ResearchDesign
        A design from :func:`declare_design`.
    expand : bool, default True
        Cross the values of several parameters. ``False`` pairs them up, so all
        must have the same length.
    **parameters
        New values by parameter name: a list, tuple, range or array gives one
        design per element, anything else is a single value. Wrap a value that
        is itself a list: ``prob=[[0.5, 0.5]]``.

    Returns
    -------
    list of ResearchDesign
        Labelled by the parameters that changed, for :func:`diagnose_design`.

    Notes
    -----
    R ``DeclareDesign::redesign``, with a parameter that the design does not
    have refused instead of ignored with a warning.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> def model(rng, n, tau):
    ...     return pd.DataFrame({"Y": tau + rng.normal(size=n)})
    >>> design = sp.declare_design(model, "@tau", "Y ~ 1", n=20, tau=0.5)
    >>> [d.label for d in sp.redesign(design, n=[20, 40], tau=0.2)]
    ['n=20, tau=0.2', 'n=40, tau=0.2']

    References
    ----------
    [@blair2019declaring]
    """
    if not isinstance(design, ResearchDesign):
        raise MethodIncompatibility(
            "redesign: the first argument must come from sp.declare_design.",
            recovery_hint="Pass one design; redesign the others one by one.",
        )
    unknown = set(parameters) - set(design.parameters)
    if unknown or not parameters:
        raise MethodIncompatibility(
            f"redesign: the design has no parameter {sorted(unknown)}; it has "
            f"{sorted(design.parameters)}.",
            recovery_hint="Declare the value as a keyword of sp.declare_design and "
            "let a step take it as an argument.",
        )
    values = [
        list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v]
        for v in parameters.values()
    ]
    if any(not v for v in values):
        raise DataInsufficient(
            "redesign: a parameter was given an empty list of values.",
            recovery_hint="Give at least one value per parameter.",
        )
    combos: List[Tuple[Any, ...]]
    if expand:
        combos = list(itertools.product(*values))
    else:
        longest = max(map(len, values))
        values = [v * longest if len(v) == 1 else v for v in values]
        if any(len(v) != longest for v in values):
            raise MethodIncompatibility(
                "redesign: with expand=False all parameters need equally many values.",
                recovery_hint="Use expand=True to cross them.",
            )
        combos = list(zip(*values))
    out = []
    for combo in combos:
        new = dict(zip(parameters, combo))
        text = ", ".join(f"{k}={v}" for k, v in new.items())
        out.append(replace(design, label=text, parameters={**design.parameters, **new}))
    return out
