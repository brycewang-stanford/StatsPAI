"""Fit a structural causal model to data on a known graph.

``sp.SCM`` runs a model whose equations the user writes. ``fit_scm`` takes
a DAG and a data set and estimates the equations, one node given its
parents, which is enough to answer questions on all three rungs:

* draws from the observed distribution and under ``do()``;
* the average effect of one variable on another through every path;
* the counterfactual of a given row, by abduction (read the noise off the
  row), action (replace the equation) and prediction;
* where an outlier or a shift between two samples comes from
  ([@budhathoki2022causal], [@budhathoki2021why]) and how much each arrow
  carries ([@janzing2013quantifying]).

This is the model behind ``dowhy.gcm``, written from the articles.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns, require_finite
from .._result_serialize import ResultProtocolMixin
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._mechanisms import (
    NUMERIC_KINDS,
    Additive,
    Classifier,
    _Linear,
    build,
    is_label,
    noise_quantile,
    shapley,
    two_sided_tail,
)
from .graph import DAG
from .graph import dag as _make_dag

__all__ = ["fit_scm", "FittedSCM"]

Action = Union[float, str, bool, Callable[[np.ndarray], np.ndarray]]


@dataclass
class FittedSCM(ResultProtocolMixin):
    """A structural causal model estimated by :func:`fit_scm`.

    Attributes
    ----------
    graph : DAG
        The graph over the observed variables.
    order : list of str
        Variables in causal order.
    mechanisms : dict
        Fitted mechanism of each variable.
    data : pd.DataFrame
        Rows the model was fitted on.
    n_obs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=400)
    >>> x = 0.5 * z + rng.normal(size=400)
    >>> y = 2 * x - z + rng.normal(size=400)
    >>> df = pd.DataFrame({"z": z, "x": x, "y": y})
    >>> scm = sp.fit_scm(df, "z -> x; z -> y; x -> y")
    >>> scm.order
    ['z', 'x', 'y']
    >>> row = df.iloc[[0]]
    >>> cf = scm.counterfactual(row, do={"x": 0.0})
    >>> slope = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    >>> moved = row["y"].iloc[0] - slope["y", "x"] * row["x"].iloc[0]
    >>> bool(abs(cf["y"].iloc[0] - moved) < 1e-10)
    True
    """

    graph: DAG
    order: List[str]
    mechanisms: Dict[str, Any] = field(repr=False)
    data: pd.DataFrame = field(repr=False)
    n_obs: int = 0
    model_info: Dict[str, Any] = field(default_factory=dict)

    # -- evaluation ---------------------------------------------------- #

    def _check_do(self, do: Mapping[str, Action], function: str) -> None:
        unknown = [v for v in do if v not in self.mechanisms]
        if not do or unknown:
            raise MethodIncompatibility(
                f"{function}: do= must name variables of the graph; "
                + (f"{unknown} are not." if unknown else "it is empty."),
                recovery_hint=f"The variables are {self.order}.",
                diagnostics={"unknown": unknown},
            )

    def _draw(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        return {v: self.mechanisms[v].draw(n, rng) for v in self.order}

    def _push(
        self,
        noise: Mapping[str, np.ndarray],
        do: Optional[Mapping[str, Action]] = None,
        fixed: Optional[pd.DataFrame] = None,
        nodes: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Evaluate the equations in causal order.

        ``do`` replaces equations; ``fixed`` supplies the values of the
        variables it holds that no action reaches, as observed.
        """
        do = dict(do or {})
        moved = set(do)
        out: Dict[str, np.ndarray] = {}
        for v in nodes if nodes is not None else self.order:
            m = self.mechanisms[v]
            if fixed is not None and v not in do and not moved & set(m.parents):
                out[v] = fixed[v].to_numpy()
                continue
            moved.add(v)
            action = do.get(v)
            if v in do and not callable(action):
                size = len(next(iter(noise.values())))
                out[v] = np.full(size, action)
                continue
            if fixed is not None and not moved & set(m.parents):
                natural = fixed[v].to_numpy()
            else:
                pa = pd.DataFrame({p: out[p] for p in m.parents})
                natural = m.value(pa, noise[v])
            out[v] = np.asarray(action(natural)) if callable(action) else natural
        return pd.DataFrame(out)

    def _rows(self, rows: Any, function: str) -> pd.DataFrame:
        if isinstance(rows, pd.Series):
            rows = rows.to_frame().T.infer_objects()
        elif isinstance(rows, Mapping):
            rows = pd.DataFrame([dict(rows)])
        check_columns(rows, {"data": self.order}, function=f"sp.{function}")
        rows = rows[self.order]
        if rows.isna().any().any():
            raise DataInsufficient(
                f"{function}: the rows have missing values.",
                recovery_hint="Every variable of the graph must be observed to "
                "recover the noise of a row.",
            )
        return rows

    def noise(self, data: Any = None) -> pd.DataFrame:
        """Noise of each variable in the rows of ``data`` (abduction).

        The residual for a variable with parents, the value itself for one
        without. Variables with a classifier mechanism have no recoverable
        noise and are returned as missing. The fitting rows by default.
        """
        rows = self._rows(self.data if data is None else data, "fit_scm")
        out = {}
        for v in self.order:
            m = self.mechanisms[v]
            out[v] = (
                m.noise_of(rows[m.parents], rows[v].to_numpy())
                if m.invertible
                else np.full(len(rows), np.nan)
            )
        return pd.DataFrame(out, index=rows.index)

    # -- sampling ------------------------------------------------------ #

    def sample(self, n: int = 1000, seed: Optional[int] = 0) -> pd.DataFrame:
        """``n`` draws from the fitted observational distribution."""
        return self._push(self._draw(int(n), np.random.default_rng(seed)))

    def interventional(
        self, do: Mapping[str, Action], n: int = 1000, seed: Optional[int] = 0
    ) -> pd.DataFrame:
        """``n`` draws under ``do()``.

        ``do={"x": 1.0}`` sets ``x``; ``do={"x": lambda v: v + 1}`` shifts
        the value ``x`` would have taken. The noise depends on ``seed``
        only, so two calls with one seed compare the same units.
        """
        self._check_do(do, "FittedSCM.interventional")
        return self._push(self._draw(int(n), np.random.default_rng(seed)), do)

    def counterfactual(self, data: Any, do: Mapping[str, Action]) -> pd.DataFrame:
        """What the rows of ``data`` would have been under ``do()``.

        Each row keeps its own noise. Variables that are not downstream of
        the action keep their observed values.

        Parameters
        ----------
        data : pd.DataFrame, Series or dict
            Observed rows, with every variable of the graph.
        do : dict
            Actions, as in :meth:`interventional`.
        """
        self._check_do(do, "FittedSCM.counterfactual")
        rows = self._rows(data, "FittedSCM.counterfactual")
        hit = [v for v in self._downstream(do) if not self.mechanisms[v].invertible]
        if hit:
            raise IdentificationFailure(
                f"FittedSCM.counterfactual: {hit} are labels downstream of the "
                "action. A probability model does not say which label a given "
                "unit would have had, only how often each occurs.",
                recovery_hint="Use .interventional(do) or .average_effect().",
                diagnostics={"not_invertible": hit},
            )
        out = self._push(
            {v: c.to_numpy() for v, c in self.noise(rows).items()}, do, fixed=rows
        )
        out.index = rows.index
        return out

    def _downstream(self, do: Mapping[str, Action]) -> List[str]:
        """Variables whose own equation is used after the action moves one
        of their causes."""
        reach = set().union(*(self.graph.descendants(v) for v in do))
        replaced = {v for v, action in do.items() if not callable(action)}
        return [v for v in self.order if v in reach - replaced]

    # -- effects ------------------------------------------------------- #

    def _effect(self, y: str, a: Mapping, b: Mapping, n_draws: int, seed: int) -> float:
        rows = self.data
        noise = {v: c.to_numpy() for v, c in self.noise().items()}
        labels = [
            v
            for v in self._downstream({**a, **b})
            if not self.mechanisms[v].invertible
            and (v == y or y in self.graph.descendants(v))
        ]
        rng = np.random.default_rng(seed)
        total, repeats = 0.0, n_draws if labels else 1
        for _ in range(repeats):
            for v in labels:
                noise[v] = rng.uniform(size=len(rows))
            hi, lo = (
                self._push(noise, act, fixed=rows)[y].to_numpy(dtype=float)
                for act in (a, b)
            )
            total += float(np.mean(hi - lo))
        return total / repeats

    def average_effect(
        self,
        y: str,
        treat: str,
        *,
        treated: Action = 1.0,
        control: Action = 0.0,
        n_boot: int = 200,
        alpha: float = 0.05,
        n_draws: int = 200,
        seed: int = 0,
    ) -> CausalResult:
        """Average effect on ``y`` of setting ``treat`` to ``treated``
        instead of ``control``, through every directed path.

        Computed over the rows the model was fitted on, each with its own
        noise. The standard error is the spread over ``n_boot`` refits of
        the whole model on resampled rows; ``n_boot=0`` skips it.

        Parameters
        ----------
        y, treat : str
            Outcome and the variable acted on.
        treated, control : value or callable
            The two actions.
        n_boot : int, default 200
            Bootstrap refits.
        alpha : float, default 0.05
            One minus the confidence level.
        n_draws : int, default 200
            Draws of the labels that lie between ``treat`` and ``y``, whose
            own noise cannot be read off the data.
        seed : int, default 0
            Seed of the bootstrap and of those draws.
        """
        self._check_do({treat: treated}, "FittedSCM.average_effect")
        if y not in self.mechanisms or y == treat or is_label(self.data[y]):
            raise MethodIncompatibility(
                f"FittedSCM.average_effect: y={y!r} must be a numeric variable "
                "of the graph other than treat.",
                recovery_hint="For a label, code it 0/1 before fitting.",
            )
        a, b = {treat: treated}, {treat: control}
        estimate = self._effect(y, a, b, n_draws, seed)
        se = pvalue = np.nan
        ci = (np.nan, np.nan)
        if n_boot:
            rng = np.random.default_rng(seed)
            draws, failed = [], 0
            for r in range(int(n_boot)):
                pick = rng.integers(0, self.n_obs, self.n_obs)
                try:
                    refit = self._refit(self.data.iloc[pick].reset_index(drop=True))
                except (DataInsufficient, IdentificationFailure):
                    failed += 1
                    continue
                draws.append(refit._effect(y, a, b, max(1, n_draws // 10), seed + r))
            if failed:
                warnings.warn(
                    f"FittedSCM.average_effect: {failed} of {n_boot} resamples "
                    "could not be fitted (a label or a parent did not vary) and "
                    "are left out of the standard error.",
                    AssumptionWarning,
                    stacklevel=2,
                )
            se = float(np.std(draws, ddof=1)) if len(draws) > 1 else np.nan
            z = float(stats.norm.ppf(1 - alpha / 2))
            ci = (estimate - z * se, estimate + z * se)
            if se > 0:
                pvalue = float(2 * stats.norm.sf(abs(estimate / se)))
        return CausalResult(
            method="Fitted structural causal model",
            estimand="ATE",
            estimate=estimate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=self.n_obs,
            model_info={
                "treat": treat,
                "outcome": y,
                "treated": repr(treated),
                "control": repr(control),
                "n_boot": int(n_boot),
                "mechanisms": self.model_info["mechanisms"],
            },
        )

    def _refit(self, data: pd.DataFrame) -> "FittedSCM":
        return _fit(self.graph, self.order, data, self.model_info["_options"])

    # -- reports ------------------------------------------------------- #

    def coefficients(self) -> pd.DataFrame:
        """Coefficients of the linear mechanisms: ``child``, ``parent``
        (``"(Intercept)"`` for the constant) and ``coefficient``."""
        rows = []
        for v in self.order:
            m = self.mechanisms[v]
            if isinstance(m, Additive) and isinstance(m.model, _Linear):
                rows.append((v, "(Intercept)", m.model.intercept))
                rows += [(v, p, float(c)) for p, c in zip(m.encode.names, m.model.coef)]
        return pd.DataFrame(rows, columns=["child", "parent", "coefficient"])

    def check(self, max_rows: int = 1000, seed: int = 0) -> pd.DataFrame:
        """Test the assumption behind each additive mechanism: that its
        noise is independent of the parents (HSIC, :func:`sp.hsic_test`).

        A small p-value says that the mechanism is misspecified, or that
        the graph misses an arrow or a common cause. At most ``max_rows``
        rows are used.
        """
        from ..causal_discovery.kernel_tests import hsic_test

        rows = self.data
        if len(rows) > max_rows:
            rows = rows.sample(max_rows, random_state=seed)
        noise = self.noise(rows)
        out = []
        for v in self.order:
            m = self.mechanisms[v]
            if not isinstance(m, Additive):
                continue
            X = m.encode(rows[m.parents])
            names = [f"p{i}" for i in range(X.shape[1])]
            frame = pd.DataFrame(X, columns=names).assign(noise=noise[v].to_numpy())
            names = [c for c in names if frame[c].nunique() > 1]
            if not names or np.ptp(frame["noise"]) == 0:
                continue
            t = hsic_test(frame / frame.std(), "noise", names)
            out.append((v, m.kind, m.r2, t.statistic, t.pvalue))
        return pd.DataFrame(
            out, columns=["node", "mechanism", "r2", "statistic", "pvalue"]
        )

    # -- attribution --------------------------------------------------- #

    def arrow_strength(self, y: str) -> pd.DataFrame:
        """Variance each arrow into ``y`` carries.

        The expected increase of ``Var(y | parents)`` when the arrow from
        one parent is cut and fed an independent draw of that parent
        ([@janzing2013quantifying], with variance in place of the
        relative entropy). ``b**2 Var(x)`` in a linear mechanism; with a
        flexible one it is averaged over 500 rows at most.
        """
        m = self.mechanisms.get(y)
        if not isinstance(m, Additive):
            raise MethodIncompatibility(
                f"FittedSCM.arrow_strength: {y!r} needs a numeric mechanism "
                "with parents.",
                recovery_hint="Name a numeric variable that has parents.",
            )
        pa = self.data[m.parents]
        if isinstance(m.model, _Linear):
            part = m.encode(pa) * m.model.coef
            own = [len(m.encode.levels.get(p, [0, 1])) - 1 for p in m.parents]
            at = np.cumsum([0, *own])
            return pd.DataFrame(
                [
                    (p, y, float(part[:, at[j] : at[j + 1]].sum(axis=1).var()))
                    for j, p in enumerate(m.parents)
                ],
                columns=["parent", "child", "strength"],
            )
        if len(pa) > 500:
            pa = pa.sample(500, random_state=0)
        n = len(pa)
        out = []
        for p in m.parents:
            each = np.repeat(np.arange(n), n)
            swapped = pa.iloc[each].reset_index(drop=True)
            swapped[p] = np.tile(pa[p].to_numpy(), n)
            f = m.mean(swapped).reshape(n, n)
            out.append((p, y, float(f.var(axis=1, ddof=0).mean())))
        return pd.DataFrame(out, columns=["parent", "child", "strength"])

    def anomaly_scores(self, data: Any) -> pd.DataFrame:
        """How surprising each value is given its parents.

        ``-log`` of the two-sided tail probability of the noise among the
        fitted noise values, so 3 is a one-in-twenty event. Labels score
        ``-log`` of the probability of the label observed.
        """
        rows = self._rows(data, "FittedSCM.anomaly_scores")
        out = {}
        for v in self.order:
            m = self.mechanisms[v]
            if isinstance(m, Classifier) or is_label(self.data[v]):
                if isinstance(m, Classifier):
                    P, levels = m.probabilities(rows[m.parents]), list(m.levels)
                else:
                    share = self.data[v].value_counts(normalize=True)
                    levels = list(share.index)
                    P = np.tile(share.to_numpy(), (len(rows), 1))
                at = [levels.index(x) if x in levels else -1 for x in rows[v]]
                p = np.array([P[i, k] if k >= 0 else 0.0 for i, k in enumerate(at)])
                out[v] = -np.log(np.maximum(p, 0.5 / self.n_obs))
                continue
            u = m.noise_of(rows[m.parents], rows[v].to_numpy())
            pool = (
                m.draw(20000, np.random.default_rng(0))
                if (m.kind == "gaussian")
                else m.pool
            )
            out[v] = -np.log(
                two_sided_tail(np.asarray(u, float), np.asarray(pool, float))
            )
        return pd.DataFrame(out, index=rows.index)

    def _ancestry(self, y: str, function: str, limit: int = 12) -> List[str]:
        if y not in self.mechanisms or is_label(self.data[y]):
            raise MethodIncompatibility(
                f"{function}: y={y!r} must be a numeric variable of the graph.",
                recovery_hint=f"The variables are {self.order}.",
            )
        up = self.graph.ancestors(y) | {y}
        nodes = [v for v in self.order if v in up]
        if len(nodes) > limit:
            raise MethodIncompatibility(
                f"{function}: {y!r} has {len(nodes) - 1} ancestors; the exact "
                f"attribution visits every subset and stops at {limit - 1}.",
                recovery_hint="Use a graph with fewer variables upstream.",
            )
        return nodes

    def attribute_anomaly(
        self, data: Any, y: str, *, n: int = 3000, seed: int = 0
    ) -> pd.DataFrame:
        """Split the outlier score of ``y`` among the variables upstream.

        The score of a row is ``-log P(g(Y) >= g(y))`` with ``g`` the
        distance from the centre of the distribution. A variable is
        responsible for the part of it that goes away when its noise is
        drawn at random instead of taking the value of that row, averaged
        over the order in which the variables are considered (Shapley
        values, [@budhathoki2022causal]). Contributions add up to the
        score and can be negative.

        Returns
        -------
        pd.DataFrame
            One row per row of ``data``, one column per ancestor and ``y``
            itself, plus ``"score"``.
        """
        nodes = self._ancestry(y, "FittedSCM.attribute_anomaly")
        labels = [v for v in nodes if not self.mechanisms[v].invertible]
        if labels:
            raise IdentificationFailure(
                f"FittedSCM.attribute_anomaly: the noise of {labels} cannot be "
                "read off a row.",
                recovery_hint="Give them numeric mechanisms.",
            )
        rows = self._rows(data, "FittedSCM.attribute_anomaly")
        own = self.noise(rows)
        rng = np.random.default_rng(seed)
        random = {v: self.mechanisms[v].draw(int(n), rng) for v in nodes}
        reference = self._push(random, nodes=nodes)[y].to_numpy(dtype=float)
        out = []
        for i in range(len(rows)):
            # scored at the value the equations give, so that fixing every
            # noise reproduces it to the last digit
            full = {v: np.full(1, own[v].iloc[i]) for v in nodes}
            at = float(self._push(full, nodes=nodes)[y].iloc[0])
            target = two_sided_tail(np.array([at]), reference)[0]

            def value(S: Tuple[int, ...]) -> float:
                held = {
                    v: np.full(int(n), own[v].iloc[i]) if k in S else random[v]
                    for k, v in enumerate(nodes)
                }
                sim = self._push(held, nodes=nodes)[y].to_numpy(dtype=float)
                hit = two_sided_tail(sim, reference) <= target * (1 + 1e-12)
                return float(np.log((hit.sum() + 0.5) / (n + 0.5)))

            parts = shapley(value, len(nodes))
            out.append([float(p) for p in parts] + [float(np.sum(parts))])
        return pd.DataFrame(out, index=rows.index, columns=[*nodes, "score"])

    def distribution_change(
        self,
        new_data: pd.DataFrame,
        y: str,
        *,
        statistic: Union[Literal["mean", "var"], Callable] = "mean",
        n: int = 5000,
        seed: int = 0,
    ) -> pd.DataFrame:
        """Split a change in the distribution of ``y`` between two samples
        among the mechanisms that changed.

        The model is refitted on ``new_data`` and the mechanisms are
        swapped from old to new in every order; each gets its average
        effect on ``statistic`` (Shapley values, [@budhathoki2021why]).
        No test is run: two samples from one population also give small
        contributions, of the size of the sampling error.

        Parameters
        ----------
        new_data : pd.DataFrame
            The second sample, same columns.
        y : str
            Variable whose change is explained.
        statistic : {'mean', 'var'} or callable, default 'mean'
            What is compared: a function of a sample of ``y``.
        n : int, default 5000
            Simulated units.
        seed : int, default 0
            Seed; the same units are used for every swap.

        Returns
        -------
        pd.DataFrame
            ``node``, ``contribution`` and ``share``; the contributions add
            up to the change between the two fitted models.
        """
        nodes = self._ancestry(y, "FittedSCM.distribution_change")
        if not callable(statistic) and statistic not in ("mean", "var"):
            raise MethodIncompatibility(
                f"FittedSCM.distribution_change: statistic={statistic!r}.",
                recovery_hint="Use 'mean', 'var' or a function of a sample.",
            )
        f: Callable[..., Any]
        f = {"mean": np.mean, "var": np.var}.get(statistic, statistic)  # type: ignore
        new = self._refit(_clean(new_data, self.order, "FittedSCM.distribution_change"))
        rng = np.random.default_rng(seed)
        # quantiles common to both models, so that only the laws differ, and
        # one per stratum, so that means are nearly exact
        n = int(n)
        draws = {v: (rng.permutation(n) + rng.uniform(size=n)) / n for v in nodes}

        def value(S: Tuple[int, ...]) -> float:
            mixed = {
                v: (new if k in S else self).mechanisms[v] for k, v in enumerate(nodes)
            }
            model = FittedSCM(self.graph, self.order, mixed, self.data, self.n_obs)
            noise = {v: noise_quantile(mixed[v], draws[v]) for v in nodes}
            return float(f(model._push(noise, nodes=nodes)[y].to_numpy(dtype=float)))

        parts = [float(p) for p in shapley(value, len(nodes))]
        total = float(np.sum(parts))
        return pd.DataFrame(
            {
                "node": nodes,
                "contribution": parts,
                "share": [p / total if total else np.nan for p in parts],
            }
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per variable: parents, mechanism, R-squared."""
        return pd.DataFrame(
            [
                {
                    "node": v,
                    "parents": ", ".join(self.mechanisms[v].parents),
                    "mechanism": self.mechanisms[v].kind,
                    "r2": getattr(self.mechanisms[v], "r2", np.nan),
                }
                for v in self.order
            ]
        )

    def summary(self) -> str:
        """Printed form."""
        lines = [
            "Structural causal model fitted to data",
            "=" * 64,
            f"n = {self.n_obs}",
            f"{'variable':<16}{'parents':<26}{'mechanism':<14}{'R2':>6}",
            "-" * 64,
        ]
        for r in self.tidy().itertuples(index=False):
            r2 = "" if np.isnan(r.r2) else f"{r.r2:.3f}"
            lines.append(f"{r.node:<16}{r.parents:<26}{r.mechanism:<14}{r2:>6}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _clean(data: pd.DataFrame, columns: List[str], function: str) -> pd.DataFrame:
    check_columns(data, {"dag": columns}, function=f"sp.{function}")
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(data[c])]
    require_finite(data, numeric, function=f"sp.{function}")
    frame = data[columns].dropna().reset_index(drop=True)
    if len(frame) < 10:
        raise DataInsufficient(
            f"{function}: {len(frame)} complete rows; at least 10 needed.",
            recovery_hint="Use more rows, or fill the missing values.",
            diagnostics={"n_rows": int(len(frame))},
        )
    return frame


def _fit(
    graph: DAG, order: List[str], data: pd.DataFrame, options: Dict[str, Any]
) -> FittedSCM:
    mechanisms = {
        v: build(
            v,
            data,
            [p for p in order if p in graph.parents(v)],
            options["mechanisms"].get(v),
            options["regressor"],
            options["seed"],
        )
        for v in order
    }
    return FittedSCM(
        graph=graph,
        order=order,
        mechanisms=mechanisms,
        data=data,
        n_obs=len(data),
        model_info={
            "mechanisms": {v: m.kind for v, m in mechanisms.items()},
            "_options": options,
        },
    )


def fit_scm(
    data: pd.DataFrame,
    dag: Union[DAG, str],
    *,
    mechanisms: Optional[Mapping[str, Any]] = None,
    regressor: Union[Literal["linear", "spline", "boosting"], Any] = "linear",
    seed: int = 0,
) -> FittedSCM:
    """
    Fit a structural causal model to data, given its graph.

    Estimates one equation per variable: ``x = f(parents) + noise`` for
    numbers, class probabilities for labels, the observed distribution for
    variables without parents. The result simulates interventions, computes
    unit-level counterfactuals and average effects, and traces outliers and
    distribution shifts to their source.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit, with a column for every observed node. Rows with
        a missing value in one of them are dropped.
    dag : DAG or str
        The graph: ``sp.dag("z -> x; z -> y; x -> y")`` or the string.
        Unobserved nodes are projected out; if one is a common cause of two
        observed variables the model cannot be estimated and the call
        raises.
    mechanisms : dict, optional
        Mechanism by variable, in place of the default. Without parents:
        ``'empirical'`` (default) or ``'gaussian'``. With parents:
        ``'linear'``, ``'spline'``, ``'boosting'`` or a regressor with
        ``fit`` / ``predict``; for labels ``'logit'``,
        ``'boosting-classifier'`` or a classifier with ``predict_proba``.
    regressor : {'linear', 'spline', 'boosting'} or estimator
        Default mechanism of the numeric variables with parents,
        ``'linear'`` unless given. A column with two values is modelled by
        ``'logit'`` unless ``mechanisms`` says otherwise.
    seed : int, default 0
        Seed of the flexible regressors and of their cross-fitting.

    Returns
    -------
    FittedSCM
        With ``.sample()``, ``.interventional(do)``,
        ``.counterfactual(rows, do)``, ``.average_effect(y, treat)``,
        ``.check()``, ``.arrow_strength(y)``, ``.anomaly_scores(rows)``,
        ``.attribute_anomaly(rows, y)`` and
        ``.distribution_change(new_data, y)``.

    Notes
    -----
    Everything rests on the graph: no hidden common causes and no missing
    arrows. ``.check()`` tests the part of that the data can speak to, the
    independence of each noise and the parents.

    With all mechanisms linear the counterfactuals and average effects are
    exact functions of the least-squares coefficients: the sum over
    directed paths of the products of their coefficients. With flexible
    regressors the noise is drawn from five-fold out-of-sample residuals,
    while the abduction of a row uses the fitted function.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=500)
    >>> x = z + rng.normal(size=500)
    >>> m = 0.5 * x + rng.normal(size=500)
    >>> y = 2 * m + z + rng.normal(size=500)
    >>> df = pd.DataFrame({"z": z, "x": x, "m": m, "y": y})
    >>> scm = sp.fit_scm(df, "z -> x -> m -> y; z -> y")
    >>> effect = scm.average_effect("y", "x", n_boot=50)
    >>> bool(abs(effect.estimate - 1.0) < 3 * effect.se)
    True
    >>> scm.interventional({"x": 1.0}, n=4)["x"].tolist()
    [1.0, 1.0, 1.0, 1.0]

    References
    ----------
    [@pearl2009causality], [@budhathoki2022causal], [@budhathoki2021why],
    [@janzing2013quantifying]
    """
    graph = _make_dag(dag) if isinstance(dag, str) else dag
    if not isinstance(graph, DAG):
        raise MethodIncompatibility(
            f"fit_scm: dag= must be a sp.dag object or a string, got "
            f"{type(dag).__name__}.",
            recovery_hint="Use sp.dag('x -> y').",
        )
    if graph.latent_nodes:
        graph = graph.latent_projection()
        if graph.latent_nodes:
            pairs = [sorted(graph.children(u)) for u in sorted(graph.latent_nodes)]
            raise IdentificationFailure(
                f"fit_scm: {pairs} share an unobserved common cause, so the "
                "equations of these variables are not identified from the data.",
                recovery_hint=(
                    "Use sp.identify(dag, treatment, outcome) to see whether "
                    "the effect of interest is identified another way."
                ),
                diagnostics={"confounded_pairs": pairs},
                alternative_functions=["sp.identify", "sp.iv", "sp.front_door"],
            )
    nodes = sorted(graph.nodes)
    if len(nodes) < 2:
        raise MethodIncompatibility(
            "fit_scm: the graph needs at least two observed variables.",
            recovery_hint="Use sp.dag('x -> y').",
        )
    order: List[str] = []
    left = set(nodes)
    while left:
        ready = sorted(v for v in left if not graph.parents(v) & left)
        order += ready
        left -= set(ready)
    extra = sorted(set(mechanisms or {}) - set(nodes))
    if extra:
        raise MethodIncompatibility(
            f"fit_scm: mechanisms= names {extra}, not in the graph.",
            recovery_hint=f"The variables are {order}.",
            diagnostics={"unknown": extra},
        )
    if isinstance(regressor, str) and regressor not in NUMERIC_KINDS:
        raise MethodIncompatibility(
            f"fit_scm: regressor={regressor!r} is not the name of a regressor.",
            recovery_hint=f"Use one of {list(NUMERIC_KINDS)} or a scikit-learn "
            "regressor. A label is modelled by 'logit' without being asked; "
            "for one variable use mechanisms={name: 'logit'}.",
            diagnostics={"regressor": regressor, "allowed": list(NUMERIC_KINDS)},
        )
    frame = _clean(data, order, "fit_scm")
    dropped = len(data) - len(frame)
    if dropped:
        warnings.warn(
            f"fit_scm: {dropped} of {len(data)} rows have a missing value in a "
            "variable of the graph and were dropped.",
            AssumptionWarning,
            stacklevel=2,
        )
    fitted = _fit(
        graph,
        order,
        frame,
        {
            "mechanisms": dict(mechanisms or {}),
            "regressor": regressor,
            "seed": int(seed),
        },
    )
    fitted.model_info["n_dropped"] = int(dropped)
    return fitted
