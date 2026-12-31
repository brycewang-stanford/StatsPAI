"""Margins by alternative after ``sp.clogit(alt=...)``, ``sp.nlogit`` and
``sp.mprobit`` (Stata ``cmclogit`` / ``cmmprobit``).

With ``P_ij`` the probability that case ``i`` chooses alternative ``j``:

* the predictive margin of outcome ``j`` is the average of ``P_ij`` over
  the cases that offer ``j`` (Stata ``margins`` after ``cmclogit``);
* for an alternative-specific variable ``v``, the effect of ``v`` in
  alternative ``k`` on ``Pr(j)`` is the derivative of ``P_ij`` along a
  change of utility ``k`` at the rate ``b_v``: after ``clogit``
  ``b_v P_ij (1[j = k] - P_ik)`` (``margins, dydx(v)``: one row per outcome
  and alternative);
* a case-specific variable ``w`` with coefficients ``g_m`` by alternative
  (0 for the base) moves every utility at once.

``at=`` and the means
    ``at={'cost': 2}`` sets an alternative-specific variable in **one
    alternative at a time**, the others staying as observed, and reports one
    block per alternative: Stata's default after ``cmclogit``.
    ``alternative='simultaneous'`` sets it in all of them, as Stata's
    ``alternative(simultaneous)``, and ``alternative=<level>`` in that one.
    ``at={'cost': {'car': 3, 'bus': 1}}`` sets the named alternatives
    together. ``method='mem'`` evaluates at one representative case: each
    alternative-specific variable at its mean over the rows of its
    alternative and each case variable at its mean over cases, which is
    Stata's ``asclogit`` followed by ``estat mfx`` (its ``at()`` included).
    It is not ``margins, atmeans`` after ``cmclogit``, which holds one
    alternative at its means and averages over the others as observed.

Standard errors are delta method with the fit's covariance and a
five-point-stencil Jacobian in the coefficients.
"""

from __future__ import annotations

from itertools import product as itertools_product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import MethodIncompatibility
from ..regression._choice_design import _same
from ..regression._mprobit_predict import repeat_cases, wide_frame
from ._mprobit_margins import _MProbit, mprobit_state

__all__ = ["choice_margins", "choice_margins_at", "choice_state"]

_STENCIL = (
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
)
_Pair = Tuple[np.ndarray, np.ndarray]


def choice_state(result: Any) -> Optional[Dict[str, Any]]:
    """The stored design of a ``clogit(alt=...)``, ``nlogit`` or ``mprobit``
    fit, or None."""
    st = getattr(result, "_choice_state", None)
    return st if isinstance(st, dict) else mprobit_state(result)


# ---------------------------------------------------------------------------
# engines: average probabilities and effects on one frame, with Jacobians
# ---------------------------------------------------------------------------


class _Logit:
    """Conditional logit. ``frame`` is long and complete."""

    def __init__(self, st: Dict[str, Any], frame: pd.DataFrame) -> None:
        self.st = st
        self.levels = list(st["levels"])
        self.theta = np.asarray(st["theta"], dtype=float)
        self.V = np.asarray(st["vcov"], dtype=float)
        self.codes = pd.factorize(frame[st["group"]], sort=True)[0]
        self.n_cases = int(self.codes.max()) + 1
        self._design(frame)

    def _design(self, frame: pd.DataFrame) -> None:
        from ..regression._choice_design import build_choice_columns

        self.X, self.names = build_choice_columns(frame, self.st)
        self.alt_idx = np.array(
            [
                next(i for i, lev in enumerate(self.levels) if _same(a, lev))
                for a in frame[self.st["alt"]].to_numpy()
            ]
        )

    # -- the model ---------------------------------------------------------
    def probs(self, theta: np.ndarray) -> np.ndarray:
        eta = self.X @ theta
        top = np.full(self.n_cases, -np.inf)
        np.maximum.at(top, self.codes, eta)
        e = np.exp(eta - top[self.codes])
        den = np.bincount(self.codes, weights=e, minlength=self.n_cases)
        return np.asarray(e / den[self.codes])

    def direction(self, theta: np.ndarray, rate: np.ndarray) -> np.ndarray:
        """Change of each row's probability when the utilities move at
        ``rate``."""
        P = self.probs(theta)
        mean = np.bincount(self.codes, weights=P * rate, minlength=self.n_cases)
        return np.asarray(P * (rate - mean[self.codes]))

    # -- averages ----------------------------------------------------------
    def by_alt_mean(self, v: np.ndarray) -> np.ndarray:
        """Average of a row quantity over the rows of each alternative."""
        out = np.empty(len(self.levels))
        for j in range(len(self.levels)):
            m = self.alt_idx == j
            out[j] = v[m].mean() if m.any() else np.nan
        return out

    def _jacobian(self, f: Callable[[np.ndarray], np.ndarray]) -> _Pair:
        th = self.theta
        est = np.asarray(f(th), dtype=float)
        J = np.zeros((est.size, th.size))
        width = np.ones(th.size)
        width[: self.X.shape[1]] = np.max(np.abs(self.X), axis=0)
        for j in range(th.size):
            h = 1e-4 * max(1.0, abs(th[j])) / max(1.0, float(width[j]))
            acc = np.zeros(est.size)
            for s, c in _STENCIL:
                t = th.copy()
                t[j] += s * h
                acc += c * np.asarray(f(t), dtype=float)
            J[:, j] = acc / h
        return est, J

    def se(self, J: np.ndarray) -> np.ndarray:
        var = np.einsum("ij,jk,ik->i", J, self.V, J)
        return np.asarray(np.sqrt(np.clip(var, 0.0, None)))

    def prediction(self) -> _Pair:
        return self._jacobian(lambda th: self.by_alt_mean(self.probs(th)))

    def alt_effect(self, var: str, k: int) -> _Pair:
        col = self.names.index(var)
        in_k = (self.alt_idx == k).astype(float)
        return self._jacobian(
            lambda th: self.by_alt_mean(self.direction(th, th[col] * in_k))
        )

    def case_effect(self, var: str) -> _Pair:
        cols = [
            self.names.index(f"{lev}:{var}") if f"{lev}:{var}" in self.names else -1
            for lev in self.levels
        ]

        def f(th: np.ndarray) -> np.ndarray:
            g = np.array([th[c] if c >= 0 else 0.0 for c in cols])[self.alt_idx]
            return self.by_alt_mean(self.direction(th, g))

        return self._jacobian(f)


class _Nested(_Logit):
    """Nested logit: the same averages of its own probabilities."""

    def _design(self, frame: pd.DataFrame) -> None:
        from ..regression._nlogit_predict import nlogit_columns

        self.X, self.alt_idx = nlogit_columns(frame, self.st)
        self.names = list(self.st["names"])

    def _parts(self, theta: np.ndarray) -> Any:
        from ..regression._nlogit_predict import nlogit_parts

        return nlogit_parts(theta, self.X, self.alt_idx, self.codes, self.st)

    def probs(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self._parts(theta).prob)

    def direction(self, theta: np.ndarray, rate: np.ndarray) -> np.ndarray:
        from ..regression._nlogit_predict import nlogit_direction

        return nlogit_direction(self._parts(theta), rate, self.codes)


class _Job:
    """The evaluation frame of a fit and the engine that reads it."""

    def __init__(
        self,
        result: Any,
        data: Optional[pd.DataFrame],
        subset: Any,
        at: Optional[Dict[str, Any]],
        method: str,
        alternative: Any,
    ) -> None:
        st = choice_state(result)
        if st is None:
            raise MethodIncompatibility(
                "choice margins need a sp.clogit fit with alt= (the alternative "
                "column), which records the alternative of every row.",
                recovery_hint="Refit with sp.clogit(..., alt='<alternative column>').",
            )
        self.result, self.st = result, st
        self.mprobit = mprobit_state(result) is not None
        self.kind = "mprobit" if self.mprobit else str(st.get("model", "clogit(alt=)"))
        self.group = st["chid"] if self.mprobit else st["group"]
        self.levels: List[Any] = list(st["alts"] if self.mprobit else st["levels"])
        self.alt_vars, self.case_vars = list(st["alt_vars"]), list(st["case_vars"])
        self.known = self.alt_vars + self.case_vars
        if alternative is None:
            alternative = "simultaneous" if method == "mem" else "each"
        if alternative not in ("each", "simultaneous"):
            alternative = self.level(alternative, "alternative=")
        self.alternative = alternative
        self.at = self._check_at(dict(at or {}))
        plain = not self.at and method == "ame" and subset is None
        self.frame: Optional[pd.DataFrame] = None
        if not (self.mprobit and data is None and plain):
            self.frame = self._sample(data, subset)
            if method == "mem":
                self.frame = self._representative(self.frame)

    def level(self, value: Any, what: str) -> Any:
        hit = [lev for lev in self.levels if _same(value, lev)]
        if not hit:
            raise MethodIncompatibility(
                f"margins after {self.kind}: {what} {value!r} is not an "
                f"alternative; the alternatives are {self.levels}.",
                recovery_hint="alternative= takes 'each', 'simultaneous' or one "
                "of the alternatives.",
                diagnostics={"alternatives": list(self.levels)},
            )
        return hit[0]

    def _check_at(self, at: Dict[str, Any]) -> Dict[str, Any]:
        self.require(list(at), "at=")
        for v, value in at.items():
            if not isinstance(value, dict):
                continue
            if v in self.case_vars:
                raise MethodIncompatibility(
                    f"margins after {self.kind}: {v!r} is a case variable, with "
                    "one value per case; at= by alternative applies to "
                    f"{self.alt_vars}.",
                    recovery_hint=f"Write at={{{v!r}: <number>}}.",
                )
            at[v] = {self.level(a, f"at={v!r}:"): x for a, x in value.items()}
        return at

    def require(self, variables: Sequence[str], what: str) -> None:
        unknown = [v for v in variables if v not in self.known]
        if unknown:
            raise MethodIncompatibility(
                f"margins after {self.kind}: {what} {unknown} are neither "
                "alternative-specific regressors nor case variables of the fit.",
                recovery_hint=f"Variables: {self.known}.",
                diagnostics={"unknown": unknown, "available": self.known},
            )

    # -- frames ------------------------------------------------------------
    def _sample(self, data: Optional[pd.DataFrame], subset: Any) -> pd.DataFrame:
        from .margins import _apply_subset

        st = self.st
        frame = data if data is not None else st.get("frame")
        if self.mprobit and st.get("wide") and frame is not None:
            rows = wide_frame(frame, st)
            if subset is not None:
                rows, subset = _apply_subset(rows, frame, subset), None
            frame = repeat_cases(rows, st)
            st["wide"] = None  # the frame is in long form from here on
        if frame is None:
            raise MethodIncompatibility(
                f"margins after {self.kind} with at=, method='mem' or subset= "
                "needs the covariate values.",
                recovery_hint="Pass data=<the long estimation data>.",
            )
        need = [self.group, st["alt"]] + self.known
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise MethodIncompatibility(
                f"margins after {self.kind}: column(s) {missing} are not in data.",
                recovery_hint="Pass the long-format data the model was fitted on.",
                diagnostics={"missing": missing},
            )
        if self.mprobit:
            y = (getattr(self.result, "data_info", None) or {}).get("dependent_var")
            # rows the fit dropped; a case that loses a row is then refused
            # as incomplete, as at fit time
            kept = frame.dropna(subset=need + ([y] if y in frame.columns else []))
        else:
            kept = frame.dropna(subset=need)
            y = st["y"]
            # cases with exactly one chosen alternative, when y is there
            if y in kept.columns:
                pos = (kept[y] != 0).groupby(kept[self.group]).transform("sum")
                kept = kept.loc[pos.to_numpy() == 1]
        if subset is not None:
            kept = self._subset(_apply_subset(kept, frame, subset), kept)
        if kept.empty:
            raise MethodIncompatibility(
                f"margins after {self.kind}: no case left to average over.",
                recovery_hint="Pass the estimation data.",
            )
        return kept

    def _subset(self, part: pd.DataFrame, whole: pd.DataFrame) -> pd.DataFrame:
        sizes = whole.groupby(self.group).size()
        if (
            not part.groupby(self.group)
            .size()
            .eq(sizes.reindex(pd.unique(part[self.group])).sort_index())
            .all()
        ):
            raise MethodIncompatibility(
                f"margins after {self.kind}: subset= keeps some rows of a case "
                "and drops others; a probability needs the whole choice set.",
                recovery_hint="Select on a variable constant within the case.",
            )
        return part

    def _representative(self, frame: pd.DataFrame) -> pd.DataFrame:
        """One case, every variable at its mean (``estat mfx``)."""
        alt = frame[self.st["alt"]]
        case_means = (
            frame.drop_duplicates(self.group)[self.case_vars].astype(float).mean()
        )
        rows = []
        for lev in self.levels:
            rows_j = frame.loc[[_same(a, lev) for a in alt]]
            if rows_j.empty:
                continue
            row = {self.group: 0, self.st["alt"]: lev}
            row.update(
                {v: float(rows_j[v].astype(float).mean()) for v in self.alt_vars}
            )
            row.update({v: float(case_means[v]) for v in self.case_vars})
            rows.append(row)
        return pd.DataFrame(rows)

    def _set(self, at: Dict[str, Any], one: Any) -> pd.DataFrame:
        """``frame`` with ``at`` imposed; a scalar for an alternative-specific
        variable goes to alternative ``one`` only (everywhere when None)."""
        assert self.frame is not None
        out = self.frame.copy()
        alt = out[self.st["alt"]]
        for v, value in at.items():
            if isinstance(value, dict):
                targets = list(value.items())
            elif v in self.alt_vars and one is not None:
                targets = [(one, value)]
            else:
                out[v] = float(value)
                continue
            column = out[v].to_numpy(dtype=float).copy()
            for lev, x in targets:
                column[np.array([_same(a, lev) for a in alt])] = float(x)
            out[v] = column
        return out

    def scenarios(self, at: Dict[str, Any]) -> List[Tuple[Any, Any]]:
        """``(alternative whose value is set, engine)`` pairs."""
        if self.frame is None:
            return [(None, self._engine(None))]
        moves = any(
            v in self.alt_vars and not isinstance(x, dict) for v, x in at.items()
        )
        if moves and self.alternative == "each":
            return [(lev, self._engine(self._set(at, lev))) for lev in self.levels]
        one = None if self.alternative in ("each", "simultaneous") else self.alternative
        return [(None, self._engine(self._set(at, one) if at else self.frame))]

    def _engine(self, frame: Optional[pd.DataFrame]) -> Any:
        if self.mprobit:
            return _MProbit(self.result, self.st, frame)
        assert frame is not None
        cls = _Nested if self.st.get("model") == "nlogit" else _Logit
        return cls(self.st, frame)


def _rows(
    est: np.ndarray, se: np.ndarray, meta: List[Dict[str, Any]], alpha: float, col: str
) -> pd.DataFrame:
    crit = stats.norm.ppf(1 - alpha / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = est / se
    out = pd.DataFrame(meta)
    out[col] = est
    out["se"] = se
    out["z"] = z
    out["pvalue"] = 2 * stats.norm.sf(np.abs(z))
    out["ci_lower"] = est - crit * se
    out["ci_upper"] = est + crit * se
    return out


def choice_margins(
    result: Any,
    variables: Union[str, Sequence[str], None] = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    *,
    at: Optional[Dict[str, Any]] = None,
    method: str = "ame",
    alternative: Any = None,
    subset: Any = None,
) -> pd.DataFrame:
    """dy/dx by outcome and alternative.

    For an alternative-specific variable one row per (``outcome``,
    ``alternative``) pair, the effect on ``Pr(outcome)`` of the variable in
    ``alternative``; for a case variable one row per ``outcome``
    (``alternative`` is None unless ``at=`` sets one alternative at a time).
    Columns ``dy/dx``, ``se``, ``z``, ``pvalue``, ``ci_lower``,
    ``ci_upper``. ``variables=None`` is every variable of the model.
    """
    job = _Job(result, data, subset, at, method, alternative)
    if variables is None:
        names = list(job.known)
    else:
        names = [variables] if isinstance(variables, str) else list(variables)
    job.require(names, "variables=")
    scenarios = job.scenarios(job.at)
    single = job.alternative not in ("each", "simultaneous")
    pieces: List[pd.DataFrame] = []
    for var in names:
        if var in job.alt_vars:
            for k, lev in enumerate(job.levels):
                if single and lev != job.alternative:
                    continue
                engine = next(e for a, e in scenarios if a is None or a == lev)
                est, J = engine.alt_effect(var, k)
                meta = [
                    {"variable": var, "outcome": out, "alternative": lev}
                    for out in job.levels
                ]
                pieces.append(_rows(est, engine.se(J), meta, alpha, "dy/dx"))
            continue
        for label, engine in scenarios:
            est, J = engine.case_effect(var)
            meta = [
                {"variable": var, "outcome": out, "alternative": label}
                for out in job.levels
            ]
            pieces.append(_rows(est, engine.se(J), meta, alpha, "dy/dx"))
    out = pd.concat(pieces, ignore_index=True)
    out.attrs.update(_attrs(job, method))
    return out


def _attrs(job: _Job, method: str) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {
        "model": job.kind,
        "prediction_scale": "Pr(outcome chosen)",
        "method": method,
    }
    if job.frame is not None and method == "ame":
        attrs["n_cases"] = int(job.frame[job.group].nunique())
    if any(v in job.alt_vars for v in job.at):
        attrs["alternative"] = job.alternative
    return attrs


def choice_margins_at(
    result: Any,
    data: Optional[pd.DataFrame],
    at: Dict[str, Any],
    alpha: float = 0.05,
    contrast: Optional[str] = None,
    alternative: Any = None,
    subset: Any = None,
) -> pd.DataFrame:
    """Predictive margins of each alternative, over the grid of ``at``.

    One row per grid point, outcome and (when an alternative-specific
    variable is set in one alternative at a time) ``alternative``, with
    ``margin`` or, under ``contrast=``, the difference from the first or the
    previous point.
    """
    names = list(at)
    values = [
        [at[v]] if isinstance(at[v], dict) else list(np.atleast_1d(at[v]))
        for v in names
    ]
    grid = [dict(zip(names, point)) for point in itertools_product(*values)]
    if contrast is not None and len(grid) < 2:
        raise MethodIncompatibility(
            "margins_at after a choice model: a contrast needs at least two grid "
            "points.",
            recovery_hint="Give at= a list of at least two values.",
        )
    tables = []
    job = _Job(result, data, subset, grid[0], "ame", alternative)
    for point in grid:
        point = job._check_at(dict(point))
        blocks = []
        for label, engine in job.scenarios(point):
            est, J = engine.prediction()
            meta = [dict(point) for _ in job.levels]
            for row, out in zip(meta, job.levels):
                row["outcome"] = out
                if label is not None:
                    row["alternative"] = label
            blocks.append((meta, est, J, engine))
        tables.append(blocks)
    pieces = []
    for g, blocks in enumerate(tables):
        if contrast is not None and g == 0:
            continue
        ref = tables[0 if contrast == "first" else g - 1]
        for i, (meta, est, J, engine) in enumerate(blocks):
            if contrast is None:
                pieces.append(_rows(est, engine.se(J), meta, alpha, "margin"))
                continue
            _, est0, J0, _ = ref[i]
            versus = grid[0 if contrast == "first" else g - 1]
            for row in meta:
                row["versus"] = ", ".join(f"{v}={x}" for v, x in versus.items())
            pieces.append(_rows(est - est0, engine.se(J - J0), meta, alpha, "contrast"))
    out = pd.concat(pieces, ignore_index=True)
    job.at = dict(grid[0])
    out.attrs.update(_attrs(job, "ame"))
    return out
