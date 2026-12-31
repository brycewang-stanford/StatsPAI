"""Result object of the extended regression models, with treatment effects,
marginal effects and predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._complex_special import norm_mills, norm_pdf
from ._erm_core import ERMModel, _log_rectangle
from ._optim_helpers import se_from_vcov

_H = 1e-30


@dataclass
class MainDesign:
    """Rebuilds the outcome equation's design at other covariate values or
    another treatment level."""

    build: Callable[[pd.DataFrame], np.ndarray]
    frame: pd.DataFrame
    covariates: List[str]
    treatment: Optional[str]
    levels: List[Any]
    position: Optional[np.ndarray]  # each row's treatment level, 0..L-1
    interact: bool  # coefficients of each level
    shift: bool  # an indicator of each level but the first
    has_constant: bool
    keep: np.ndarray  # columns of the expanded design that were estimated

    def expand(self, X: np.ndarray, position: Optional[np.ndarray]) -> np.ndarray:
        """Add the treatment to a base design."""
        if position is None:
            return X[:, self.keep]
        L = len(self.levels)
        D = (position[:, None] == np.arange(L)[None, :]).astype(float)
        if self.interact:
            full = (D[:, :, None] * X[:, None, :]).reshape(X.shape[0], -1)
        else:
            full = X
        if self.shift:
            full = np.column_stack([full, D[:, 1:]])
        return np.asarray(full[:, self.keep])

    def at(
        self, frame: Optional[pd.DataFrame] = None, level: Optional[int] = None
    ) -> np.ndarray:
        X = self.build(self.frame if frame is None else frame)
        pos = self.position
        if level is not None:
            pos = np.full(X.shape[0], level)
        return self.expand(X, pos)


def _tilt(
    lo: List[np.ndarray],
    hi: List[np.ndarray],
    code: Tuple[str, ...],
    R: np.ndarray,
    logp: Any,
) -> Any:
    """Mean of the first standard normal coordinate given that the others
    fall in their cells (an inverse Mills ratio when there is one other)."""
    if not code:
        return 0.0
    if len(code) == 1:
        if code[0] == "l":
            m = norm_mills(-lo[0])
        elif code[0] == "u":
            m = -norm_mills(hi[0])
        else:
            m = (norm_pdf(lo[0]) - norm_pdf(hi[0])) * np.exp(-logp)
        return R[0, 1] * m
    # E(e0 | box) is the derivative of the log probability of the box as its
    # edges move against cov(e0, e): d/dt log Pr(e + t r0 in box) at t = 0
    h = 1e-5

    def moved(t: float) -> np.ndarray:
        a = [v - t * r for v, r in zip(lo, R[0, 1:])]
        b = [v - t * r for v, r in zip(hi, R[0, 1:])]
        return _log_rectangle(a, b, code, R[1:, 1:])

    return (moved(h) - moved(-h)) / (2.0 * h)


@dataclass
class ERMResult(ResultProtocolMixin):
    """Output of :func:`statspai.eregress`, :func:`statspai.eprobit`,
    :func:`statspai.eoprobit` and :func:`statspai.eintreg`.

    Attributes
    ----------
    params, std_errors : pd.Series
        Every parameter, named after Stata's ``e(b)``: ``"y:x1"`` (an
        equation's coefficient), ``"y:1.t#x1"`` and ``"y:1.t"`` (coefficient
        and intercept in treatment level 1), ``"/y:cut1"``, ``"/var(e.y)"``
        and ``"/corr(e.w,e.y)"``.
    vcov : pd.DataFrame
        Covariance of ``params``.
    loglik : float
        Log likelihood at the maximum.
    n_obs, n_selected : int
        Rows used, and rows with the outcome observed.
    equations : list of str
        The outcome first, then the selection, treatment and endogenous
        covariate equations.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, u, v = rng.normal(size=(3, 800))
    >>> w = z + u
    >>> df = pd.DataFrame({"y": 1 + 0.5 * w + 0.6 * u + v, "w": w, "z": z})
    >>> res = sp.eregress("y ~ 1", df, endogenous="w ~ z")
    >>> type(res).__name__, res.equations
    ('ERMResult', ['y', 'w'])
    >>> bool(abs(res.params["y:w"] - 0.5) < 0.15)
    True
    """

    command: str
    depvar: str
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    loglik: float
    n_obs: int
    n_selected: int
    equations: List[str]
    vce: str
    alpha: float
    converged: bool
    iterations: int
    model_info: Dict[str, Any] = field(default_factory=dict)
    _model: Any = field(default=None, repr=False)
    _theta: Any = field(default=None, repr=False)
    _V: Any = field(default=None, repr=False)
    _bread: Any = field(default=None, repr=False)
    _main: Any = field(default=None, repr=False)
    _clusters: Any = field(default=None, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("roodman2011fitting",)

    # ------------------------------------------------------------------
    @property
    def method(self) -> str:
        return f"Extended regression model ({self.command})"

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    @property
    def aic(self) -> float:
        return -2.0 * self.loglik + 2.0 * len(self.params)

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + float(np.log(self.n_obs)) * len(self.params)

    @property
    def pvalues(self) -> pd.Series:
        return self.tidy().set_index("name")["p_value"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter: ``equation``, ``term``, estimate, standard
        error, z, p-value and interval. Variance intervals are on the log
        scale and correlation intervals on Fisher's z scale, as Stata's."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        crit = float(stats.norm.ppf(0.5 + level / 2.0))
        rows = []
        for name in self.params.index:
            b, s = float(self.params[name]), float(self.std_errors[name])
            z = b / s if s > 0 else np.nan
            p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
            if name.startswith("/var("):
                half = crit * s / b
                lo, hi, z, p = b * np.exp(-half), b * np.exp(half), np.nan, np.nan
                eq, term = "variance", name[1:]
            elif name.startswith("/corr("):
                half = crit * s / (1.0 - b * b)
                lo, hi = np.tanh(np.arctanh(b) - half), np.tanh(np.arctanh(b) + half)
                eq, term = "correlation", name[1:]
            else:
                lo, hi = b - crit * s, b + crit * s
                if name.startswith("/"):
                    z = p = np.nan
                eq, term = name.lstrip("/").split(":", 1)
            rows.append(
                {
                    "name": name,
                    "equation": eq,
                    "term": term,
                    "estimate": b,
                    "std_error": s,
                    "statistic": z,
                    "p_value": p,
                    "conf_low": float(lo),
                    "conf_high": float(hi),
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        t = self.tidy()
        pct = f"{100 * (1 - self.alpha):g}"
        rule = "-" * 78
        lines = [
            f"{self.method}",
            "=" * 78,
            f"  Observations : {self.n_obs}"
            + (
                f"   (selected {self.n_selected})"
                if self.n_selected != self.n_obs
                else ""
            ),
            f"  Log likelihood : {self.loglik:.4f}   Std. err.: {self.vce}",
        ]
        for eq in dict.fromkeys(t["equation"]):
            block = t[t["equation"] == eq].set_index("term")[
                ["estimate", "std_error", "statistic", "p_value"]
                + ["conf_low", "conf_high"]
            ]
            block.index.name = None
            lines += [rule, f"  {eq}", rule]
            lines.append(block.to_string(float_format=lambda v: f"{v: .6g}", na_rep=""))
        lines += [rule, f"  {pct}% confidence intervals", rule]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<ERMResult {self.command}, equations={self.equations}, "
            f"n={self.n_obs}, ll={self.loglik:.4f}>"
        )

    # ------------------------------------------------------------------
    # structural predictions
    # ------------------------------------------------------------------
    def _parts(self, theta: np.ndarray) -> Tuple[Any, ...]:
        """Covariance pieces of the outcome error given the errors of the
        continuous endogenous covariates."""
        m: ERMModel = self._model
        eta, anc = m.index(theta)
        C = [k for k, e in enumerate(m.eqs) if k > 0 and e.kind == "linear"]
        r = (
            np.column_stack([m.eqs[k].y - eta[:, k] for k in C])
            if C
            else np.zeros((m.n, 0))
        )
        return m, eta, anc, C, r

    def _conditional(
        self, S: np.ndarray, C: List[int], r: np.ndarray, on: List[int]
    ) -> Tuple[Any, np.ndarray]:
        """Mean shift (``n x len(on)``) and covariance of the errors ``on``
        given the observed errors ``r`` of the equations ``C``."""
        V = S[np.ix_(on, on)]
        if not C:
            return np.zeros((r.shape[0], len(on))), V
        B = np.linalg.solve(S[np.ix_(C, C)], S[np.ix_(C, on)])
        return r @ B, V - S[np.ix_(on, C)] @ B

    def _treat_eq(self) -> Optional[int]:
        pos = self.model_info.get("treatment_equation")
        return None if pos is None else int(pos)

    def _discrete(self, treatment: bool) -> List[int]:
        """Binary and ordinal endogenous covariates, with the endogenous
        treatment if asked; the selection equation is never among them."""
        m: ERMModel = self._model
        skip = {0} | ({1} if self.model_info.get("select") else set())
        te = self._treat_eq()
        if te is not None and not treatment:
            skip.add(te)
        return [k for k, e in enumerate(m.eqs) if k not in skip and e.kind != "linear"]

    def _given(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        level: Optional[int],
        D: Optional[List[int]],
    ) -> np.ndarray:
        """Mean (or category probabilities) of the outcome at the design
        ``X`` given the errors of the continuous endogenous covariates and
        the observed cells of the discrete equations ``D``. ``D=None`` gives
        the mean without conditioning on anything. ``level`` is the
        treatment level of the outcome's error covariance and cutpoints;
        ``None`` means each row's own."""
        m, eta, anc, C, r = self._parts(theta)
        xb = X @ theta[m.beta[0]]
        if D is None:
            C, r, D = [], np.zeros((m.n, 0)), []
        own: np.ndarray = (
            self._main.position
            if level is None and self._main.position is not None
            else np.full(m.n, level or 0)
        )
        # groups with one covariance and one pattern of open-ended cells
        kinds = [
            np.where(m.eqs[k].y == 0, "u", np.where(m.eqs[k].y == J_, "l", "b"))
            for k, J_ in ((k, max(m.eqs[k].n_cuts, 1)) for k in D)
        ]
        keys = np.array(
            [
                f"{g}|" + "".join(row)
                for g, row in zip(own, np.array(kinds).reshape(len(D), m.n).T)
            ]
        )
        out: Any = None
        for key in np.unique(keys):
            rows = np.flatnonzero(keys == key)
            g, code = int(key.split("|")[0]), tuple(key.split("|")[1])
            S = m.sigma(anc, g if m.n_reg > 1 else 0)
            shift, V = self._conditional(S, C, r, [0] + D)
            cells = []
            for pos, k in enumerate(D, start=1):
                lo, hi = m.bounds(k, rows, anc)
                mean, sd = eta[rows, k] + shift[rows, pos], np.sqrt(V[pos, pos])
                cells.append(((lo - mean) / sd, (hi - mean) / sd))
            val = self._one_cell(
                xb[rows] + shift[rows, 0], V, cells, code, self._cut_row(anc, g)
            )
            if out is None:
                out = np.zeros((m.n, val.shape[1]), dtype=val.dtype)
            out[rows] = val
        return np.asarray(out)

    def _one_cell(
        self,
        xb: np.ndarray,
        V: np.ndarray,
        cells: List[Tuple[np.ndarray, np.ndarray]],
        code: Tuple[str, ...],
        cuts: np.ndarray,
    ) -> np.ndarray:
        """:meth:`_given` for rows that share ``V`` and ``code``."""
        sd = np.sqrt(np.diag(V))
        R = V / np.outer(sd, sd)
        kind = self._model.eqs[0].kind
        lo, hi = [c[0] for c in cells], [c[1] for c in cells]
        logp: Any = _log_rectangle(lo, hi, code, R[1:, 1:]) if cells else 0.0
        if kind in ("linear", "interval"):
            return np.asarray((xb + sd[0] * _tilt(lo, hi, code, R, logp))[:, None])
        if kind == "probit":
            limits = [(-xb / sd[0], -xb / sd[0], "l")]
        else:
            ends = [(c - xb) / sd[0] for c in cuts]
            limits = [(ends[0], ends[0], "u")]
            limits += [(a, b, "b") for a, b in zip(ends[:-1], ends[1:])]
            limits += [(ends[-1], ends[-1], "l")]
        cols = [
            np.exp(_log_rectangle([a] + lo, [b] + hi, (c,) + code, R) - logp)
            for a, b, c in limits
        ]
        return np.column_stack(cols)

    def _cut_row(self, anc: np.ndarray, level: int) -> np.ndarray:
        m: ERMModel = self._model
        e = m.eqs[0]
        if e.kind != "oprobit":
            return np.zeros(0)
        first = m._where[("cut", 0, 0, 0)]
        first += 0 if e.cut_group is None else level * e.n_cuts
        return np.asarray(anc[first : first + e.n_cuts])

    # ------------------------------------------------------------------
    def _delta(
        self,
        f: Callable[[np.ndarray], np.ndarray],
        rowwise: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
        unconditional: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate and covariance of ``f``. ``rowwise`` gives each row's
        contribution and weight, for the sampling variation of the
        covariates."""
        theta = self._theta
        est = np.real(f(theta.astype(complex)))
        J = np.empty((est.size, theta.size))
        for k in range(theta.size):
            tc = theta.astype(complex)
            tc[k] += 1j * _H
            J[:, k] = np.imag(f(tc)) / _H
        if not unconditional:
            return est, J @ self._V @ J.T
        m: ERMModel = self._model
        vals, wt = rowwise(theta)
        infl = wt[:, None] * (np.real(vals) - est) / wt.sum()
        infl = infl + (m.w[:, None] * m.scores(theta)) @ self._bread @ J.T
        if self._clusters is not None:
            codes = pd.factorize(pd.Series(self._clusters))[0]
            G = int(codes.max()) + 1
            agg = np.zeros((G, est.size))
            np.add.at(agg, codes, infl)
            return est, G / (G - 1.0) * agg.T @ agg
        if self.model_info.get("weights_as") == "sampling":
            n, meat = float(m.n), infl.T @ infl
        else:  # frequency weights repeat the row
            n = float(m.w.sum())
            each = infl[m.w > 0] / np.sqrt(m.w[m.w > 0])[:, None]
            meat = each.T @ each
        return est, n / (n - 1.0) * meat

    def _labels(self) -> List[Any]:
        e = self._model.eqs[0]
        return list(e.levels) if e.kind == "oprobit" else [None]

    def _table(
        self, est: np.ndarray, V: np.ndarray, index: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        se = se_from_vcov(V)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = est / se
        out = pd.DataFrame(index)
        out["estimate"], out["std_error"], out["statistic"] = est, se, z
        out["p_value"] = 2.0 * stats.norm.sf(np.abs(z))
        out["conf_low"], out["conf_high"] = est - crit * se, est + crit * se
        if "outcome" in out and out["outcome"].isna().all():
            out = out.drop(columns="outcome")
        return out

    def teffects(
        self, stat: str = "ate", *, treated: Any = None, vce: Optional[str] = None
    ) -> pd.DataFrame:
        """Treatment effects (Stata ``estat teffects``).

        Parameters
        ----------
        stat : {"ate", "atet", "pomean"}, default "ate"
            Average treatment effect of each level against the first,
            average effect on those who received that level, or the
            potential-outcome means. For ``eprobit`` and ``eoprobit`` they
            are probabilities.
        treated : optional
            The treatment level whose recipients ``"atet"`` averages over,
            by default the first one after the control level (Stata's
            default; ``subpop()`` changes it there).
        vce : {"delta", "unconditional"}, optional
            ``"delta"`` holds the covariates fixed; ``"unconditional"`` adds
            their sampling variation. The default follows the fit, as in
            Stata: unconditional after a robust or cluster covariance,
            delta otherwise.

        Returns
        -------
        pd.DataFrame
            One row per level (and outcome category).
        """
        key = str(stat).lower()
        if key not in ("ate", "atet", "pomean"):
            raise MethodIncompatibility(
                f"{self.command}.teffects: stat must be 'ate', 'atet' or "
                f"'pomean'; got {stat!r}.",
                recovery_hint="Use one of the three.",
            )
        main: MainDesign = self._main
        if main.treatment is None:
            raise MethodIncompatibility(
                f"{self.command}.teffects: the model has no treatment.",
                recovery_hint="Fit it with entreat= or extreat=.",
            )
        how = vce or ("delta" if self.vce == "oim" else "unconditional")
        if how not in ("delta", "unconditional"):
            raise MethodIncompatibility(
                f"{self.command}.teffects: vce must be 'delta' or "
                f"'unconditional'; got {vce!r}.",
                recovery_hint="Use one of the two.",
            )
        if how == "unconditional" and self.vce == "oim":
            raise MethodIncompatibility(
                f"{self.command}.teffects: unconditional standard errors need a "
                "robust or cluster covariance.",
                recovery_hint="Refit with vce='robust'.",
            )
        if treated is None:
            who_t = 1
        elif key == "atet" and treated in main.levels[1:]:
            who_t = main.levels.index(treated)
        else:
            raise MethodIncompatibility(
                f"{self.command}.teffects: treated={treated!r} goes with "
                "stat='atet' and names a level other than the control.",
                recovery_hint=f"Use one of {main.levels[1:]}.",
            )
        L = len(main.levels)
        X = [main.at(level=k) for k in range(L)]
        w = self._model.w
        assert main.position is not None
        pos: np.ndarray = main.position
        ests, rows_out = [], []
        outs = self._labels()
        t = main.treatment
        all_rows = np.ones(len(w), dtype=bool)

        def effect(
            theta: np.ndarray, k: int, rows: np.ndarray, treated: bool
        ) -> np.ndarray:
            D = self._discrete(treated)
            diff = self._given(theta, X[k], k, D) - self._given(theta, X[0], 0, D)
            return np.asarray(diff[rows])

        jobs: List[Tuple[int, np.ndarray, bool, str]] = []
        if key == "pomean":
            jobs = [(k, all_rows, False, f"{main.levels[k]}.{t}") for k in range(L)]
        else:
            for k in range(1, L):
                rows = all_rows if key == "ate" else pos == who_t
                jobs.append(
                    (
                        k,
                        rows,
                        key == "atet",
                        f"{main.levels[k]} vs {main.levels[0]}",
                    )
                )

        def value(theta: np.ndarray, job: Tuple[int, np.ndarray, bool, str]) -> Any:
            k, rows, treated, _ = job
            if key == "pomean":
                return self._given(theta, X[k], k, self._discrete(False))
            return effect(theta, k, rows, treated)

        def total(theta: np.ndarray) -> np.ndarray:
            parts = []
            for job in jobs:
                wt = w[job[1]]
                parts.append(wt @ value(theta, job) / wt.sum())
            return np.concatenate(parts)

        def rowwise(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            est = np.real(total(theta))
            J_ = len(outs)
            full = np.tile(est, (len(w), 1))
            for i, job in enumerate(jobs):
                full[job[1], i * J_ : (i + 1) * J_] = np.real(value(theta, job))
            rows = jobs[0][1]
            return full, np.where(rows, w, 0.0)

        est, V = self._delta(total, rowwise, how == "unconditional")
        for _, _, _, label in jobs:
            for o in outs:
                rows_out.append({"stat": key, "level": label, "outcome": o})
        ests.append(est)
        return self._table(est, V, rows_out)

    # ------------------------------------------------------------------
    def margins(
        self,
        dydx: Optional[Union[str, Sequence[str]]] = None,
        *,
        predict: str = "asf",
        vce: Optional[str] = None,
    ) -> pd.DataFrame:
        """Average prediction, or average marginal effects of covariates.

        Parameters
        ----------
        dydx : str or list of str, optional
            Covariates of the outcome equation, ``"*"`` for all. A column
            that enters as a factor, or a bool, gives discrete changes from
            its first level. Omitted, the average prediction is returned.
        predict : {"asf", "fix", "xb"}, default "asf"
            ``"asf"``: Stata's default after these commands, the average
            structural function, which conditions on what the row's
            endogenous covariates and endogenous treatment reveal about the
            outcome error, and holds that fixed as covariates move.
            ``"fix"``: without that conditioning (Stata
            ``predict(pr fix(w))``), so ``Phi(x'b)`` after ``eprobit``.
            ``"xb"``: the linear index.
        vce : {"delta", "unconditional"}, optional
            See :meth:`teffects`; the default here is ``"delta"``.

        Returns
        -------
        pd.DataFrame
        """
        main: MainDesign = self._main
        kind = str(predict).lower()
        if kind not in ("asf", "fix", "xb"):
            raise MethodIncompatibility(
                f"{self.command}.margins: predict must be 'asf', 'fix' or 'xb'; "
                f"got {predict!r}.",
                recovery_hint="Use one of the three.",
            )
        how = vce or "delta"
        if how not in ("delta", "unconditional") or (
            how == "unconditional" and self.vce == "oim"
        ):
            raise MethodIncompatibility(
                f"{self.command}.margins: vce={vce!r} is not available here.",
                recovery_hint="Use 'delta', or refit with vce='robust' for "
                "'unconditional'.",
            )
        if dydx is None:
            jobs = [("_cons", main.at(), None, 1.0)]
        else:
            if isinstance(dydx, str):
                names = main.covariates if dydx in ("*", "all") else [dydx]
            else:
                names = list(dydx)
            lost = [v for v in names if v not in main.covariates]
            if lost:
                raise ColumnNotFound(
                    f"{self.command}.margins: {lost} are not covariates of the "
                    "outcome equation.",
                    recovery_hint=f"Use one of {main.covariates}, or '*'; "
                    "teffects() gives the effects of the treatment.",
                )
            jobs = []
            for v in names:
                jobs += self._contrasts(v)
        outs = [None] if kind == "xb" else self._labels()
        w = self._model.w
        wn = w / w.sum()

        def one(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
            if kind == "xb":
                return np.asarray((X @ theta[self._model.beta[0]])[:, None])
            return self._given(
                theta, X, None, None if kind == "fix" else self._discrete(True)
            )

        def rows_of(theta: np.ndarray) -> np.ndarray:
            cols = []
            for _, up, dn, div in jobs:
                val = one(theta, up)
                if dn is not None:
                    val = (val - one(theta, dn)) / div
                cols.append(val)
            return np.hstack(cols)

        est, V = self._delta(
            lambda t: wn @ rows_of(t), lambda t: (rows_of(t), w), how == "unconditional"
        )
        index = [{"term": lab, "outcome": o} for lab, _, _, _ in jobs for o in outs]
        return self._table(est, V, index)

    def _contrasts(self, name: str) -> List[Tuple[str, np.ndarray, Any, float]]:
        from ._fmm_margins import _is_factor

        main: MainDesign = self._main
        frame, col = main.frame, main.frame[name]
        # a binary or ordinal endogenous covariate moves between its levels
        discrete = {m.name for m in self._model.eqs[1:] if m.kind != "linear"}
        if name in discrete or _is_factor(
            str(self.model_info.get("formula", "")), name, col
        ):
            lev = sorted(col.dropna().unique())
            base = main.at(frame.assign(**{name: lev[0]}))
            return [
                (f"{name}={v}", main.at(frame.assign(**{name: v})), base, 1.0)
                for v in lev[1:]
            ]
        x = col.astype(float)
        h = 1e-5 * max(float(x.abs().max()), 1e-3)
        return [
            (
                name,
                main.at(frame.assign(**{name: x + h})),
                main.at(frame.assign(**{name: x - h})),
                2.0 * h,
            )
        ]

    def predict(self, type: str = "asf") -> pd.DataFrame:
        """Predictions for the estimation rows.

        Parameters
        ----------
        type : {"asf", "fix", "xb"}, default "asf"
            As in :meth:`margins`. A linear outcome gives its mean, a probit
            one the probability of success, an ordered one the probability
            of each category.
        """
        key = str(type).lower()
        main: MainDesign = self._main
        if key == "xb":
            vals = (main.at() @ self._theta[self._model.beta[0]])[:, None]
            return pd.DataFrame(vals, index=main.frame.index, columns=["xb"])
        if key not in ("asf", "fix"):
            raise MethodIncompatibility(
                f"{self.command}.predict: type must be 'asf', 'fix' or 'xb'; "
                f"got {type!r}.",
                recovery_hint="Use one of the three.",
            )
        D = None if key == "fix" else self._discrete(True)
        vals = self._given(self._theta, main.at(), None, D)
        outs = self._labels()
        names: List[Any] = ["prediction"] if outs == [None] else outs
        return pd.DataFrame(vals, index=main.frame.index, columns=names)
