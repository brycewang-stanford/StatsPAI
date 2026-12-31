"""Result object of :func:`statspai.gvar`."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["GVARResult"]

_KINDS = ("unit", "global")
_COVS = ("full", "block")


def _choice(value: Any, allowed: Tuple[str, ...], name: str, who: str) -> None:
    if value not in allowed:
        raise MethodIncompatibility(
            f"GVARResult.{who}: {name} must be one of {list(allowed)}, got "
            f"{value!r}.",
            recovery_hint=f"{name}={allowed[0]!r} is the default.",
        )


class GVARResult(ResultProtocolMixin):
    """Global VAR fitted by :func:`statspai.gvar`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        Least squares by unit, indexed ``'<unit>.<variable>:<term>'`` with
        terms ``L1.<v>`` (own lags), ``<v>*`` and ``L1.<v>*`` (foreign
        variables), ``_cons`` and ``_trend``.
    G0, G : numpy.ndarray and list of numpy.ndarray
        Stacked system ``G0 x_t = a + sum G[l-1] x_{t-l} + u_t``.
    F : list of numpy.ndarray
        Reduced form ``G0^{-1} G[l-1]``.
    sigma_u : pandas.DataFrame
        Covariance of the unit innovations, divisor the number of rows.
    max_root : float
        Largest modulus of the eigenvalues of the global companion matrix.
    columns : list of (unit, variable)
        Order of the global vector.
    residuals : pandas.DataFrame

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> long = pd.DataFrame({"c": np.tile(list("ABC"), 100),
    ...     "t": np.repeat(np.arange(100), 3), "y": rng.normal(size=300)})
    >>> w = pd.DataFrame(0.5 * (1 - np.eye(3)), list("ABC"), list("ABC"))
    >>> fit = sp.gvar(long, ["y"], w, id="c", time="t", foreign={"A": []})
    >>> fit.unit_table("A").shape
    (2, 4)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "pesaran2004modeling",
        "dees2007exploring",
    )

    def __init__(self, **f: Any) -> None:
        self._X: np.ndarray = f["data"]
        self._est = f["est"]
        self._specs = f["specs"]
        self.periods: pd.Index = f["periods"]
        self.columns: List[Tuple[Any, str]] = f["columns"]
        self.variables: List[str] = f["variables"]
        self.units: List[Any] = f["units"]
        self.n_lags: int = f["n_lags"]
        self.trend: str = f["trend"]
        self.alpha: float = f["alpha"]
        self.weights: pd.DataFrame = f["weights"]
        est = self._est
        self.n_obs: int = est.resid.shape[0]
        labels = pd.MultiIndex.from_tuples(self.columns, names=["unit", "variable"])
        self._labels = labels
        self.G0: np.ndarray = est.G0
        self.G: List[np.ndarray] = list(est.G)
        self.F: List[np.ndarray] = [np.linalg.solve(est.G0, g) for g in est.G]
        self.residuals = pd.DataFrame(
            est.resid, index=self.periods[self.n_lags :], columns=labels
        )
        S = est.resid.T @ est.resid / self.n_obs
        self.sigma_u = pd.DataFrame(S, index=labels, columns=labels)
        n, L = len(self.columns), self.n_lags
        comp = np.zeros((n * L, n * L))
        comp[:n] = np.hstack(self.F)
        comp[n:, :-n] = np.eye(n * (L - 1))
        self.eigenvalues: np.ndarray = np.linalg.eigvals(comp)
        self.max_root: float = float(np.abs(self.eigenvalues).max())
        par, se = {}, {}
        for s, B, bread in zip(self._specs, est.coefs, est.bread):
            for e, pos in enumerate(s.own):
                v = np.sqrt(S[pos, pos] * np.diag(bread))
                for r, term in enumerate(self._terms(s)):
                    key = f"{s.unit}.{self.columns[pos][1]}:{term}"
                    par[key], se[key] = float(B[r, e]), float(v[r])
        self.params = pd.Series(par)
        self.std_errors = pd.Series(se)

    # --------------------------------------------------------- unit models
    def _terms(self, s: Any) -> List[str]:
        own = [str(self.columns[j][1]) for j in s.own]
        out = [f"L{lag}.{v}" for lag in range(1, s.p + 1) for v in own]
        if s.star:
            out += [
                f"{v}*" if lag == 0 else f"L{lag}.{v}*"
                for lag in range(s.q + 1)
                for v in s.star
            ]
        return out + {"c": ["_cons"], "ct": ["_cons", "_trend"], "n": []}[self.trend]

    @property
    def tvalues(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        """Normal reference, as for :func:`statspai.var`."""
        return pd.Series(
            2.0 * stats.norm.sf(np.abs(self.tvalues)), index=self.params.index
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per coefficient; ``conf_level`` defaults to ``1 - alpha``."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        z = stats.norm.ppf(0.5 + level / 2.0)
        return pd.DataFrame(
            {
                "term": self.params.index,
                "estimate": self.params.to_numpy(),
                "std_error": self.std_errors.to_numpy(),
                "statistic": self.tvalues.to_numpy(),
                "p_value": self.pvalues.to_numpy(),
                "conf_low": (self.params - z * self.std_errors).to_numpy(),
                "conf_high": (self.params + z * self.std_errors).to_numpy(),
            }
        )

    def unit_table(self, unit: Any) -> pd.DataFrame:
        """Coefficients of one unit: ``coef``, ``se``, ``z``, ``p`` by
        equation and term."""
        if unit not in self.units:
            raise MethodIncompatibility(
                f"GVARResult.unit_table: {unit!r} is not a unit.",
                recovery_hint=f"One of {self.units}.",
            )
        keys = [k for k in self.params.index if k.startswith(f"{unit}.")]
        idx = pd.MultiIndex.from_tuples(
            [tuple(k[len(f"{unit}.") :].split(":", 1)) for k in keys],
            names=["equation", "term"],
        )
        return pd.DataFrame(
            {
                "coef": self.params[keys].to_numpy(),
                "se": self.std_errors[keys].to_numpy(),
                "z": self.tvalues[keys].to_numpy(),
                "p": self.pvalues[keys].to_numpy(),
            },
            index=idx,
        )

    def foreign_variables(self, unit: Any) -> pd.DataFrame:
        """The series ``x*`` of one unit."""
        s = self._specs[self.units.index(unit)]
        return pd.DataFrame(
            self._X @ s.link.T, index=self.periods, columns=[f"{v}*" for v in s.star]
        )

    def weak_exogeneity(
        self,
        relations: Optional[Mapping[Any, Any]] = None,
        *,
        lags: int = 1,
    ) -> pd.DataFrame:
        """F tests that each foreign variable does not react to the unit.

        Parameters
        ----------
        relations : dict, optional
            ``{unit: {term: weight}}`` or a list of such dicts: the long-run
            relations of a unit over its variables ``'<v>'`` and foreign
            variables ``'<v>*'``. The test is then the one for an
            error-correction model: ``d x*_t`` on a constant, ``lags`` lags
            of ``d x`` and ``d x*`` and the relations at ``t - 1``, F test
            on the relations. Without it, the levels version: ``x*_t`` on a
            constant, ``lags`` lags of ``x*`` and of ``x``, F test on the
            lags of ``x`` (no feedback at all, a stronger condition).
        lags : int, default 1

        Returns
        -------
        pandas.DataFrame
            ``unit``, ``variable``, ``F``, ``df1``, ``df2``, ``pvalue``.
        """
        rows = []
        for s in self._specs:
            if not s.star or (relations is not None and s.unit not in relations):
                continue
            x, z = self._X[:, s.own], self._X @ s.link.T
            T = len(x)
            if relations is None:
                Y = z[lags:]
                keep = [z[lags - j : T - j] for j in range(1, lags + 1)]
                test = [x[lags - j : T - j] for j in range(1, lags + 1)]
            else:
                terms = [str(self.columns[j][1]) for j in s.own]
                terms += [f"{v}*" for v in s.star]
                given = relations[s.unit]
                given = [given] if isinstance(given, Mapping) else list(given)
                unknown = [k for r in given for k in r if k not in terms]
                if unknown:
                    raise MethodIncompatibility(
                        f"GVARResult.weak_exogeneity: {unknown} are not terms of "
                        f"unit {s.unit!r}.",
                        recovery_hint=f"Terms are {terms}.",
                    )
                beta = np.array([[float(r.get(t, 0.0)) for t in terms] for r in given])
                ec = np.hstack([x, z]) @ beta.T
                dx, dz = np.diff(x, axis=0), np.diff(z, axis=0)
                n = len(dx)
                Y = dz[lags:]
                keep = [dz[lags - j : n - j] for j in range(1, lags + 1)]
                keep += [dx[lags - j : n - j] for j in range(1, lags + 1)]
                test = [ec[lags:n]]
            base = np.hstack([np.ones((len(Y), 1))] + keep)
            full = np.hstack([base] + test)
            df1 = full.shape[1] - base.shape[1]
            df2 = len(Y) - full.shape[1]
            if df2 < 1:
                raise DataInsufficient(
                    f"GVARResult.weak_exogeneity: too few periods for lags={lags}.",
                    recovery_hint="Lower lags.",
                )
            rss = [
                ((Y - D @ _lstsq(D, Y, rcond=None)[0]) ** 2).sum(axis=0)
                for D in (base, full)
            ]
            F = (rss[0] - rss[1]) / df1 / (rss[1] / df2)
            for v, f in zip(s.star, F):
                pv = float(stats.f.sf(f, df1, df2))
                rows.append((s.unit, f"{v}*", float(f), df1, df2, pv))
        return pd.DataFrame(
            rows, columns=["unit", "variable", "F", "df1", "df2", "pvalue"]
        )

    # ------------------------------------------------------- global system
    def _ma(self, F: List[np.ndarray], periods: int) -> np.ndarray:
        n = len(self.columns)
        C = np.zeros((periods + 1, n, n))
        C[0] = np.eye(n)
        for h in range(1, periods + 1):
            for j in range(1, min(h, len(F)) + 1):
                C[h] += F[j - 1] @ C[h - j]
        return C

    def _sigma(self, covariance: str, resid: Optional[np.ndarray] = None) -> np.ndarray:
        e = self._est.resid if resid is None else resid
        S = e.T @ e / e.shape[0]
        if covariance == "block":
            mask = np.zeros_like(S)
            for s in self._specs:
                mask[np.ix_(s.own, s.own)] = 1.0
            S = S * mask
        return np.asarray(S)

    def _shock(self, shock: Any) -> np.ndarray:
        items = shock if isinstance(shock, Mapping) else {tuple(shock): 1.0}
        s = np.zeros(len(self.columns))
        for key, w in items.items():
            if tuple(key) not in self.columns:
                raise MethodIncompatibility(
                    f"GVARResult: {key!r} is not in the global vector.",
                    recovery_hint="A shock is a pair (unit, variable), e.g. "
                    f"{self.columns[0]!r}, or a dict of pairs and weights.",
                )
            s[self.columns.index(tuple(key))] += float(w)
        return s

    def _girf(
        self, est: Any, s: np.ndarray, periods: int, kind: str, covariance: str
    ) -> np.ndarray:
        F = [np.linalg.solve(est.G0, g) for g in est.G]
        S = self._sigma(covariance, est.resid)
        G0i = np.linalg.inv(est.G0)
        if kind == "unit":
            impact = G0i @ S @ s / np.sqrt(s @ S @ s)
        else:
            omega = G0i @ S @ G0i.T
            impact = omega @ s / np.sqrt(s @ omega @ s)
        return np.asarray(self._ma(F, periods) @ impact)

    def girf(
        self,
        shock: Any,
        periods: int = 20,
        *,
        innovation: str = "unit",
        covariance: str = "full",
        reps: int = 0,
        seed: Optional[int] = None,
        alpha: Optional[float] = None,
    ) -> pd.DataFrame:
        """Generalised impulse responses of every variable of every unit to
        a shock of one standard error.

        Parameters
        ----------
        shock : (unit, variable) or dict
            A pair, or ``{(unit, variable): weight}`` for a regional or
            global shock.
        periods : int, default 20
        innovation : {'unit', 'global'}, default 'unit'
            Shock the innovation ``u`` of the unit model (Dees, di Mauro,
            Pesaran and Smith), or that of the reduced form ``G0^{-1} u``.
            They coincide for a dominant unit and ``covariance='block'``.
        covariance : {'full', 'block'}, default 'full'
            Estimated covariance of ``u``, or the same with zeros between
            units.
        reps : int, default 0
            Bootstrap replications for percentile bands: whole rows of
            residuals are resampled, the system is simulated from the first
            observed lags and every unit model is estimated again.
        seed : int, optional
        alpha : float, optional
            Level of the bands; default that of the fit.

        Returns
        -------
        pandas.DataFrame
            ``unit``, ``variable``, ``period``, ``girf`` and, with
            ``reps``, ``lower`` and ``upper``.

        References
        ----------
        [@pesaran1998generalized]
        """
        _choice(innovation, _KINDS, "innovation", "girf")
        _choice(covariance, _COVS, "covariance", "girf")
        s = self._shock(shock)
        path = self._girf(self._est, s, periods, innovation, covariance)
        extra = {}
        if reps:
            if reps < 20:
                raise MethodIncompatibility(
                    f"GVARResult.girf: reps={reps} is too few for bands.",
                    recovery_hint="reps=500 or more.",
                )
            level = self.alpha if alpha is None else float(alpha)
            draws = np.array(
                [
                    self._girf(est, s, periods, innovation, covariance)
                    for est in self._bootstrap(int(reps), seed)
                ]
            )
            extra["lower"] = np.quantile(draws, level / 2.0, axis=0)
            extra["upper"] = np.quantile(draws, 1.0 - level / 2.0, axis=0)
        rows = []
        for j, (u, v) in enumerate(self.columns):
            for h in range(periods + 1):
                row = {"unit": u, "variable": v, "period": h, "girf": path[h, j]}
                row.update({k: e[h, j] for k, e in extra.items()})
                rows.append(row)
        return pd.DataFrame(rows)

    def _bootstrap(self, reps: int, seed: Optional[int]) -> Any:
        from .gvar import estimate

        rng = np.random.default_rng(seed)
        est, L, Te = self._est, self.n_lags, self.n_obs
        G0i = np.linalg.inv(est.G0)
        F = [f.T for f in self.F]
        e = (est.resid - est.resid.mean(axis=0)) @ G0i.T
        drift = np.outer(np.ones(Te), G0i @ est.const) + np.outer(
            np.arange(1.0, Te + 1.0), G0i @ est.slope
        )
        for _ in range(reps):
            X = np.empty_like(self._X)
            X[:L] = self._X[:L]
            add = drift + e[rng.integers(0, Te, Te)]
            for t in range(Te):
                x = add[t].copy()
                for j in range(L):
                    x += X[L + t - j - 1] @ F[j]
                X[L + t] = x
            yield estimate(X, self._specs, L, self.trend)

    def gfevd(
        self,
        periods: int = 8,
        *,
        innovation: str = "unit",
        covariance: str = "full",
        normalize: bool = True,
        by: str = "variable",
    ) -> pd.DataFrame:
        """Generalised forecast-error variance decomposition of the
        ``periods``-step forecast.

        Parameters
        ----------
        periods : int, default 8
            Forecast horizon; the sums run over ``periods`` terms.
        innovation, covariance : str
            As in :meth:`girf`.
        normalize : bool, default True
            Scale each row to sum to one. Generalised shares do not sum to
            one by themselves because the shocks are correlated.
        by : {'variable', 'unit'}, default 'variable'
            Columns for each shock, or the sum over the shocks of a unit.

        Returns
        -------
        pandas.DataFrame
            Rows are the variables explained, columns the shocks.
        """
        _choice(innovation, _KINDS, "innovation", "gfevd")
        _choice(covariance, _COVS, "covariance", "gfevd")
        _choice(by, ("variable", "unit"), "by", "gfevd")
        if periods < 1:
            raise MethodIncompatibility(
                "GVARResult.gfevd: periods must be at least 1.",
                recovery_hint="periods=8.",
            )
        S = self._sigma(covariance)
        G0i = np.linalg.inv(self.G0)
        omega = G0i @ S @ G0i.T
        C = self._ma(self.F, periods - 1)
        hit, var = (
            (G0i @ S, np.diag(S)) if innovation == "unit" else (omega, np.diag(omega))
        )
        num = np.sum((C @ hit) ** 2, axis=0) / var
        den = np.einsum("hij,jk,hik->i", C, omega, C)
        share = num / den[:, None]
        if normalize:
            share = share / share.sum(axis=1, keepdims=True)
        out = pd.DataFrame(share, index=self._labels, columns=self._labels)
        if by == "unit":
            out = out.T.groupby(level="unit", sort=False).sum().T
        return out

    def persistence_profile(
        self, relation: Mapping[Tuple[Any, str], float], periods: int = 20
    ) -> pd.Series:
        """Persistence profile of a combination of the global variables:
        ``b' C_h omega C_h' b / b' omega b`` with ``omega`` the covariance of the
        reduced-form innovations. It starts at one and goes to zero when
        the combination is stationary.

        Parameters
        ----------
        relation : dict
            ``{(unit, variable): weight}``.
        periods : int, default 20

        References
        ----------
        [@pesaran1996cointegration]
        """
        b = self._shock(dict(relation))
        G0i = np.linalg.inv(self.G0)
        omega = G0i @ self._sigma("full") @ G0i.T
        path = b @ self._ma(self.F, periods)
        values = np.einsum("hi,ij,hj->h", path, omega, path) / (b @ omega @ b)
        return pd.Series(values, index=pd.RangeIndex(periods + 1, name="period"))

    def forecast(self, steps: int = 8, alpha: Optional[float] = None) -> pd.DataFrame:
        """Dynamic forecasts of every variable, coefficients taken as
        known: ``unit``, ``variable``, ``horizon``, ``forecast``, ``se``,
        ``lower``, ``upper``."""
        steps = int(steps)
        if steps < 1:
            raise MethodIncompatibility(
                "GVARResult.forecast: steps must be at least 1.",
                recovery_hint="steps=8.",
            )
        level = self.alpha if alpha is None else float(alpha)
        z = float(stats.norm.ppf(1.0 - level / 2.0))
        est = self._est
        G0i = np.linalg.inv(self.G0)
        omega = G0i @ self._sigma("full") @ G0i.T
        C = self._ma(self.F, steps - 1)
        path = [row for row in self._X[-self.n_lags :]]
        mse = np.cumsum(np.einsum("hij,jk,hik->hi", C, omega, C), axis=0)
        rows = []
        for h in range(1, steps + 1):
            x = G0i @ (est.const + est.slope * (self.n_obs + h))
            for j, f in enumerate(self.F, start=1):
                x = x + f @ path[-j]
            path.append(x)
            for i, (u, v) in enumerate(self.columns):
                se = float(np.sqrt(mse[h - 1, i]))
                rows.append((u, v, h, x[i], se, x[i] - z * se, x[i] + z * se))
        return pd.DataFrame(
            rows,
            columns=["unit", "variable", "horizon", "forecast", "se", "lower", "upper"],
        )

    def cross_correlations(self) -> pd.DataFrame:
        """Average pairwise correlation of each variable with the same
        variable in the other units, for the levels, the first differences
        and the residuals. The last should be near zero when the foreign
        variables absorb the common movement."""
        rows: Dict[Any, Dict[str, float]] = {}
        blocks = {
            "levels": self._X,
            "differences": np.diff(self._X, axis=0),
            "residuals": self._est.resid,
        }
        for j, (u, v) in enumerate(self.columns):
            peers = [i for i, (a, b) in enumerate(self.columns) if b == v and a != u]
            if not peers:
                continue
            rows[(u, v)] = {
                name: float(np.corrcoef(Z.T)[j, peers].mean())
                for name, Z in blocks.items()
            }
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index = pd.MultiIndex.from_tuples(out.index, names=["unit", "variable"])
        return out

    def summary(self) -> str:
        lines = [
            "Global VAR",
            f"Units: {len(self.units)}   Global variables: {len(self.columns)}   "
            f"Periods used: {self.n_obs}   Lags: {self.n_lags}",
            f"Largest eigenvalue modulus: {self.max_root:.4f}"
            + ("" if self.max_root < 1 else "  (not stable)"),
        ]
        for s in self._specs:
            star = ", ".join(f"{v}*" for v in s.star) or "none"
            own = ", ".join(str(self.columns[j][1]) for j in s.own)
            lines.append(
                f"  {s.unit}: {own}; foreign: {star}; p = {s.p}"
                + (f", q = {s.q}" if s.star else "")
            )
        return "\n".join(lines)
