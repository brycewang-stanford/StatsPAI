"""Result class of ``sp.bayes_mixlogit``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._input_validation import check_columns
from ..exceptions import MethodIncompatibility
from ._mixlogit_core import transform, unit_tables
from ._mvn_core import MixtureDraws
from .choice import BayesChoiceResult


@dataclass
class BayesMixlogitResult(BayesChoiceResult):
    """Posterior of a hierarchical logit fitted by :func:`bayes_mixlogit`.

    ``unit_coefficients()`` gives every decision maker's coefficients,
    ``heterogeneity_density()`` their distribution in the population, and
    ``predict()`` choice probabilities, for the decision makers of the
    sample at their own coefficients.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"person": np.repeat(np.arange(40), 24),
    ...                   "case": np.repeat(np.arange(320), 3),
    ...                   "alt": np.tile(["a", "b", "c"], 320),
    ...                   "price": rng.normal(size=960)})
    >>> b = rng.normal(-1.0, 0.5, 40)
    >>> u = b[d["person"]] * d["price"] + rng.gumbel(size=960)
    >>> d["pick"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    >>> fit = sp.bayes_mixlogit(d, "pick", "case", x_random=["price"], alt="alt",
    ...                         panel_id="person", draws=400, burnin=400, seed=1)
    >>> isinstance(fit, sp.BayesMixlogitResult)
    True
    >>> own = fit.unit_coefficients()["mean"]
    >>> bool(np.corrcoef(own, b)[0, 1] > 0.6)
    True
    """

    _hb: Any = field(default=None, repr=False)

    # ------------------------------------------------------------------
    def unit_coefficients(
        self, level: Optional[float] = None, what: str = "table"
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Coefficients of every decision maker, on the scale on which they
        multiply the regressors.

        ``what='table'`` gives posterior mean, standard deviation and
        interval; ``what='draws'`` the array draws x units x coefficients.
        """
        draws = self._unit_draws()
        if what == "draws":
            return draws
        if what != "table":
            raise MethodIncompatibility("what must be 'table' or 'draws'.")
        return unit_tables(
            draws,
            self.level if level is None else level,
            self._hb["random"],
            self._hb["units"],
        )

    def _unit_draws(self) -> np.ndarray:
        if self._hb["beta"] is None:
            raise MethodIncompatibility(
                "sp.bayes_mixlogit: the units' draws were not kept.",
                recovery_hint="Refit with keep_units=True, or with thin= and "
                "fewer draws.",
            )
        return transform(self._hb["beta"], self._hb["dist"])

    def heterogeneity_density(
        self,
        x: str,
        grid: Any = None,
        level: Optional[float] = None,
        max_draws: int = 500,
    ) -> pd.DataFrame:
        """Posterior mean and band of the density of coefficient ``x`` in
        the population, at the mean of the unit regressors.

        For a lognormal or Johnson S_B coefficient the density is that of
        the coefficient itself; for a censored normal it is the density of
        the underlying normal above zero (the mass at zero is left out).
        """
        hb = self._hb
        if x not in hb["random"]:
            raise MethodIncompatibility(
                f"{x!r} is not a random coefficient; they are {hb['random']}."
            )
        j = hb["random"].index(x)
        code = int(hb["dist"][j])
        mix: MixtureDraws = hb["mix"]
        take = np.linspace(0, len(mix) - 1, min(max_draws, len(mix))).astype(int)
        if grid is None:
            rng = np.random.default_rng(0)
            s = np.concatenate([mix.sample(rng, int(i), 20)[:, j] for i in take])
            lo, hi = np.quantile(s, [0.005, 0.995])
            c = transform(np.linspace(lo, hi, 200)[:, None], hb["dist"][[j]])[:, 0]
            c = np.unique(c[c > 0]) if code == 2 else c
        else:
            c = np.asarray(grid, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if code == 1:
                b, logjac = np.log(c), -np.log(c)
            elif code == 3:
                b, logjac = np.log(c / (1 - c)), -np.log(c * (1 - c))
            else:
                b, logjac = c, np.zeros_like(c)
        ok = np.isfinite(b) & np.isfinite(logjac) & ((code != 2) | (c > 0))
        f = np.zeros((len(take), len(c)))
        for r, i in enumerate(take):
            f[r, ok] = np.exp(mix.logpdf(int(i), b[ok, None], [j]) + logjac[ok])
        tail = 0.5 * (1.0 - (self.level if level is None else level))
        return pd.DataFrame(
            {
                x: c,
                "density": f.mean(axis=0),
                "lower": np.quantile(f, tail, axis=0),
                "upper": np.quantile(f, 1.0 - tail, axis=0),
            }
        )

    # ------------------------------------------------------------------
    def _row_coefs(
        self, data: Optional[pd.DataFrame], case: np.ndarray, n: int, index: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Unit code of every case and draws x units x coefficients."""
        hb, st = self._hb, self._choice.state
        if data is None:
            unit = hb["case_unit"]
            labels = hb["units"]
        else:
            check_columns(data, {"new data": [hb["panel"]]}, function="predict")
            lab = pd.Series(data[hb["panel"]].to_numpy()).groupby(case)
            if (lab.nunique(dropna=False) > 1).any():
                raise MethodIncompatibility(
                    f"A case of the new data belongs to several {hb['panel']!r}."
                )
            unit, labels = pd.factorize(lab.first().to_numpy())
        known = pd.Index(hb["units"]).get_indexer(labels)
        rows = np.arange(len(self.draws)) if index is None else np.asarray(index)
        K = len(hb["random"])
        out = np.empty((len(rows), len(labels), K))
        old = known >= 0
        if old.any():
            out[:, old] = self._unit_draws()[rows][:, known[old]]
        if (~old).any():
            rng = np.random.default_rng(20240)
            new = int((~old).sum())
            shift = np.zeros((len(rows), new, K))
            if hb["z_names"]:
                assert data is not None
                check_columns(data, {"new data": hb["z_names"]}, function="predict")
                per_case = data[hb["z_names"]].groupby(case).first().to_numpy()
                first = np.unique(unit, return_index=True)[1]
                zn = per_case[first[~old]].astype(float) - hb["z_mean"]
                D = self._delta_draws()[rows]
                shift = np.einsum("uz,szk->suk", zn, D)
            b = np.stack([hb["mix"].sample(rng, int(i), new) for i in rows])
            out[:, ~old] = transform(b + shift, hb["dist"])
        del st
        return unit, out

    def _delta_draws(self) -> np.ndarray:
        hb = self._hb
        cols = [f"{x}:{z}" for z in hb["z_names"] for x in hb["random"]]
        return np.asarray(
            self.draws[cols]
            .to_numpy()
            .reshape(len(self.draws), len(hb["z_names"]), len(hb["random"]))
        )

    def _utilities(
        self, data: Optional[pd.DataFrame], index: Any, population: bool, n_sim: int
    ) -> Tuple[Any, ...]:
        X, present, case, at, labels, chosen = self._arrays(data)
        hb = self._hb
        rows = np.arange(len(self.draws)) if index is None else np.asarray(index)
        fixed = self.draws[hb["fixed"]].to_numpy()[rows]
        eta = np.einsum("njk,sk->snj", X[:, :, hb["fixed_at"]], fixed)
        Xr = X[:, :, hb["random_at"]]
        if not population:
            unit, B = self._row_coefs(data, case, len(X), rows)
            eta = eta + np.einsum("njk,snk->snj", Xr, B[:, unit])
            return eta, None, present, case, at, rows
        return eta, Xr, present, case, at, rows

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the utility index of every row, at its decision maker's
        coefficients."""
        eta, _, _, case, at, _ = self._utilities(data, index, False, 0)
        return np.asarray(eta[:, case, at])

    def posterior_epred(
        self,
        data: Optional[pd.DataFrame] = None,
        index: Optional[Any] = None,
        population: bool = False,
        n_sim: int = 100,
    ) -> np.ndarray:
        """Draws of the choice probability of every row.

        Decision makers of the sample are predicted at their own
        coefficients; one who was not in the sample gets coefficients drawn
        from the estimated population. ``population=True`` averages the
        probability over the population instead (``n_sim`` simulated
        decision makers per posterior draw): the market share of a product
        line.
        """
        eta, Xr, present, case, at, rows = self._utilities(
            data, index, population, n_sim
        )
        off = np.where(present, 0.0, -np.inf)
        if not population:
            from scipy.special import softmax

            return np.asarray(softmax(eta + off, axis=2)[:, case, at])
        hb = self._hb
        if hb["z_names"]:
            zc = self._case_z(data, case)
            D = self._delta_draws()[rows]
        out = np.empty((len(rows), len(case)))
        rng = np.random.default_rng(20240)
        for s, i in enumerate(rows):
            b = hb["mix"].sample(rng, int(i), n_sim)
            if hb["z_names"]:
                b = b[:, None, :] + (zc @ D[s])[None, :, :]
                c = transform(b, hb["dist"])
                v = np.einsum("njk,rnk->rnj", Xr, c)
            else:
                v = np.einsum("njk,rk->rnj", Xr, transform(b, hb["dist"]))
            v = v + eta[s] + off
            v -= v.max(axis=2, keepdims=True)
            e = np.exp(v)
            out[s] = (e / e.sum(axis=2, keepdims=True)).mean(axis=0)[case, at]
        return out

    def _case_z(self, data: Optional[pd.DataFrame], case: np.ndarray) -> np.ndarray:
        hb = self._hb
        if data is None:
            return np.asarray(hb["Z"][hb["case_unit"]])
        check_columns(data, {"new data": hb["z_names"]}, function="predict")
        z = data[hb["z_names"]].groupby(case).first().to_numpy(dtype=float)
        return np.asarray(z - hb["z_mean"])

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log probability of every observed choice at its decision maker's
        coefficients (draws by cases)."""
        from scipy.special import logsumexp

        chosen = self._arrays(data, need_choice=True)[5]
        eta, _, present, _, _, _ = self._utilities(data, index, False, 0)
        eta = np.where(present[None, :, :], eta, -np.inf)
        return np.asarray(
            eta[:, np.arange(len(chosen)), chosen] - logsumexp(eta, axis=2)
        )

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
        population: bool = False,
    ) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
        """Posterior of the choice probability of every row of ``data``;
        ``what`` as in :meth:`BayesChoiceResult.predict`, ``population`` as
        in :meth:`posterior_epred`."""
        if not population:
            out: Union[pd.Series, pd.DataFrame, np.ndarray] = BayesChoiceResult.predict(
                self, data, what=what, level=level
            )
            return out
        labels = self._arrays(data)[4]
        p = self.posterior_epred(data, population=True)
        if what == "draws":
            return p
        if what == "mean":
            return pd.Series(p.mean(axis=0), index=labels, name="probability")
        if what != "interval":
            raise MethodIncompatibility(
                "what must be 'mean', 'interval' or 'draws' with population=True; "
                f"got {what!r}."
            )
        tail = 0.5 * (1.0 - (self.level if level is None else level))
        return pd.DataFrame(
            {
                "mean": p.mean(axis=0),
                "lower": np.quantile(p, tail, axis=0),
                "upper": np.quantile(p, 1.0 - tail, axis=0),
            },
            index=labels,
        )
