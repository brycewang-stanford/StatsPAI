"""
Metropolis models with a prior other than the joint normal one, and the
adjacent-category ordinal model.

``LogitExt``, ``PoissonExt``, ``NegBinExt`` and ``MultinomialExt`` are the
models of :mod:`statspai.mcmc._models` that are sampled by Metropolis,
under a :class:`statspai.mcmc._coef_prior.CoefPrior`. The ordered models get their
own classes because their cutpoints can carry priors as well.

The proposals are built at the mode of a surrogate posterior in which every
non-normal prior is replaced by a normal one of similar width and the
constraints are dropped; the target itself uses the stated prior.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _models as M
from ._coef_prior import CoefPrior
from ._core import find_mode, metropolis_mixture
from ._priors import Prior


class _SurrogateMode:
    """Mode, sampler and support shared by the models of this module."""

    coef_prior: CoefPrior
    _in_mode = False
    state_scale = "u"
    exact_continuation = False

    #: position of the first coefficient of ``coef_prior`` in ``u``
    _prior_at = 0

    def _coef_logprior(self, coef: np.ndarray) -> float:
        if not self._in_mode:
            return self.coef_prior.log_density(coef)
        P, r = self.coef_prior.surrogate()
        return float(-0.5 * coef @ P @ coef + r @ coef)

    def mode(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.coef_prior.smooth and not self._in_sampler:
            raise MethodIncompatibility(
                "A Laplace approximation needs a smooth posterior with an interior "
                "mode; it is not available with a Laplace prior or constraints.",
                recovery_hint="Use log_marginal_likelihood(method='bridge').",
            )
        surrogate = not self.coef_prior.smooth
        key = "_mode_s" if surrogate else "_mode_x"
        got = getattr(self, key, None)
        if got is None:
            self._in_mode = surrogate
            try:
                got = find_mode(
                    lambda u: -self.log_kernel(u),  # type: ignore[attr-defined]
                    self.start_u(),  # type: ignore[attr-defined]
                    what=f"{self.name} posterior",  # type: ignore[attr-defined]
                )
            finally:
                self._in_mode = False
            setattr(self, key, got)
        return got[0], got[1]

    _in_sampler = False

    def sample(
        self,
        rng: np.random.Generator,
        n_iter: int,
        jitter: bool,
        start: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        self._in_sampler = True
        try:
            mode, cov = self.mode()
        finally:
            self._in_sampler = False
        con = self.coef_prior.con
        at = slice(self._prior_at, self._prior_at + self.coef_prior.k)
        if start is None:
            start = mode.copy()
            if jitter:
                for _ in range(50):
                    cand = rng.multivariate_normal(mode, 4.0 * cov, method="svd")
                    if con is None or bool(con.holds(cand[at])):
                        start = cand
                        break
            if con is not None:
                start[at] = con.interior(start[at])
        elif con is not None and not bool(con.holds(start[at])):
            raise MethodIncompatibility(
                "sp.bayes_regress: the starting values violate the constraints.",
                recovery_hint="Pass inits= inside the constraints, or none.",
            )
        tune = getattr(self, "tune", None)
        if tune is not None and not tune > 0:
            raise MethodIncompatibility(f"tune must be positive; got {tune}.")
        scale = float(2.38 / np.sqrt(mode.size)) if tune is None else float(tune)
        target = self.log_kernel  # type: ignore[attr-defined]
        if con is not None:
            # the part of the posterior inside the region has another centre and
            # spread than the whole: measure them in a pilot run
            pilot, _, _ = metropolis_mixture(
                rng, target, start, mode, cov, scale, 3000, p_independence=0.3
            )
            mode, cov = pilot[500:].mean(axis=0), np.cov(pilot[500:], rowvar=False)
            cov = np.atleast_2d(cov) + 1e-12 * np.eye(mode.size)
        u, acc, acc_ind = metropolis_mixture(
            rng, target, start, mode, cov, scale, n_iter
        )
        return {
            "draws": self.from_u(u),  # type: ignore[attr-defined]
            "accept": acc,
            "extras": {"tune": scale, "independence_accept": acc_ind},
            "start": self.from_u(start),  # type: ignore[attr-defined]
            "state": u[-1].copy(),
        }


class _VectorPrior(_SurrogateMode):
    """The prior enters through ``_Model.log_prior``."""

    def log_prior(self, theta: np.ndarray) -> float:
        if not self._in_mode:
            return float(super().log_prior(theta))  # type: ignore[misc]
        # the negative binomial adds its own prior on the size
        keep: Any = self.coef_prior
        surrogate: Any = _Surrogate(keep)
        self.coef_prior = surrogate
        try:
            return float(super().log_prior(theta))  # type: ignore[misc]
        finally:
            self.coef_prior = keep


class _Surrogate:
    def __init__(self, prior: CoefPrior) -> None:
        self.P, self.r = prior.surrogate()

    def log_density(self, coef: np.ndarray) -> float:
        return float(-0.5 * coef @ self.P @ coef + self.r @ coef)


class LogitExt(_VectorPrior, M.LogitModel):
    """Logit under a :class:`CoefPrior`."""


class PoissonExt(_VectorPrior, M.PoissonModel):
    """Poisson under a :class:`CoefPrior`."""


class NegBinExt(_VectorPrior, M.NegBinModel):
    """Negative binomial under a :class:`CoefPrior`."""


class MultinomialExt(_VectorPrior, M.MultinomialLogitModel):
    """Multinomial logit under a :class:`CoefPrior`."""


# --------------------------------------------------------------------------
# Priors on the cutpoints
# --------------------------------------------------------------------------


class CutPrior:
    """Prior of ``J - 1`` cutpoints.

    ``spec`` is one prior for every cutpoint, or a mapping whose keys are
    ``'cut1'``, ``'cut2'``, ... (a prior on that cutpoint) or ``'gap2'``,
    ``'gap3'``, ... (a prior on ``cut_j - cut_{j-1}``), with ``'cut'`` and
    ``'gap'`` as the defaults of the rest. For ordered cutpoints the
    density is the product of the stated ones on the ordered region, as
    Stata ``bayes:`` states it.
    """

    def __init__(self, spec: Any, m: int, ordered: bool) -> None:
        self.m, self.ordered = m, ordered
        cuts: Dict[int, Prior] = {}
        gaps: Dict[int, Prior] = {}
        if not isinstance(spec, Mapping):
            cuts = {j: Prior.parse(spec) for j in range(1, m + 1)}
        else:
            for key, val in spec.items():
                tag = str(key).lower()
                digits = tag[3:]
                if tag[:3] not in ("cut", "gap") or (digits and not digits.isdigit()):
                    raise self._bad(key)
                pr = Prior.parse(val)
                store = cuts if tag[:3] == "cut" else gaps
                if digits:
                    j = int(digits)
                    if not (1 if tag[:3] == "cut" else 2) <= j <= m:
                        raise self._bad(key)
                    store[j] = pr
            if "gap" in spec:
                for j in range(2, m + 1):
                    if j not in cuts:
                        gaps.setdefault(j, Prior.parse(spec["gap"]))
            if "cut" in spec:
                for j in range(1, m + 1):
                    if j not in gaps:
                        cuts.setdefault(j, Prior.parse(spec["cut"]))
        both = set(cuts) & set(gaps)
        missing = [j for j in range(1, m + 1) if j not in cuts and j not in gaps]
        if both or missing:
            raise MethodIncompatibility(
                "sp.bayes_regress: cut_prior must give one prior per cutpoint; "
                + (
                    f"cutpoints {sorted(both)} have two"
                    if both
                    else f"cutpoints {missing} have none"
                )
                + ".",
                recovery_hint="For example cut_prior={'cut1': 'normal(0, sd=1)', "
                "'gap': 'gamma(5, scale=0.2)'}.",
            )
        self.cuts, self.gaps = cuts, gaps
        self._lm: Optional[float] = None

    def _bad(self, key: Any) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"sp.bayes_regress: cut_prior has the unknown key {key!r}; use 'cut', "
            f"'gap', 'cut1'..'cut{self.m}' or 'gap2'..'gap{self.m}'.",
            recovery_hint="For example cut_prior={'cut1': 'normal(0, sd=1)', "
            "'gap': 'gamma(5, scale=0.2)'}.",
        )

    def describe(self) -> str:
        parts = [f"cut{j} ~ {p.label}" for j, p in sorted(self.cuts.items())]
        parts += [
            f"cut{j} - cut{j - 1} ~ {p.label}" for j, p in sorted(self.gaps.items())
        ]
        return "; ".join(parts)

    def _normaliser(self) -> float:
        """Log prior probability of the ordered region: one half for two
        cutpoints with the same prior, 1 / m! for m; zero with gap priors
        on the positive axis; otherwise left out (as Stata does)."""
        if self._lm is None:
            self._lm = 0.0
            if self.ordered and not self.gaps:
                labels = {p.label for p in self.cuts.values()}
                if len(labels) == 1 and next(iter(self.cuts.values())).proper:
                    self._lm = -float(special.gammaln(self.m + 1.0))
        return self._lm

    @property
    def proper(self) -> bool:
        """Whether the stated density integrates to one."""
        every = list(self.cuts.values()) + list(self.gaps.values())
        if not all(p.proper for p in every):
            return False
        if not self.ordered:
            return True
        if set(self.cuts) == {1}:
            return all(p.lower >= 0.0 for p in self.gaps.values())
        return not self.gaps and len({p.label for p in self.cuts.values()}) == 1

    def log_density(self, cuts: np.ndarray) -> float:
        val = -self._normaliser()
        for j, p in self.cuts.items():
            val += float(p.logpdf(cuts[j - 1]))
        for j, p in self.gaps.items():
            val += float(p.logpdf(cuts[j - 1] - cuts[j - 2]))
        return val


# --------------------------------------------------------------------------
# Ordered models
# --------------------------------------------------------------------------


class OrderedExt(_SurrogateMode, M.OrderedLogitModel):
    """Ordered logit or probit under any slope prior and cutpoint prior.

    Internally ``(-cut1, slopes, log gaps)``. Without ``cut_prior`` the
    cutpoints keep the default prior of the two models: ``-cut1`` the
    ``Intercept`` entry of the normal prior, the log gaps
    ``N(0, cut_prior_var)``.
    """

    _prior_at = 1

    def __init__(
        self,
        link: str,
        y: Any,
        X: Any,
        xnames: Any,
        prior_mean: Any,
        prior_var: Any,
        tune: Any,
        cut_prior_var: Any,
        levels: Any,
        coef_prior: CoefPrior,
        cut_prior: Any = None,
    ) -> None:
        self.name = "ologit" if link == "logit" else "oprobit"
        super().__init__(
            y, X, xnames, prior_mean, prior_var, tune, cut_prior_var, levels
        )
        self.link = link
        self.coef_prior = coef_prior
        self.cut_prior = (
            None if cut_prior is None else CutPrior(cut_prior, self.J - 1, True)
        )

    def _loglik_internal(self, b: np.ndarray, d: np.ndarray) -> float:
        cuts = self._cuts(d)
        eta = self.X @ b
        diff = M._log_diff_expit if self.link == "logit" else M._log_diff_ndtr
        return float(diff(cuts[self.yi] - eta, cuts[self.yi + 1] - eta).sum())

    def log_kernel(self, u: np.ndarray) -> float:
        b, d = u[: self.k], u[self.k :]
        with np.errstate(over="ignore", invalid="ignore"):
            val = self._coef_logprior(b[1:])
            if not np.isfinite(val):
                return float("-inf")
            if self.cut_prior is None:
                val += float(
                    -0.5 * (b[0] - self.b0[0]) ** 2 / self.B0[0, 0]
                    - 0.5 * np.log(2.0 * np.pi * self.B0[0, 0])
                    - 0.5 * float(d @ d) / self.dvar
                    - 0.5 * self.nd * np.log(2.0 * np.pi * self.dvar)
                )
            else:
                cuts = self._cuts(d)[1:-1] - b[0]
                # |d cuts / d (b0, d)| = exp(sum d)
                val += self.cut_prior.log_density(cuts) + float(d.sum())
            val += self._loglik_internal(b, d)
        return float(val) if np.isfinite(val) else -np.inf

    def category_probabilities(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        cls = M.OrderedLogitModel if self.link == "logit" else M.OrderedProbitModel
        return cls.category_probabilities(self, draws, X)


class AdjacentModel(_SurrogateMode, M._RWModel):
    """Adjacent-category logit:
    ``log P(y = j + 1) / P(y = j) = x' beta - cut_j``.

    The family ``acat`` of R ``brms`` and ``VGAM::acat`` with parallel
    slopes. The cutpoints need not be ordered.
    """

    name = "acat"
    # X arrives with the intercept in column 0; u = reported parameters

    def __init__(
        self,
        y: Any,
        X: Any,
        xnames: Sequence[str],
        prior_mean: Any,
        prior_var: Any,
        tune: Any,
        levels: Any,
        coef_prior: CoefPrior,
        cut_prior: Any = None,
    ) -> None:
        super().__init__(y, X, xnames, prior_mean, prior_var, tune)
        self.levels = list(levels)
        self.J = len(self.levels)
        if self.J < 3:
            raise MethodIncompatibility(
                "model='acat' needs an outcome with at least three ordered "
                f"categories; found {self.J}. Use model='logit'.",
                recovery_hint="Use model='logit' for two categories.",
            )
        self.yi = self.y.astype(int)
        if (np.bincount(self.yi, minlength=self.J) == 0).any():
            raise DataInsufficient(
                "sp.bayes_regress(model='acat'): an outcome category has no "
                "observations.",
                recovery_hint="Recode the outcome without the empty category.",
            )
        self.slope_names = self.xnames[1:]
        self.cut_names = [f"cut{j}" for j in range(1, self.J)]
        self.coef_prior = coef_prior
        self.cut_prior = (
            None if cut_prior is None else CutPrior(cut_prior, self.J - 1, False)
        )

    @property
    def names(self) -> List[str]:
        return self.slope_names + self.cut_names

    @property
    def n_par(self) -> int:
        return int(self.k - 1 + self.J - 1)

    def _logits(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Unnormalised log probabilities: draws x rows x categories."""
        ks = self.k - 1
        eta = draws[:, :ks] @ X[:, 1:].T
        steps = np.arange(self.J)
        acc = np.hstack(
            [np.zeros((draws.shape[0], 1)), np.cumsum(draws[:, ks:], axis=1)]
        )
        return np.asarray(eta[:, :, None] * steps - acc[:, None, :])

    def log_lik(self, theta: np.ndarray) -> float:
        lg = self._logits(theta[None, :], self.X)[0]
        own = lg[np.arange(self.n), self.yi]
        return float((own - special.logsumexp(lg, axis=1)).sum())

    def log_kernel(self, u: np.ndarray) -> float:
        ks = self.k - 1
        val = self._coef_logprior(u[:ks])
        if not np.isfinite(val):
            return float("-inf")
        cuts = u[ks:]
        if self.cut_prior is None:
            v = self.B0[0, 0]
            val += float(
                -0.5 * ((cuts + self.b0[0]) ** 2).sum() / v
                - 0.5 * cuts.size * np.log(2.0 * np.pi * v)
            )
        else:
            val += self.cut_prior.log_density(cuts)
        val += self.log_lik(u)
        return float(val) if np.isfinite(val) else -np.inf

    def start_u(self) -> np.ndarray:
        p = np.bincount(self.yi, minlength=self.J) / self.n
        return np.concatenate([np.zeros(self.k - 1), np.log(p[:-1] / p[1:])])

    def linear_predictor(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.asarray(draws[:, : self.k - 1] @ X[:, 1:].T)

    def category_probabilities(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.asarray(special.softmax(self._logits(draws, X), axis=2).mean(axis=0))

    def pointwise(
        self, draws: np.ndarray, y: np.ndarray, X: np.ndarray, aux: Any = None
    ) -> np.ndarray:
        lg = self._logits(draws, X)
        own = lg[:, np.arange(X.shape[0]), np.asarray(y).astype(int)]
        return np.asarray(own - special.logsumexp(lg, axis=2))

    def simulate(
        self, draws: np.ndarray, X: np.ndarray, rng: np.random.Generator, aux: Any
    ) -> np.ndarray:
        prob = special.softmax(self._logits(draws, X), axis=2)
        u = rng.uniform(size=prob.shape[:2] + (1,))
        return np.asarray((u > np.cumsum(prob, axis=2)).sum(axis=2), dtype=float)

    def residual_variance(self, draws: np.ndarray, mu: np.ndarray) -> None:
        return None
