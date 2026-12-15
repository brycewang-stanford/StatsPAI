"""
Multinomial probit with alternative-specific variables: the long-format
branch of :func:`statspai.bayes_mnprobit`.

The utilities relative to the base alternative are
``w_i = D_i beta + e_i``, ``e_i ~ N(0, Sigma)``, with ``D_i`` the attributes
differenced against the base, and the alternative with the largest utility
is chosen (the base when all are negative). McCulloch and Rossi (1994):
Gibbs sampler on the unrestricted ``Sigma``, every draw divided by the
standard deviation of the first difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    is_default,
    normal_prior,
    note_default_prior,
    rinvwishart,
    rmvnorm_prec,
    spawn_rngs,
)
from .choice import BayesChoiceResult, choice_arrays


def attribute_sweep(
    rng: np.random.Generator,
    w: np.ndarray,
    beta: np.ndarray,
    Sigma: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    prior: Tuple[np.ndarray, np.ndarray, float, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latent utilities, then coefficients, then the covariance. ``D`` is
    cases x (J - 1) x coefficients; ``y`` is 0 for the base."""
    from .mprobit import _draw_latent

    A, A_b0, nu0, V0 = prior
    n, m, k = D.shape
    Si = linalg.inv(Sigma)
    w = _draw_latent(rng, w, D @ beta, Si, y, "mn")
    root = linalg.cholesky(Si, lower=True)  # Si = root root'
    Dw = np.einsum("ab,iac->ibc", root, D).reshape(-1, k)
    ww = (w @ root).reshape(-1)
    beta, _ = rmvnorm_prec(rng, A_b0 + Dw.T @ ww, A + Dw.T @ Dw)
    E = w - D @ beta
    Sigma = rinvwishart(rng, nu0 + n, V0 + E.T @ E)
    return w, beta, Sigma


@dataclass
class _ProbitChoiceResult(BayesChoiceResult):
    """Long-format multinomial probit: the utility index is available, the
    choice probabilities are orthant integrals and come by simulation."""

    n_sim: int = field(default=200, repr=False)

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the choice probability of every row. Each posterior
        draw's orthant probabilities are averages over ``n_sim`` smooth
        (GHK) simulations with fixed random numbers."""
        X, present, case, at, _, _ = self._arrays(data)
        rows = self._draw_rows(index)
        out = np.empty((len(rows), len(case)))
        rng = np.random.default_rng(20240)
        base = self._choice.levels.index(self._choice.state["base"])
        others = [j for j in range(X.shape[1]) if j != base]
        u = rng.random((self.n_sim, len(X), max(len(others) - 1, 1)))
        k = len(self._choice.names)
        for s, row in enumerate(rows):
            eta = X @ row[:k]
            out[s] = _ghk(
                eta - eta[:, [base]], _covariance(row[k:], len(others)), others, base, u
            )[case, at]
        return out

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log of the simulated probability of every observed choice."""
        _, _, case, at, _, chosen = self._arrays(data, need_choice=True)
        p = self.posterior_epred(data, index)
        hit = chosen[case] == at
        order = np.argsort(case[hit], kind="stable")
        return np.asarray(np.log(np.maximum(p[:, hit][:, order], 1e-300)))


def _covariance(tail: np.ndarray, m: int) -> np.ndarray:
    """Covariance of the differences from the reported ``var`` / ``cov``."""
    S = np.eye(m)
    S[np.arange(1, m), np.arange(1, m)] = tail[: m - 1]
    pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
    for (a, b), v in zip(pairs, tail[m - 1 :]):
        S[a, b] = S[b, a] = v
    return S


def _ghk(
    eta: np.ndarray, S: np.ndarray, others: List[int], base: int, u: np.ndarray
) -> np.ndarray:
    """Choice probabilities (cases x alternatives) of a multinomial probit
    with index ``eta`` relative to the base and differenced covariance
    ``S``, by the GHK recursion."""
    from scipy.special import ndtr, ndtri

    n, J = eta.shape
    m = J - 1
    # covariance of all utilities with the base's error set to zero
    full = np.zeros((J, J))
    full[np.ix_(others, others)] = S
    out = np.empty((n, J))
    for j in range(J):
        rest = [a for a in range(J) if a != j]
        M = np.zeros((m, J))
        M[np.arange(m), rest] = 1.0
        M[:, j] -= 1.0
        L = np.linalg.cholesky(M @ full @ M.T + 1e-12 * np.eye(m))
        lim = eta[:, [j]] - eta[:, rest]  # P(all differences below)
        z = np.zeros((u.shape[0], n, m))
        prob = np.ones((u.shape[0], n))
        for a in range(m):
            cut = ndtr((lim[:, a] - z[:, :, :a] @ L[a, :a]) / L[a, a])
            prob *= cut
            if a < m - 1:
                z[:, :, a] = ndtri(np.clip(u[:, :, a] * cut, 1e-15, 1 - 1e-15))
        out[:, j] = prob.mean(axis=0)
    return np.asarray(out / out.sum(axis=1, keepdims=True))


def fit_long(
    data: pd.DataFrame,
    formula: str,
    chid: Optional[str],
    alt: Optional[str],
    case_vars: Union[str, Sequence[str], None],
    base: Any,
    constants: bool,
    prior_mean: Any,
    prior_var: Any,
    sigma_prior: Optional[Tuple[float, Any]],
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    ctl: ChainRun,
) -> BayesChoiceResult:
    from .mprobit import _sigma_prior

    lhs, rhs = (part.strip() for part in formula.split("~", 1))
    xs = [t.strip() for t in rhs.split("+") if t.strip() and t.strip() not in "01"]
    if "-" in rhs:
        raise MethodIncompatibility(
            "sp.bayes_mnprobit: with chid= / alt= the formula lists columns; use "
            "constants=False to leave the alternative constants out."
        )
    missing = [c for c in xs if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"sp.bayes_mnprobit: {missing} are not columns of data.",
            recovery_hint="With chid= / alt= the right-hand side lists columns "
            "(create transformed variables first).",
        )
    c = choice_arrays(
        data, lhs, xs, case_vars, chid, alt, base, constants, "bayes_mnprobit"
    )
    n, J, k = c.X.shape
    if J < 3:
        raise MethodIncompatibility(
            f"The data have {J} alternatives; a multinomial probit needs at "
            "least three. Use sp.bayes_regress(model='probit') on the "
            "differences."
        )
    if not c.present.all():
        raise MethodIncompatibility(
            "sp.bayes_mnprobit: every case must list every alternative once; "
            "the covariance of the differences is not defined otherwise.",
            recovery_hint="Drop the incomplete cases, or use sp.bayes_clogit, "
            "which allows unequal choice sets.",
        )
    if n <= k:
        raise DataInsufficient(f"{n} cases for {k} coefficients.")
    b_at = c.levels.index(c.state["base"])
    others = [j for j in range(J) if j != b_at]
    D = np.ascontiguousarray((c.X - c.X[:, [b_at], :])[:, others, :])
    code = np.zeros(J, int)
    code[others] = np.arange(1, J)
    y = code[c.chosen]
    labels = [str(c.levels[j]) for j in others]
    m = J - 1
    b0, B0, A = normal_prior(k, prior_mean, prior_var, c.names)
    nu0, V0 = _sigma_prior(sigma_prior, m)
    prior = (A, A @ b0, nu0, V0)
    pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
    aux = [f"var({labels[a]})" for a in range(1, m)]
    aux += [f"cov({labels[a]},{labels[b]})" for a, b in pairs]
    names = list(c.names) + aux

    def report(beta: np.ndarray, S: np.ndarray) -> np.ndarray:
        s11 = S[0, 0]
        return np.concatenate(
            [
                beta / np.sqrt(s11),
                np.diag(S)[1:] / s11,
                [S[a, b] / s11 for a, b in pairs],
            ]
        )

    ctl.setup(
        {
            "kind": "mn-long",
            "y": y,
            "D": D,
            "names": names,
            "b0": b0,
            "B0": B0,
            "nu0": nu0,
            "V0": V0,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda q: spawn_rngs(seed, q),
        exact=True,
        init_names=names,
        support=lambda r: bool(np.linalg.eigvalsh(_covariance(r[k:], m)).min() > 0),
        support_text="the covariance terms must give a positive definite matrix",
        to_state=lambda r: (np.array(r[:k], dtype=float), _covariance(r[k:], m)),
    )
    pieces = []
    raw_sum, raw_sq = np.zeros(k), np.zeros(k)
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.continuing:
            w, beta, Sigma, ch_sum, ch_sq = (
                np.array(a, dtype=float) for a in ctl.prev_state(ch)
            )
            raw_sum += ch_sum
            raw_sq += ch_sq
        else:
            w = np.full((n, m), -1.0)
            hit = y > 0
            w[np.where(hit)[0], y[hit] - 1] = 1.0
            beta, Sigma = np.zeros(k), np.eye(m)
            if ctl.starts[ch] is not None:
                beta, Sigma = ctl.starts[ch]
            elif ctl.chains > 1:
                beta = 0.3 * rng.standard_normal(k)
            ch_sum, ch_sq = np.zeros(k), np.zeros(k)
        first = report(beta, Sigma)
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        kept = 0
        for it in range(ctl.n_iter):
            w, beta, Sigma = attribute_sweep(rng, w, beta, Sigma, y, D, prior)
            if it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0:
                for tot, sq in ((raw_sum, raw_sq), (ch_sum, ch_sq)):
                    tot += beta
                    sq += beta * beta
                out[kept] = report(beta, Sigma)
                kept += 1
            elif it < len(burn):
                burn[it] = report(beta, Sigma)
        pieces.append(out)
        ctl.end(
            ch,
            (w.copy(), beta.copy(), Sigma.copy(), ch_sum, ch_sq),
            start=first,
            burn=burn,
        )
    info: Dict[str, Any] = {
        "levels": [str(v) for v in c.levels],
        "base_level": str(c.state["base"]),
        "scale_level": labels[0],
        "n_cases": int(n),
    }
    res: BayesChoiceResult = assemble(
        _ProbitChoiceResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="mnprobit",
        formula=formula,
        n_obs=int(n),
        sampler="Gibbs with data augmentation, unrestricted covariance",
        acceptance_rate=None,
        prior={
            "coefficients": "normal, on the unrestricted latent scale",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
            "Sigma": f"InvWishart({nu0:g}, scale)",
            "sigma_scale": V0,
        },
        _model=None,
        _choice=c,
    )
    if is_default(prior_mean, 0.0) and is_default(prior_var, 100.0):
        kept_n = len(res.draws)
        raw_mean = raw_sum / kept_n
        note_default_prior(
            res.diagnostics_info["warnings"],
            c.names,
            raw_mean,
            np.sqrt(np.clip(raw_sq / kept_n - raw_mean**2, 0.0, None)),
            b0,
            np.sqrt(np.diag(B0)),
            stacklevel=4,
        )
    return res


__all__ = ["attribute_sweep", "fit_long"]
