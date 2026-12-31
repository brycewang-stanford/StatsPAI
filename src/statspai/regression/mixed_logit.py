"""
Mixed Logit (Random-Coefficient Logit) via Simulated Maximum Likelihood.

Generalizes McFadden's conditional logit by letting the taste coefficients
vary randomly across individuals:

    U_{n,i,j} = beta_n' x_{n,i,j} + eps_{n,i,j},    eps ~ iid EV Type I
    beta_n   ~ f(beta | theta)

The choice probability averaged over the taste distribution is

    P_{n,i,j}(theta) = E_{beta ~ f(·|theta)} [ L_{n,i,j}(beta) ]

where ``L_{n,i,j}(beta) = exp(beta' x_{n,i,j}) / sum_k exp(beta' x_{n,i,k})``
is the standard (conditional) logit kernel.

Estimation uses the Simulated Maximum Likelihood (SML) estimator with
Halton quasi-random draws for variance reduction (Train 2009 §9.3.3).

Capabilities
------------
- Long-format panel (repeated choices per individual share draws)
- Mix of fixed and random coefficients
- Random-coef distributions: normal, log-normal, censored normal, truncated
  normal, Johnson's S_B, zero-mean normal error components, triangular, uniform
- Diagonal OR fully correlated (Cholesky) covariance, or correlation within a
  subset of the coefficients
- Halton sequence draws with per-individual scrambling
- Robust SEs via outer-product-of-gradients (OPG) sandwich

Benchmarks
----------
With Stata ``mixlogit``'s draws (``n_draws=50, halton_burn=15,
halton_shift=False`` = ``nrep(50) burn(15)``) the simulated likelihood is
the same function as Stata's (log-likelihood equal to 5e-13) and the
estimates / standard errors agree to ~2e-7; see
``tests/reference_parity/test_panel_mixlogit_parity.py``.  With the default
(shifted) draws the two are different simulators of the same integral and
agree only within simulation error.

References
----------
McFadden, D. & Train, K. (2000). "Mixed MNL Models for Discrete Response."
*Journal of Applied Econometrics*, 15(5), 447-470. [@mcfadden2000mixed]

Train, K. (2009). *Discrete Choice Methods with Simulation*,
2nd edition, Cambridge University Press.

Hole, A. R. (2007). "Fitting Mixed Logit Models by Using Maximum
Simulated Likelihood." *Stata Journal*, 7(3), 388-401. [@hole2007fitting]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, require_complete
from ..core._call_record import records_call
from ..core._linalg import pinv as _pinv
from ..core._units import column_scales, unscale_matrix
from ..core._validate import require_bool_flag
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult, EconometricResults
from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._mixed_distributions import (
    DISTRIBUTIONS,
    NORMAL_BASED,
    RandomCoefficients,
    canonical_distribution,
)
from ._mixed_draws import _halton_draws


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


# (Per-column distribution transforms are applied inside
#  ``_MixedLogitFitter._apply_draws`` so that the (μ, σ) parameters map
#  onto the target distribution without re-standardizing by empirical
#  sample moments. See Train 2009 §6.3.)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@records_call("mixlogit")
@accepts_aliases(id="panel_id")
@accepts_vce(
    default="robust",
    cluster=None,
    native={"robust": {"robust": True}, "nonrobust": {"robust": False}},
)
def mixlogit(
    data: pd.DataFrame,
    y: str,
    chid: str,
    x_fixed: Optional[List[str]] = None,
    x_random: Optional[List[str]] = None,
    random_dist: Optional[Dict[str, str]] = None,
    panel_id: Optional[str] = None,
    alt: Optional[str] = None,
    n_draws: int = 500,
    correlated: Union[bool, List[str]] = False,
    robust: bool = True,
    alpha: float = 0.05,
    maxiter: int = 200,
    tol: float = 1e-6,
    halton_seed: int = 1234,
    verbose: bool = False,
    halton_burn: int = 10,
    halton_shift: bool = True,
    small_sample: bool = True,
) -> EconometricResults:
    """
    Mixed Logit (random-coefficient MNL) via simulated maximum likelihood.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format choice data: one row per (choice-situation, alternative).
    y : str
        Column name with the 0/1 chosen indicator.
    chid : str
        Choice-situation identifier. All rows with the same ``chid``
        form one choice set.
    alt : str, optional
        Alternative identifier — accepted for API compatibility with
        ``statsmodels.MNLogit`` / Stata conventions, but the ordering
        of alternatives is taken directly from the DataFrame's row
        order within each ``chid`` group.
    x_fixed : list of str, optional
        Columns entering with fixed (non-random) coefficients.
    x_random : list of str, optional
        Columns entering with random coefficients (at least one required).
    random_dist : dict, optional
        Per-random-variable distribution — one of
        ``'normal'`` (default), ``'lognormal'``, ``'censored_normal'``,
        ``'truncated_normal'``, ``'johnson_sb'``, ``'zero_mean_normal'``,
        ``'triangular'``, ``'uniform'`` (the R ``mlogit`` / ``gmnl`` codes
        ``'n'``, ``'ln'``, ``'cn'``, ``'tn'``, ``'sb'``, ``'t'``, ``'u'``
        are accepted). With ``m`` the ``mean_`` and ``s`` the ``sd_``
        parameter: normal ``m + s z``; lognormal ``exp(m + s z)``; censored
        normal ``max(0, m + s z)``, a share ``Phi(-m / s)`` at exactly zero;
        truncated normal, the normal given that it is positive; Johnson S_B
        ``1 / (1 + exp(-(m + s z)))``, between 0 and 1 (multiply the
        regressor by the upper bound for another range); zero-mean normal
        ``s z``, an error component without a ``mean_`` parameter;
        triangular ``m + s t`` with ``t`` triangular on ``[-1, 1]``;
        uniform ``m + s (2u - 1)``, uniform on ``[m - s, m + s]`` (R
        ``mlogit`` ``rpar = 'u'``; ``s`` is the half-width, not the
        standard deviation, which is ``s / sqrt(3)``). For a negative
        coefficient under a one-sided distribution, change the sign of the
        regressor.
    panel_id : str, optional
        Individual identifier. When provided, the SAME draws of the
        random coefficients are used for every choice of the individual
        (Train 2009 §6.5). Omit for cross-sectional data.
    n_draws : int, default 500
        Number of Halton draws per individual. Rule-of-thumb: use
        ``>= 1000`` for correlated models or precise inference.
    correlated : bool or list of str, default False
        If True, estimate a full Cholesky factor ``L`` of the covariance of
        the random coefficients; otherwise only standard deviations. A list
        names the coefficients of ``x_random`` that are correlated; the
        others stay independent of them and of each other. The correlated
        coefficients may mix every distribution built on a normal: ``L`` is
        then the factor of the covariance of the underlying normals
        ``m + L z`` (as R ``mlogit`` and ``gmnl``), not of the coefficients.
        ``'triangular'`` and ``'uniform'`` cannot be correlated.
    robust : bool, default True
        Huber sandwich ``H⁻¹ B H⁻¹`` with ``B`` the outer product of the
        per-individual scores (Stata ``mixlogit, robust``).  ``False`` →
        inverse observed Hessian (Stata ``mixlogit``'s default ``oim``).
    small_sample : bool, default True
        Multiply the robust variance by ``N/(N − 1)``, N = number of
        individuals, as Stata's ``robust`` does.  Ignored when
        ``robust=False``.
    alpha : float, default 0.05
        Significance level.
    maxiter : int, default 200
    tol : float, default 1e-6
    halton_seed : int, default 1234
    verbose : bool, default False
    halton_burn : int, default 10
        Leading Halton points discarded per dimension.
    halton_shift : bool, default True
        Randomised-start Halton (one uniform shift per dimension, seeded by
        ``halton_seed``).  ``halton_burn=15, halton_shift=False`` with
        ``n_draws=50`` reproduces the draws of Stata ``mixlogit``'s defaults
        (``nrep(50) burn(15)``), so the simulated likelihood is the same
        function and the estimates agree to optimiser precision. Stata's
        ``cmxtmixlogit`` integrates over a Hammersley sequence by default,
        so its numbers agree within simulation error only; ``cmxtmixlogit
        ..., intmethod(halton) intpoints(R) intburn(b)`` is the same
        likelihood as ``n_draws=R, halton_burn=b, halton_shift=False``
        (with ``robust=False`` for its default standard errors).

    Returns
    -------
    EconometricResults
        ``.params`` contains (in order):

        1. fixed-coef estimates,
        2. random-coef means (``mean_<name>``),
        3. random-coef scales (``sd_<name>`` or full Cholesky entries;
           with a list in ``correlated``, the Cholesky entries of its
           members, then the ``sd_<name>`` of the others). ``L[i,j]`` counts
           the correlated coefficients in the order of ``x_random``
           (``model_info['cholesky_names']``).

    Notes
    -----
    The scale parameters (``sd_<name>``, and the diagonal of the Cholesky
    factor when ``correlated=True``) enter the likelihood through their
    absolute value, so the search covers the positive branch
    ``m + |s| z`` only and the reported ``sd_`` is non-negative. With
    draws symmetric about zero the two signs give the same simulated
    likelihood. Halton draws are not symmetric, so ``m + s z`` and
    ``m - s z`` are different simulators of the same integral: Stata
    ``mixlogit`` (which leaves the sign free) can stop on the negative
    branch with a slightly different log-likelihood, and that gap is
    simulation error, not a different model. The log-likelihood reported
    here is the maximum over the positive branch. To compare with a Stata
    fit that ended on a negative ``sd``, compare ``|sd|`` and expect
    agreement within simulation error, or reproduce Stata's draws
    (``n_draws=50, halton_burn=15, halton_shift=False``) and its start.

    A covariate whose standard deviation is below 1/16 or above 16 is
    divided by a power of two before the search and its coefficient is
    mapped back, so the estimates do not depend on its units. A Johnson
    S_B coefficient lies in (0, 1) in the units given, and its covariate is
    left as it is.

    .. versionchanged:: 1.62.0
       The search used covariates in the units given. One in the thousands
       could be reported as having no heterogeneity, or stop away from the
       maximum.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> N, T, J = 120, 3, 3      # individuals, choice occasions, alternatives
    >>> beta_q = rng.normal(1.2, 0.6, size=N)   # individual quality taste
    >>> rows = []
    >>> for n in range(N):
    ...     for t in range(T):
    ...         price = rng.uniform(0.5, 2.0, J)
    ...         quality = rng.uniform(0, 3, J)
    ...         u = -1.0 * price + beta_q[n] * quality + rng.gumbel(0, 1, J)
    ...         chosen = int(np.argmax(u))
    ...         for j in range(J):
    ...             rows.append({'person_id': n, 'obs_id': n * T + t,
    ...                          'alt_id': j, 'price': price[j],
    ...                          'quality': quality[j],
    ...                          'chosen': 1.0 if j == chosen else 0.0})
    >>> df = pd.DataFrame(rows)
    >>> result = sp.mixlogit(
    ...     df, y='chosen', alt='alt_id', chid='obs_id',
    ...     x_fixed=['price'], x_random=['quality'],
    ...     panel_id='person_id', n_draws=200, maxiter=60,
    ... )
    >>> summary_text = result.summary()
    """
    robust = require_bool_flag(robust, argument="robust")
    require_complete(
        data,
        [y, chid, *(x_fixed or []), *(x_random or []), panel_id],
        function="mixlogit",
        why="leaving out one alternative changes the choice set",
        recovery_hint="Drop every choice situation with a missing value, as "
        "Stata's cmmixlogit does by default.",
    )
    fit = _MixedLogitFitter(
        data=data,
        y=y,
        alt=alt,
        chid=chid,
        x_fixed=x_fixed or [],
        x_random=x_random or [],
        random_dist=random_dist or {},
        panel_id=panel_id,
        n_draws=n_draws,
        correlated=correlated,
        robust=robust,
        alpha=alpha,
        maxiter=maxiter,
        tol=tol,
        halton_seed=halton_seed,
        verbose=verbose,
        halton_burn=halton_burn,
        halton_shift=halton_shift,
        small_sample=small_sample,
    )
    return fit.run()


# ---------------------------------------------------------------------------
# Fitter
# ---------------------------------------------------------------------------


class _MixedLogitFitter:
    def __init__(
        self,
        *,
        data: pd.DataFrame,
        y: str,
        alt: Optional[str],
        chid: str,
        x_fixed: List[str],
        x_random: List[str],
        random_dist: Dict[str, str],
        panel_id: Optional[str],
        n_draws: int,
        correlated: Union[bool, List[str]],
        robust: bool,
        alpha: float,
        maxiter: int,
        tol: float,
        halton_seed: int,
        verbose: bool,
        halton_burn: int = 10,
        halton_shift: bool = True,
        small_sample: bool = True,
    ) -> None:
        self.data = data
        self.y = y
        self.alt = alt
        self.chid = chid
        self.x_fixed = x_fixed
        self.x_random = x_random
        self.random_dist = random_dist
        self.panel_id = panel_id
        self.n_draws = n_draws
        self.correlated = correlated
        self.robust = robust
        self.alpha = alpha
        self.maxiter = maxiter
        self.tol = tol
        self.halton_seed = halton_seed
        self.verbose = verbose
        self.halton_burn = int(halton_burn)
        self.halton_shift = bool(halton_shift)
        self.small_sample = bool(small_sample)
        if not self.x_random:
            raise ValueError("x_random must contain at least one column")
        check_columns(
            self.data,
            {
                "y": self.y,
                "chid": self.chid,
                "x_fixed": list(self.x_fixed),
                "x_random": list(self.x_random),
                "alt": self.alt,
                "panel_id": self.panel_id,
            },
            function="mixlogit",
        )
        self._check_distributions()

    def _check_distributions(self) -> None:
        self.random_dist = {
            name: canonical_distribution(d) for name, d in self.random_dist.items()
        }
        for name, d in self.random_dist.items():
            if d not in DISTRIBUTIONS:
                raise MethodIncompatibility(
                    f"mixlogit: distribution '{d}' not supported; use one of "
                    f"{list(DISTRIBUTIONS)}.",
                    recovery_hint="random_dist maps a name in x_random to a "
                    "distribution.",
                )
            if name not in self.x_random:
                raise MethodIncompatibility(
                    f"mixlogit: random_dist key '{name}' not in x_random",
                    recovery_hint=f"x_random is {self.x_random}.",
                )
        if isinstance(self.correlated, (bool, np.bool_)):
            members = list(self.x_random) if self.correlated else []
        else:
            members = (
                [self.correlated]
                if isinstance(self.correlated, str)
                else list(self.correlated)
            )
            unknown = [n for n in members if n not in self.x_random]
            if unknown or len(members) < 2:
                raise MethodIncompatibility(
                    "mixlogit: correlated= as a list names two or more columns "
                    f"of x_random; got {members}.",
                    recovery_hint=f"x_random is {self.x_random}.",
                )
        for name in members:
            dist = self.random_dist.get(name, "normal")
            if dist not in NORMAL_BASED:
                raise MethodIncompatibility(
                    "mixlogit: correlated=True requires random coefficients "
                    f"built on a normal; got '{dist}' for '{name}'.",
                    recovery_hint="Pass correlated=[...] with the other "
                    "coefficients, or choose one of "
                    f"{list(NORMAL_BASED)} for '{name}'.",
                )
        self.rc = RandomCoefficients.build(self.x_random, self.random_dist, members)
        self.correlated = bool(members)

    # ------------------------- data prep ------------------------------

    def _prepare(self) -> Dict[str, Any]:
        # Sort rows so each ``chid`` is contiguous. Using a stable sort
        # preserves the within-chid alternative ordering.
        sort_cols = [self.panel_id, self.chid] if self.panel_id else [self.chid]
        order = (
            self.data[sort_cols]
            .reset_index(drop=True)
            .sort_values(sort_cols, kind="mergesort")
            .index.to_numpy()
        )
        df = self.data.iloc[order].reset_index(drop=True)

        # Encode chid / panel_id via ``pd.factorize(sort=False)`` which
        # assigns integer codes in FIRST-APPEARANCE order. Because the
        # DataFrame is already sorted, codes are monotonically non-
        # decreasing — so ``sit_idx`` aligns with the contiguous row
        # blocks used by the log-likelihood. This avoids the lex-order
        # misalignment bug that would arise with ``np.unique``.
        sit_idx, _ = pd.factorize(df[self.chid].values, sort=False)
        sit_idx = sit_idx.astype(np.int64)
        n_sit = int(sit_idx.max()) + 1 if len(sit_idx) else 0

        group_col = self.panel_id if self.panel_id else self.chid
        ind_of_row, _ = pd.factorize(df[group_col].values, sort=False)
        ind_of_row = ind_of_row.astype(np.int64)
        n_ind = int(ind_of_row.max()) + 1 if len(ind_of_row) else 0

        # Situation sizes (alternatives per chid block)
        sit_sizes = np.bincount(sit_idx, minlength=n_sit)

        # Situation → individual: first row of each situation
        sit_starts = np.concatenate(([0], np.cumsum(sit_sizes)))
        sit_to_ind = ind_of_row[sit_starts[:-1]]

        # Sanity: each situation must have exactly one chosen alternative.
        y_arr = df[self.y].values.astype(float)
        chosen_count = np.bincount(
            sit_idx, weights=(y_arr > 0.5).astype(float), minlength=n_sit
        )
        bad = np.where(chosen_count != 1)[0]
        if len(bad) > 0:
            raise ValueError(
                f"{len(bad)} choice situation(s) do not have exactly one "
                f"chosen alternative (y==1). First offender index: {int(bad[0])}."
            )

        Xf = (
            df[self.x_fixed].values.astype(float)
            if self.x_fixed
            else np.empty((len(df), 0))
        )
        Xr = df[self.x_random].values.astype(float)
        self._check_identified(Xf, Xr, sit_idx, sit_sizes)

        return {
            "Xf": Xf,
            "Xr": Xr,
            "y": y_arr,
            "sit_idx": sit_idx,  # row → situation index (monotone)
            "sit_sizes": sit_sizes,  # situation → #alts
            "sit_starts": sit_starts,  # cumulative row starts (n_sit+1,)
            "sit_to_ind": sit_to_ind,  # situation → individual index
            "ind_of_row": ind_of_row,  # row → individual index
            "n_ind": n_ind,
            "n_sit": n_sit,
            "n_rows": len(df),
            "order": order,  # row -> position in the caller's frame
        }

    def _check_identified(
        self, Xf: np.ndarray, Xr: np.ndarray, sit: np.ndarray, sizes: np.ndarray
    ) -> None:
        """Only differences within a choice situation identify a coefficient.

        A column without them, or a dependent set of columns whose mean
        coefficients shift the utility linearly, left the likelihood flat: the
        fit returned an arbitrary point with standard errors of 0 or 1e4.
        Stata's ``mixlogit`` refuses both.
        """
        names = [*self.x_fixed, *self.x_random]
        X = np.column_stack([Xf, Xr])
        within = X.copy()
        for j in range(X.shape[1]):
            mean = np.bincount(sit, weights=X[:, j], minlength=len(sizes)) / sizes
            within[:, j] -= mean[sit]
        flat = [
            name
            for j, name in enumerate(names)
            if np.abs(within[:, j]).max() <= 1e-12 * np.abs(X[:, j]).max()
        ]
        dists = [self.random_dist.get(name, "normal") for name in self.x_random]
        linear = [True] * len(self.x_fixed)
        linear += [d in ("normal", "triangular", "uniform") for d in dists]
        at = np.flatnonzero(linear)
        lost: List[Dict[str, str]] = []
        if not flat and len(at) > 1:
            from ..core._collinear import independent_columns

            lost = independent_columns(within[:, at], [names[j] for j in at])[1]
        if flat or lost:
            raise MethodIncompatibility(
                "mixlogit: "
                + (
                    f"{flat} do not vary within any choice situation."
                    if flat
                    else "the regressors are collinear within choice situations: "
                    + "; ".join(f"{o['variable']!r} is {o['reason']}" for o in lost)
                    + "."
                ),
                recovery_hint="Interact a variable that is constant within a "
                "choice situation with the alternatives; drop a redundant "
                "regressor.",
                diagnostics={
                    "constant_within_choice": flat,
                    "collinear": [o["variable"] for o in lost],
                },
            )

    # ---------------------- optimization ------------------------------

    def run(self) -> EconometricResults:
        D = self._prepare()
        kf = len(self.x_fixed)
        kr = len(self.x_random)

        n_ind = int(D["n_ind"])

        draws = _halton_draws(
            self.n_draws,
            kr,
            n_ind,
            seed=self.halton_seed,
            burn=self.halton_burn,
            shift=self.halton_shift,
        )

        # Initial values: zero fixed, zero means, unit scales
        theta0 = np.concatenate([np.zeros(kf), self.rc.start()])
        # L-BFGS-B and Newton on the closed-form scores. Through 1.52 both the
        # gradient and the Hessian were finite differences, which left 1e-7
        # in the standard errors.
        from ._mixed_likelihood import maximise

        # The start values, the finite-difference steps and the rule for a
        # scale at zero are absolute numbers, so a covariate far from unit
        # spread is divided by a power of two first.
        scaled, factor, shift = self._unit_free(D)
        theta_in, ll_hat, scores, hessian, opt = maximise(
            scaled, self.rc, draws, theta0, self.maxiter, self.tol, self.verbose
        )
        theta_hat = factor * theta_in + shift
        H = -hessian
        B = scores.T @ scores  # outer-product-of-gradients
        try:
            np.linalg.cholesky(H)
            H_inv = _as_float_array(np.linalg.inv(H))
        except np.linalg.LinAlgError:
            warnings.warn(
                "mixlogit: the observed information is not positive definite "
                "at the estimate (flat or boundary direction); standard errors "
                "use its pseudo-inverse and are unreliable.",
                RuntimeWarning,
                stacklevel=3,
            )
            H_inv = _as_float_array(_pinv(H))

        if self.robust:
            V = _as_float_array(H_inv @ B @ H_inv)
            if self.small_sample and n_ind > 1:
                V = V * (n_ind / (n_ind - 1.0))
        else:
            V = H_inv

        grad_hat = scores.sum(axis=0)
        # |s| has a kink at zero: a scale that went there with a negative
        # score is a constrained maximum, not a failure to converge
        at = kf + self.rc.scale_positions()
        at_zero = [int(i) for i in at if theta_in[i] < 1e-3 and grad_hat[i] <= 0]
        grad_hat[at_zero] = 0.0
        grad_norm = float(np.max(np.abs(grad_hat)))
        converged = bool(opt.success) or grad_norm < 1e-4
        if not converged:
            # Stata ml's rule g' (-H)^{-1} g. A censored normal leaves a kink
            # in the simulated likelihood at every draw that crosses zero, so
            # the score need not vanish at the maximum.
            limit = 1e-4 if "censored_normal" in self.rc.dists else 1e-6
            converged = 0.0 <= float(grad_hat @ H_inv @ grad_hat) < limit
        if at_zero:
            labels = list(self.x_fixed) + self.rc.param_names()
            warnings.warn(
                f"mixlogit: {[labels[i] for i in at_zero]} went to zero, the "
                "boundary of the parameter space: no heterogeneity is found in "
                "that direction, and the standard errors assume an interior "
                "maximum. Consider a fixed coefficient.",
                UserWarning,
                stacklevel=3,
            )
        if not converged:
            warnings.warn(
                "mixlogit: the optimiser stopped without meeting the "
                f"convergence criterion (largest score {grad_norm:.2g}); the "
                "estimates are not a maximum.",
                ConvergenceWarning,
                stacklevel=3,
            )
        V = unscale_matrix(V, factor)
        return self._result(
            D, theta_hat, ll_hat, V, converged, grad_norm, opt, names_fixed=kf
        )

    def _unit_free(
        self, D: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """The design with its covariates near unit spread, and the map
        ``theta = factor * theta' + shift`` back to the caller's units."""
        c_fixed = column_scales(D["Xf"], centred=True)
        c_random = column_scales(D["Xr"], centred=True)
        # a Johnson S_B coefficient lives on (0, 1) in the caller's units
        bounded = np.array([d == "johnson_sb" for d in self.rc.dists])
        c_random = np.where(bounded, 1.0, c_random)
        factor, shift = self.rc.unit_change(c_random)
        scaled = {**D, "Xf": D["Xf"] / c_fixed, "Xr": D["Xr"] / c_random}
        return (
            scaled,
            np.concatenate([1.0 / c_fixed, factor]),
            np.concatenate([np.zeros(len(c_fixed)), shift]),
        )

    def _result(
        self,
        D: Dict[str, Any],
        theta_hat: np.ndarray,
        ll_hat: float,
        V: np.ndarray,
        converged: bool,
        grad_norm: float,
        opt: Any,
        names_fixed: int,
    ) -> EconometricResults:
        kf, kr = names_fixed, len(self.x_random)
        n_ind, n_sit = int(D["n_ind"]), int(D["n_sit"])
        n_rows = int(D["n_rows"])
        se = _as_float_array(np.sqrt(np.clip(np.diag(V), 0, np.inf)))
        t_stat = _as_float_array(theta_hat / np.where(se > 0, se, 1))
        pvals = _as_float_array(2 * stats.norm.sf(np.abs(t_stat)))
        zcrit = float(stats.norm.ppf(1 - self.alpha / 2))
        ci_lo = _as_float_array(theta_hat - zcrit * se)
        ci_hi = _as_float_array(theta_hat + zcrit * se)

        names = list(self.x_fixed) + self.rc.param_names()

        model_info = {
            "model_type": "Mixed Logit",
            "method": "Simulated Maximum Likelihood (Halton)",
            "n_draws": self.n_draws,
            "correlated": self.correlated,
            "cholesky_names": [self.x_random[k] for k in self.rc.group],
            "random_dist": dict(zip(self.x_random, self.rc.dists)),
            "robust_se": self.robust,
            "alpha": self.alpha,
            "log_likelihood": float(ll_hat),
            "converged": converged,
            "gradient_norm": grad_norm,
            "iterations": int(opt.nit) if hasattr(opt, "nit") else None,
            "citation_key": "mixlogit",
            "_citation_key": "mixlogit",
        }
        data_info = {
            "n_obs": n_rows,
            "n_individuals": n_ind,
            "n_choice_situations": n_sit,
            "n_fixed": kf,
            "n_random": kr,
            # the covariance behind the standard errors, for joint tests
            # and delta-method functions of the coefficients
            "var_cov": _as_float_array(V),
            "var_names": list(names),
        }
        diagnostics = {
            "log_likelihood": float(ll_hat),
            "AIC": float(2 * len(theta_hat) - 2 * ll_hat),
            "BIC": float(np.log(n_sit) * len(theta_hat) - 2 * ll_hat),
            "ci_lower": pd.Series(ci_lo, index=names),
            "ci_upper": pd.Series(ci_hi, index=names),
            "z": pd.Series(t_stat, index=names),
            "pvalue": pd.Series(pvals, index=names),
        }

        result = EconometricResults(
            params=pd.Series(theta_hat, index=names),
            std_errors=pd.Series(se, index=names),
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )
        # what sp.score_test evaluates a larger model on
        setattr(
            result,
            "_score_state",
            {
                "kind": "mixlogit",
                "design": D,
                "theta": theta_hat,
                "random": self.rc,
                "x_fixed": list(self.x_fixed),
                "panel_id": self.panel_id,
                "draws": {
                    "n_draws": self.n_draws,
                    "seed": self.halton_seed,
                    "burn": self.halton_burn,
                    "shift": self.halton_shift,
                },
            },
        )
        return result


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------

CausalResult._CITATIONS["mixlogit"] = (
    "@book{train2009discrete,\n"
    "  title={Discrete Choice Methods with Simulation},\n"
    "  author={Train, Kenneth E.},\n"
    "  edition={2nd},\n"
    "  year={2009},\n"
    "  publisher={Cambridge University Press}\n"
    "}"
)
