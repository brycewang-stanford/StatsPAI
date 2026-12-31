"""``sp.tmle_shift``: mean outcome if everyone's treatment were shifted.

For a continuous treatment ``A`` with density ``g(a | w)`` the mean of ``Y``
after ``A -> A + delta`` (for those whose shifted value stays inside the
support) has the efficient influence function

    H(A, W) {Y - Q(A, W)} + Q(d(A, W), W) - psi,
    H(a, w) = 1(a <= u) g(a - delta | w) / g(a | w) + 1(a + delta > u),

[@diaz2012population]. ``g`` comes from ``sp.conditional_density``;
``sp.lmtp`` estimates the same parameter with a classifier for the density
ratio, for several time points and arbitrary policies.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from . import _fluctuation as fl
from ._targeting import cluster_se
from .density import ROUNDING, check_density_options, fit_density

__all__ = ["tmle_shift"]

_FN = "tmle_shift"
#: Share of rows moved out of the observed range above which a warning is given.
_OUTSIDE = 0.05


class _Policy:
    """``a -> a + delta`` or ``a * delta``, inside ``[lower, upper]``.

    ``tiny`` widens the bounds by rounding error: on a treatment recorded in
    tenths, 1.1 - 0.3 is inside a lower bound of 0.8.
    """

    def __init__(
        self, delta: float, scale: str, lower: float, upper: float, tiny: float = 0.0
    ) -> None:
        self.delta, self.scale = delta, scale
        self.lower, self.upper = lower - tiny, upper + tiny

    def _raw(self, a: np.ndarray) -> np.ndarray:
        return a + self.delta if self.scale == "additive" else a * self.delta

    def __call__(self, a: np.ndarray) -> np.ndarray:
        return np.where(self.moves(a), self._raw(a), a)

    def moves(self, a: np.ndarray) -> np.ndarray:
        to = self._raw(a)
        return np.asarray((to <= self.upper) & (to >= self.lower))

    def source(self, a: np.ndarray) -> np.ndarray:
        """The value that the shift sends to ``a``."""
        return a - self.delta if self.scale == "additive" else a / self.delta

    @property
    def jacobian(self) -> float:
        return 1.0 if self.scale == "additive" else 1.0 / self.delta


def clever_covariate(
    policy: _Policy, a: np.ndarray, density: Any, source: Optional[np.ndarray] = None
) -> np.ndarray:
    """Density of the shifted over the natural treatment at ``a``.

    ``density(list of vectors) -> list of vectors`` evaluates ``g(. | W)`` row
    by row. ``source`` is the value that the shift sends to ``a`` where it is
    known: undoing the shift would return it with a rounding error, which on a
    tied treatment can land in the next bin of a hazard density.
    """
    g, back = density([a, policy.source(a) if source is None else source])
    inside = (a <= policy.upper) & (a >= policy.lower)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(back > 0, policy.jacobian * back / g, 0.0)
    return np.asarray(inside * ratio + ~policy.moves(a))


def shift_mean(
    y: np.ndarray,
    q_at: np.ndarray,
    q_to: np.ndarray,
    h_at: np.ndarray,
    h_to: np.ndarray,
    w: np.ndarray,
    estimator: str,
    fluctuation: str,
    scale: fl.OutcomeScale,
) -> Tuple[float, np.ndarray]:
    """Mean under the shift and its influence function, given the nuisances.

    ``q_at`` / ``h_at`` are the outcome regression and the density ratio at
    the observed treatment, ``q_to`` / ``h_to`` at the shifted one.
    """
    if estimator == "onestep":
        score = q_to + h_at * (y - q_at)
        psi = float(np.mean(w * score))
        return psi, w * (score - psi)
    ys = scale.down(y)
    at, to = scale.clip(scale.down(q_at)), scale.clip(scale.down(q_to))
    if fluctuation == "weighted":
        one = np.ones(len(y))
        eps = fl.solve_epsilon(ys, at, one, w * h_at, _FN)
        at, to = fl.move(at, eps, one), fl.move(to, eps, one)
    else:
        eps = fl.solve_epsilon(ys, at, h_at, w, _FN)
        at, to = fl.move(at, eps, h_at), fl.move(to, eps, h_to)
    at, to = scale.up(at), scale.up(to)
    psi = float(np.mean(w * to))
    return psi, w * (h_at * (y - at) + to - psi)


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
@weight_rule("tmle_shift", rows=("fold_indices",))
def tmle_shift(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    *,
    shift: Union[float, Sequence[float]] = 1.0,
    shift_type: Literal["additive", "multiplicative"] = "additive",
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    estimator: Literal["tmle", "onestep"] = "tmle",
    fluctuation: Literal["weighted", "standard"] = "weighted",
    outcome_learner: Any = None,
    density_method: Literal["hazard", "location_scale"] = "hazard",
    density_learner: Any = None,
    scale_learner: Any = None,
    n_bins: Union[None, int, Sequence[int]] = None,
    trim: float = 0.999,
    msm_weights: Literal["identity", "variance"] = "identity",
    n_folds: int = 5,
    fold_indices: Optional[Any] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    random_state: int = 42,
) -> CausalResult:
    """Effect of shifting a continuous treatment, by cross-fitted TMLE.

    ``E[Y]`` had each unit received its own treatment plus ``shift``. Give a
    list of shifts to trace the response, with a line fitted through it whose
    standard error uses the joint influence functions. Counterpart of R
    ``txshift`` (``txshift``, ``msm_vimshift``) and ``tmle3shift``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome, continuous or 0/1.
    treat : str
        Continuous treatment.
    covariates : sequence of str
        Confounders.
    shift : float or sequence of float, default 1.0
        Amount added to the treatment, or the factor it is multiplied by.
    shift_type : {'additive', 'multiplicative'}, default 'additive'
    bounds : (float or None, float or None), optional
        Range the shifted treatment must stay in. Units that the shift would
        take out of it keep their own value. Default: the observed range;
        ``None`` on one side removes that limit.
    estimator : {'tmle', 'onestep'}, default 'tmle'
    fluctuation : {'weighted', 'standard'}, default 'weighted'
        Whether the density ratio is the weight or the covariate of the
        targeting regression. Both solve the same score equation; the weighted
        one does not need the ratio at the shifted treatment and is steadier
        with large ratios. ``'standard'`` is the default of ``txshift``.
    outcome_learner : optional
        Learner of ``E[Y | A, W]``: ``'linear'`` (OLS or logit), a
        scikit-learn estimator, a list (a Super Learner over it) or ``None``
        for a Super Learner over a linear model, boosted trees and the mean.
    density_method : {'hazard', 'location_scale'}, default 'hazard'
        See ``sp.conditional_density``, also for the next three parameters.
    density_learner, scale_learner : optional
    n_bins : int or sequence of int, optional
    trim : float, default 0.999
        Density ratios above this quantile of all ratios are set to it
        (``1`` keeps them all).
    msm_weights : {'identity', 'variance'}, default 'identity'
        With several shifts: weigh them equally in the line, or by the inverse
        of their variances.
    n_folds : int, default 5
        Cross-fitting folds; ``1`` fits and predicts on the same rows.
    fold_indices : array-like of int, optional
        Fold of every row of ``data``, instead of random folds.
    weights : str, optional
        Sampling weights.
    cluster : str, optional
        Clusters, kept together in the folds and in the standard errors.
    alpha : float, default 0.05
    random_state : int, default 42

    Returns
    -------
    CausalResult
        ``estimate`` is the effect ``E[Y(shifted)] - E[Y]`` of the first
        shift. ``detail`` has, per shift, the mean and the effect with
        standard errors, pointwise intervals and simultaneous bands
        (``band_lower``, ``band_upper``) over all shifts. With two or more
        shifts ``model_info['msm']`` is the line through the means.

    Notes
    -----
    The effect needs overlap of the shifted and the natural treatment: a unit
    with covariates ``w`` can only be moved to values that others with the
    same ``w`` received. ``model_info['ratio_max']`` shows how hard the
    estimator extrapolates, and
    ``model_info['diagnostics']['share_outside_support']`` has, per shift, the
    share of treatments moved outside the observed range. That share is zero
    under the default ``bounds``; above 5% it raises an ``AssumptionWarning``.
    The estimator is consistent if either the outcome regression or the
    density is.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> d = pd.DataFrame({"w": rng.normal(size=n)})
    >>> d["a"] = 0.5 * d["w"] + rng.normal(size=n)
    >>> d["y"] = d["a"] + d["w"] + rng.normal(size=n)
    >>> r = sp.tmle_shift(d, "y", "a", ["w"], shift=[-0.5, 0.5],
    ...                   outcome_learner="linear", density_learner="linear",
    ...                   density_method="location_scale")
    >>> bool(abs(r.model_info["msm"].loc["slope", "estimate"] - 1) < 0.2)
    True

    References
    ----------
    Diaz Munoz, I. & van der Laan, M. (2012). Population Intervention Causal
    Effects Based on Stochastic Interventions. *Biometrics*, 68(2), 541-549.
    [@diaz2012population]

    Hejazi, N. S. & Benkeser, D. (2020). txshift: Efficient estimation of the
    causal effects of stochastic interventions in R. *Journal of Open Source
    Software*, 5(54), 2447. [@hejazi2020txshift]
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    shifts = [float(v) for v in np.atleast_1d(np.asarray(shift, dtype=float))]
    _check(shifts, shift_type, estimator, fluctuation, msm_weights, trim, alpha)
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "covariates": covariates,
            "weights": weights,
            "cluster": cluster,
        },
        function=f"sp.{_FN}",
    )
    if not covariates:
        raise MethodIncompatibility(
            f"{_FN}: covariates is empty.",
            recovery_hint="Add a constant-free covariate; without confounders "
            "regress the outcome on the treatment.",
        )
    if treat in covariates:
        raise MethodIncompatibility(
            f"{_FN}: {treat!r} is both treat and a covariate.",
            recovery_hint="Remove it from covariates.",
        )
    used = [y, treat, *covariates] + [c for c in (weights, cluster) if c]
    used = list(dict.fromkeys(used))
    keep = data[used].notna().all(axis=1).to_numpy()
    df = data.loc[keep, used]
    n = len(df)
    if n < 50:
        raise DataInsufficient(
            f"{_FN}: {n} complete rows; 50 or more are needed.",
            recovery_hint="Use more data.",
        )
    check_density_options(_FN, density_method, "equal_mass", n_bins, n)
    Y = df[y].to_numpy(dtype=float)
    A = df[treat].to_numpy(dtype=float)
    W = df[covariates].to_numpy(dtype=float)
    if np.unique(A).size < 10:
        raise MethodIncompatibility(
            f"{_FN}: {treat!r} takes {np.unique(A).size} values; a shift needs a "
            "continuous treatment.",
            recovery_hint="For a discrete treatment use " "sp.tmle(estimand='TSM').",
        )
    w = np.ones(n)
    if weights is not None:
        w = df[weights].to_numpy(dtype=float)
        if not np.isfinite(w).all() or (w <= 0).any():
            raise MethodIncompatibility(
                f"{_FN}: weights must be finite and positive.",
                recovery_hint="Drop rows of weight zero.",
            )
        w = w / w.mean()
    lower, upper = (None, None) if bounds is None else tuple(bounds)
    lo = float(A.min()) if bounds is None else -np.inf if lower is None else lower
    hi = float(A.max()) if bounds is None else np.inf if upper is None else upper
    tiny = ROUNDING * float(np.ptp(A))
    policies = [_Policy(v, shift_type, lo, hi, tiny) for v in shifts]
    for p, v in zip(policies, shifts):
        if not (p(A) != A).any():
            raise MethodIncompatibility(
                f"{_FN}: shift {v:g} moves nobody inside [{lo:g}, {hi:g}].",
                recovery_hint="Use a smaller shift or wider bounds.",
            )
    outside = _outside(policies, shifts, A, w, tiny)
    cl = pd.factorize(df[cluster])[0] if cluster else None
    folds: Optional[np.ndarray]
    if fold_indices is not None:
        from ..core._validate import validate_fold_indices

        folds = validate_fold_indices(
            fold_indices, len(data), context=f"sp.{_FN}", keep=keep
        )
    else:
        folds = fl.draw_folds(n, int(n_folds), random_state, None, cl, _FN)

    scale = fl.OutcomeScale(Y, 1e-5)
    task = "classification" if scale.binary else "regression"
    q_at = np.empty(n)
    q_to, h_at, h_to = (np.empty((n, len(shifts))) for _ in range(3))
    bins: List[Any] = []
    for tr, te in fl.fold_splits(folds, n):
        wt = w[tr] if weights is not None else None
        XA = np.column_stack([A[tr], W[tr]])
        q = fl.fit_learner(
            outcome_learner, XA, Y[tr], wt, task, random_state, function=_FN
        )
        model, record = fit_density(
            A[tr],
            W[tr],
            wt,
            method=density_method,
            learner=density_learner,
            scale_learner=scale_learner,
            n_bins=n_bins,
            bins="equal_mass",
            smooth=True,
            n_folds=5,
            seed=random_state,
            limits=(float(A.min()), float(A.max())),
        )
        bins.append(record.get("n_bins"))

        def g(points: Sequence[np.ndarray], at: np.ndarray = te) -> List[np.ndarray]:
            return list(model.density(W[at], points))

        q_at[te] = q(np.column_stack([A[te], W[te]]))
        for j, p in enumerate(policies):
            to = p(A[te])
            q_to[te, j] = q(np.column_stack([to, W[te]]))
            h_at[te, j] = clever_covariate(p, A[te], g)
            src = np.where(p.moves(A[te]), A[te], p.source(to))
            h_to[te, j] = clever_covariate(p, to, g, src)
    stats_h = _trim(h_at, h_to, trim, shifts)

    psi, ic = np.empty(len(shifts)), np.empty((n, len(shifts)))
    for j in range(len(shifts)):
        psi[j], ic[:, j] = shift_mean(
            Y,
            q_at,
            q_to[:, j],
            h_at[:, j],
            h_to[:, j],
            w,
            estimator,
            fluctuation,
            scale,
        )
    mean = float(np.mean(w * Y))
    ic0 = w * (Y - mean)
    se_of = cluster_se(cl, n)
    detail = pd.concat(
        [
            _table("mean", shifts, psi, ic, se_of, alpha, random_state),
            _table(
                "effect",
                shifts,
                psi - mean,
                ic - ic0[:, None],
                se_of,
                alpha,
                random_state,
            ),
        ],
        ignore_index=True,
    )
    info: Dict[str, Any] = {
        "shift": shifts,
        "shift_type": shift_type,
        "bounds": (lo, hi),
        "share_moved": [float(np.mean(w * p.moves(A))) for p in policies],
        "natural_mean": mean,
        "ratio_max": stats_h,
        "estimator": estimator,
        "fluctuation": fluctuation if estimator == "tmle" else None,
        "density_method": density_method,
        "n_bins": bins if density_method == "hazard" else None,
        "n_folds": 1 if folds is None else int(np.unique(folds).size),
        "influence_functions": pd.DataFrame(ic, index=df.index, columns=shifts),
        "weights": weights,
        "cluster": cluster,
        "se_method": "efficient_influence_function",
        "diagnostics": {
            "share_outside_support": outside,
            "observed_range": (float(A.min()), float(A.max())),
        },
    }
    if len(shifts) > 1:
        info["msm"] = _line(shifts, psi, ic, se_of, msm_weights, alpha)
    head = detail[detail["quantity"] == "effect"].iloc[0]
    sign = "+" if shift_type == "additive" else "*"
    result = CausalResult(
        method=(
            "Targeted maximum likelihood"
            if estimator == "tmle"
            else "One-step estimator"
        )
        + ", shift intervention",
        estimand=f"E[Y(A {sign} {shifts[0]:g})] - E[Y]",
        estimate=float(head["estimate"]),
        se=float(head["se"]),
        pvalue=float(head["pvalue"]),
        ci=(float(head["ci_lower"]), float(head["ci_upper"])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=info,
        _citation_key="tmle_shift",
    )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function=f"sp.{_FN}",
        params={"y": y, "treat": treat, "covariates": covariates, "shift": shifts},
        data=data,
        overwrite=False,
    )
    return result


def _outside(
    policies: List[_Policy],
    shifts: List[float],
    a: np.ndarray,
    w: np.ndarray,
    tiny: float,
) -> List[float]:
    """Weighted share of rows each shift moves out of the observed range.

    Nothing in the data says what happens there: the density ratio is zero, the
    targeting step has no weight, and the outcome regression extrapolates.
    """
    low, high = float(a.min()), float(a.max())
    share = []
    for p in policies:
        to = p(a)
        share.append(float(np.mean(w * ((to < low - tiny) | (to > high + tiny)))))
    far = {k: v for k, v in zip(shifts, share) if v > _OUTSIDE}
    if far:
        listed = ", ".join(f"{100 * v:.3g}% at shift {k:g}" for k, v in far.items())
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: treatments moved outside the observed range "
                f"[{low:g}, {high:g}]: {listed}. The estimate there is an "
                "extrapolation of the outcome regression, and its standard error "
                "does not cover that.",
                recovery_hint="Use a smaller shift, or leave bounds at the "
                "observed range so that those units keep their own treatment.",
                diagnostics={"share_outside_support": dict(zip(shifts, share))},
            ),
            stacklevel=3,
        )
    return share


def _trim(
    h_at: np.ndarray, h_to: np.ndarray, trim: float, shifts: List[float]
) -> Dict[float, float]:
    """Cut the ratios at a quantile, in place; returns the largest raw ones."""
    top = h_at.max(axis=0)
    if not np.isfinite(top).all() and trim >= 1:
        raise MethodIncompatibility(
            f"{_FN}: a density ratio is infinite.",
            recovery_hint="Set trim below 1, or tighten bounds.",
        )
    if trim < 1:
        for j in range(h_at.shape[1]):
            cut = float(np.quantile(h_at[:, j], trim, method="lower"))
            np.minimum(h_at[:, j], cut, out=h_at[:, j])
            np.minimum(h_to[:, j], cut, out=h_to[:, j])
    else:
        h_to[~np.isfinite(h_to)] = 0.0
    if float(h_at.max()) > 50:
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: density ratios up to {float(h_at.max()):.3g}; the shifted "
                "treatment has little support at some covariate values.",
                recovery_hint="Use a smaller shift, bounds, or a lower trim.",
                diagnostics={"ratio_max": float(h_at.max())},
            ),
            stacklevel=3,
        )
    return dict(zip(shifts, top.astype(float).tolist()))


def _table(
    quantity: str,
    shifts: List[float],
    est: np.ndarray,
    ic: np.ndarray,
    se_of: Any,
    alpha: float,
    seed: int,
) -> pd.DataFrame:
    se = np.array([float(se_of(ic[:, j])) for j in range(ic.shape[1])])
    z = float(stats.norm.ppf(1 - alpha / 2))
    crit = z
    if len(est) > 1:  # sup-t critical value of the joint normal limit
        R = np.corrcoef(ic, rowvar=False)
        root = np.linalg.cholesky(R + 1e-10 * np.eye(len(R)))
        draws = np.random.default_rng(seed).normal(size=(20_000, len(R))) @ root.T
        crit = max(z, float(np.quantile(np.abs(draws).max(axis=1), 1 - alpha)))
    return pd.DataFrame(
        {
            "quantity": quantity,
            "shift": shifts,
            "estimate": est,
            "se": se,
            "pvalue": 2 * stats.norm.sf(np.abs(est) / se),
            "ci_lower": est - z * se,
            "ci_upper": est + z * se,
            "band_lower": est - crit * se,
            "band_upper": est + crit * se,
        }
    )


def _line(
    shifts: List[float],
    psi: np.ndarray,
    ic: np.ndarray,
    se_of: Any,
    kind: str,
    alpha: float,
) -> pd.DataFrame:
    """Weighted least squares line through the means, with delta-method SEs."""
    X = np.column_stack([np.ones(len(shifts)), shifts])
    v = np.ones(len(shifts))
    if kind == "variance":
        v = 1 / ic.var(axis=0)
    M = np.linalg.solve(X.T @ (v[:, None] * X), X.T * v)
    beta, phi = M @ psi, ic @ M.T
    se = np.array([float(se_of(phi[:, j])) for j in range(2)])
    z = float(stats.norm.ppf(1 - alpha / 2))
    return pd.DataFrame(
        {
            "estimate": beta,
            "se": se,
            "pvalue": 2 * stats.norm.sf(np.abs(beta) / se),
            "ci_lower": beta - z * se,
            "ci_upper": beta + z * se,
        },
        index=["intercept", "slope"],
    )


def _check(
    shifts: List[float],
    shift_type: str,
    estimator: str,
    fluctuation: str,
    msm_weights: str,
    trim: float,
    alpha: float,
) -> None:
    for name, v, ok in (
        ("shift_type", shift_type, ("additive", "multiplicative")),
        ("estimator", estimator, ("tmle", "onestep")),
        ("fluctuation", fluctuation, ("standard", "weighted")),
        ("msm_weights", msm_weights, ("identity", "variance")),
    ):
        if v not in ok:
            raise MethodIncompatibility(
                f"{_FN}: {name} must be one of {ok}, got {v!r}.",
                recovery_hint=f"Set {name} to one of the listed values.",
            )
    null = 0.0 if shift_type == "additive" else 1.0
    if (
        not shifts
        or len(set(shifts)) < len(shifts)
        or not np.isfinite(shifts).all()
        or null in shifts
        or (shift_type == "multiplicative" and min(shifts) <= 0)
    ):
        raise MethodIncompatibility(
            f"{_FN}: shift must hold distinct finite values other than {null:g}"
            + (" and above 0." if null else "."),
            recovery_hint="Every table row already compares with no shift.",
        )
    if not 0.5 <= trim <= 1 or not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"{_FN}: trim must be in [0.5, 1] and alpha in (0, 1).",
            recovery_hint="The defaults are 0.999 and 0.05.",
        )


CausalResult._CITATIONS["tmle_shift"] = (
    "@article{diaz2012population,\n"
    "  title={Population Intervention Causal Effects Based on Stochastic "
    "Interventions},\n"
    "  author={D{\\'\\i}az Mu{\\~n}oz, Iv{\\'a}n and van der Laan, Mark},\n"
    "  journal={Biometrics},\n"
    "  volume={68},\n"
    "  number={2},\n"
    "  pages={541--549},\n"
    "  year={2012},\n"
    "  doi={10.1111/j.1541-0420.2011.01685.x},\n"
    "}"
)
