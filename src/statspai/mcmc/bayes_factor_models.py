"""JZS Bayes factors of analysis-of-variance and regression models:
``sp.bf_anova`` and ``sp.bf_regression``."""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient
from ..output._lineage import records_provenance
from . import _jzs as J
from ._core import refuse_idle
from .bayes_factor_tests import (
    _C_SCALE,
    _F_SCALE,
    BayesFactorTestResult,
    _col,
    _fail,
    _models,
    _scale,
)

__all__ = ["bf_anova", "bf_regression"]


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------
def _terms(fn: str, formula: str) -> Tuple[str, List[str]]:
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise _fail(fn, f"formula must look like 'y ~ a * b'; got {formula!r}.")
    left, right = (s.strip() for s in formula.split("~"))
    out: List[str] = []
    for piece in (p.strip() for p in right.split("+")):
        if piece in ("1", ""):
            continue
        if re.search(r"[^\w.:*\s]", piece) or not piece:
            raise _fail(
                fn,
                f"cannot read the term {piece!r}.",
                "Use column names joined by +, * and :; create other variables first.",
            )
        names = [s.strip() for s in re.split(r"[:*]", piece)]
        if "*" in piece and ":" not in piece:
            for m in range(1, len(names) + 1):
                out += [":".join(c) for c in itertools.combinations(names, m)]
        elif "*" in piece:
            raise _fail(fn, f"write {piece!r} without mixing * and :.")
        else:
            out.append(":".join(names))
    seen = set()
    uniq = []
    for t in sorted(out, key=lambda s: s.count(":")):
        key = frozenset(t.split(":"))
        if len(key) != t.count(":") + 1:
            raise _fail(fn, f"the term {t!r} repeats a variable.")
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    if not uniq:
        raise _fail(fn, "the formula has no term besides the mean.")
    return left, uniq


def _frame(
    fn: str, data: Any, left: str, terms: Sequence[str]
) -> Tuple[pd.DataFrame, np.ndarray]:
    if not isinstance(data, pd.DataFrame):
        raise _fail(fn, f"data must be a DataFrame; got {type(data).__name__}.")
    cols = list(dict.fromkeys([left] + [v for t in terms for v in t.split(":")]))
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise _fail(fn, f"columns {missing} are not in data.")
    df = data[cols].dropna()
    y = _col(fn, left, df, "the outcome")
    if len(y) < 3 or np.ptp(y) == 0:
        raise DataInsufficient(
            f"sp.{fn}: needs three complete rows and variation in the outcome.",
            recovery_hint="Check for missing values.",
        )
    return df, y


def _hierarchical(terms: Sequence[str]) -> List[List[str]]:
    """All non-empty subsets that keep the lower-order terms of every
    interaction, smallest first."""
    parts = {t: frozenset(t.split(":")) for t in terms}
    out = []
    for m in range(1, len(terms) + 1):
        for c in itertools.combinations(terms, m):
            have = {parts[t] for t in c}
            if all(parts[u] in have for t in c for u in terms if parts[u] < parts[t]):
                out.append(list(c))
    return out


@records_provenance("sp.bf_anova", record_defaults=("seed",))
def bf_anova(
    formula: str,
    data: pd.DataFrame,
    *,
    random: Union[str, Sequence[str], None] = None,
    covariates: Union[str, Sequence[str], None] = None,
    models: str = "hierarchical",
    scale_fixed: Union[str, float] = "medium",
    scale_random: Union[str, float] = 1.0,
    scale_covariate: Union[str, float] = "medium",
    seed: Optional[int] = 0,
) -> BayesFactorTestResult:
    """Default Bayes factors for analysis-of-variance designs.

    Effects are standardised by the error standard deviation and normal with
    one variance ``g`` per term; each ``g`` has an inverse-gamma(1/2,
    scale^2/2) prior, so a term is multivariate Cauchy. Fixed factors are
    coded to sum to zero over an orthonormal basis, random factors keep one
    effect per level. Counterpart of ``anovaBF`` and ``lmBF`` in R's
    ``BayesFactor``.

    Parameters
    ----------
    formula : str
        ``"y ~ a * b"``; every variable is a factor unless named in
        ``covariates``.
    data : pd.DataFrame
    random : str or list, optional
        Factors with random levels, such as the subject of a repeated
        measures design. Named in the formula or not, they are in every
        model, including the one all others are compared with.
    covariates : str or list, optional
        Numeric variables of the formula, entered linearly (main effects
        only). They share one ``g`` as in ``lmBF``.
    models : {'hierarchical', 'full'}, default 'hierarchical'
        ``'hierarchical'`` compares every model in which an interaction
        comes with its lower-order terms; ``'full'`` only the model as
        written.
    scale_fixed : {'medium', 'wide', 'ultrawide'} or float, default 'medium'
        1/2, sqrt(2)/2, 1.
    scale_random : float, default 1.0
        Scale of random factors and of interactions with one.
    scale_covariate : {'medium', 'wide', 'ultrawide'} or float, default 'medium'
        sqrt(2)/4, 1/2, sqrt(2)/2.
    seed : int, optional
        For models with three or more terms, whose integral is estimated
        with randomised quasi-Monte Carlo points; ``error`` is its relative
        standard error. Smaller models use quadrature.

    Returns
    -------
    BayesFactorTestResult

    Notes
    -----
    Rows with a missing value in any variable are dropped for all models.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({
    ...     "y": [4.1, 5.0, 4.4, 5.2, 6.1, 5.8, 6.6, 6.0, 4.9, 5.3, 5.6, 4.7],
    ...     "dose": ["a"] * 4 + ["b"] * 4 + ["c"] * 4})
    >>> out = sp.bf_anova("y ~ dose", df)
    >>> out.models.index.tolist()
    ['dose']
    >>> bool(out.bf10 > 3)
    True

    References
    ----------
    rouder2012default
    """
    fn = "bf_anova"
    if models not in ("hierarchical", "full"):
        raise _fail(fn, f"models must be 'hierarchical' or 'full'; got {models!r}.")
    rf = _scale(fn, scale_fixed, _F_SCALE, "scale_fixed")
    rr = _scale(fn, scale_random, {}, "scale_random")
    rc = _scale(fn, scale_covariate, _C_SCALE, "scale_covariate")
    left, terms = _terms(fn, formula)
    ran = [random] if isinstance(random, str) else list(random or [])
    num = [covariates] if isinstance(covariates, str) else list(covariates or [])
    refuse_idle(
        fn,
        {
            "scale_random": (not ran and scale_random != 1.0, "random="),
            "scale_covariate": (not num and scale_covariate != "medium", "covariates="),
        },
    )
    terms += [r for r in ran if r not in terms]
    used = {v for t in terms for v in t.split(":")}
    if set(num) - used:
        raise _fail(fn, f"covariates {sorted(set(num) - used)} are not in the formula.")
    if set(num) & set(ran):
        raise _fail(fn, "a variable cannot be both random and a covariate.")
    bad = [t for t in terms if ":" in t and set(t.split(":")) & set(num)]
    if bad:
        raise _fail(
            fn,
            f"interactions with a covariate are not supported: {bad}.",
            "Use sp.bayes_regress and its log_marginal_likelihood().",
        )
    df, y = _frame(fn, data, left, terms)
    design: Dict[str, np.ndarray] = {}
    for v in used:
        if v in num:
            design[v] = _col(fn, v, df, v)[:, None]
            if np.ptp(design[v]) == 0:
                raise DataInsufficient(
                    f"sp.{fn}: {v!r} does not vary.",
                    recovery_hint="Drop the variable, or check the filter that "
                    "made it constant.",
                )
            continue
        codes, levels = pd.factorize(df[v], sort=True)
        if len(levels) < 2:
            raise DataInsufficient(
                f"sp.{fn}: the factor {v!r} has one level in the complete rows.",
                recovery_hint="Drop the term or check the missing values.",
            )
        if v not in ran and len(levels) > 50:
            raise _fail(
                fn,
                f"{v!r} has {len(levels)} levels.",
                "Name it in covariates= if it is numeric, or in random=.",
            )
        eye = np.eye(len(levels))[codes]
        design[v] = eye if v in ran else eye @ J.contrast(len(levels))

    def columns(t: str) -> np.ndarray:
        out = None
        for v in t.split(":"):
            out = design[v] if out is None else J.row_kron(out, design[v])
        assert out is not None
        return out

    built = {t: columns(t) for t in terms if t not in num}

    def fit(ts: Sequence[str]) -> Tuple[float, float]:
        blocks, scales = [], []
        cov = [t for t in ts if t in num]
        if cov:
            z, rank = J.whiten(np.column_stack([design[c] for c in cov]))
            if rank < len(cov):
                raise _fail(fn, f"the covariates {cov} are collinear.")
            blocks.append(z)
            scales.append(rc)
        for t in ts:
            if t in num:
                continue
            blocks.append(built[t])
            scales.append(rr if set(t.split(":")) & set(ran) else rf)
        if not blocks:
            return 0.0, 0.0
        return J.GModel(y, blocks, scales).log_bf(0 if seed is None else seed)

    base = fit(ran)
    free = [t for t in terms if t not in ran]
    if not free:
        raise _fail(fn, "the formula has only random factors.")
    sets = _hierarchical(free) if models == "hierarchical" else [free]
    if len(sets) > 400:
        raise _fail(
            fn,
            f"the formula has {len(sets)} hierarchical models.",
            "Use models='full' on the models of interest.",
        )
    rows: Dict[str, Tuple[float, float]] = {}
    for s in sets:
        bf = fit(s + ran)
        rows[" + ".join(s + ran)] = (bf[0] - base[0], float(np.hypot(bf[1], base[1])))
    return BayesFactorTestResult(
        test="analysis of variance",
        models=_models(rows),
        null=" + ".join(ran) if ran else "mean only",
        effect=pd.DataFrame(),
        n_obs=len(y),
        settings={
            "prior": f"Cauchy effects, scales {rf:.4g} (fixed)"
            + (f", {rr:.4g} (random)" if ran else "")
            + (f", {rc:.4g} (covariates)" if num else ""),
            "term_sets": [s + ran for s in sets] if len(sets) > 1 else None,
            "always": ran,
        },
    )


@records_provenance("sp.bf_regression")
def bf_regression(
    formula: str,
    data: pd.DataFrame,
    *,
    models: str = "all",
    scale: Union[str, float] = "medium",
) -> BayesFactorTestResult:
    """Default (JZS) Bayes factors for linear regression models.

    The slopes of each model are normal with covariance ``g sigma^2 (X'X /
    n)^-1`` and ``g`` is inverse-gamma(1/2, scale^2/2), a multivariate
    Cauchy prior. The Bayes factor depends on the data through ``R^2`` only.
    Counterpart of ``regressionBF`` and ``linearReg.R2stat`` in R's
    ``BayesFactor``; :func:`statspai.bma` averages over models under other
    priors.

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2 + x3"`` with numeric regressors.
    data : pd.DataFrame
    models : {'all', 'full'}, default 'all'
        ``'all'`` compares every subset of the regressors (at most 15).
    scale : {'medium', 'wide', 'ultrawide'} or float, default 'medium'
        sqrt(2)/4, 1/2, sqrt(2)/2.

    Returns
    -------
    BayesFactorTestResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(50, 2)), columns=["x1", "x2"])
    >>> df["y"] = 0.8 * df["x1"] + rng.normal(size=50)
    >>> out = sp.bf_regression("y ~ x1 + x2", df)
    >>> out.models["bf"].idxmax()
    'x1'

    References
    ----------
    liang2008mixtures, rouder2012regression
    """
    fn = "bf_regression"
    if models not in ("all", "full"):
        raise _fail(fn, f"models must be 'all' or 'full'; got {models!r}.")
    r = _scale(fn, scale, _C_SCALE)
    left, terms = _terms(fn, formula)
    if any(":" in t for t in terms):
        raise _fail(
            fn,
            "interactions must be columns of data.",
            "Create the product first, or use sp.bf_anova for factors.",
        )
    df, y = _frame(fn, data, left, terms)
    if models == "all" and len(terms) > 15:
        raise _fail(
            fn, f"{len(terms)} regressors give too many subsets.", "Use sp.bma."
        )
    x = np.column_stack([_col(fn, t, df, t) for t in terms])
    z, rank = J.whiten(x)
    n = len(y)
    if rank < len(terms) or n < len(terms) + 2:
        raise _fail(
            fn,
            "the regressors are collinear or too many for the observations.",
            "Drop the redundant columns.",
        )
    yc = y - y.mean()
    tss = float(yc @ yc)
    xc = x - x.mean(axis=0)
    sets = [list(terms)]
    if models == "all":
        sets = [
            list(c)
            for m in range(1, len(terms) + 1)
            for c in itertools.combinations(terms, m)
        ]
    rows, r2s = {}, []
    for s in sets:
        idx = [terms.index(t) for t in s]
        q = np.linalg.qr(xc[:, idx])[0]
        r2 = float(((q.T @ yc) ** 2).sum() / tss)
        p = len(s)

        def logf(u: np.ndarray, p: int = p, r2: float = r2) -> np.ndarray:
            ng = n * np.exp(u)
            return np.asarray(
                J.log_ig(u, r)
                + 0.5 * (n - 1 - p) * np.log1p(ng)
                - 0.5 * (n - 1) * np.log1p(ng * (1.0 - r2))
            )

        rows[" + ".join(s)] = J.log_integral(logf, -80.0, 160.0)
        r2s.append(r2)
    out = _models(rows)
    out["r2"] = r2s
    return BayesFactorTestResult(
        test="linear regression",
        models=out,
        null="mean only",
        effect=pd.DataFrame(),
        n_obs=n,
        settings={
            "prior": f"slopes multivariate Cauchy, scale {r:.4g}",
            "term_sets": sets if len(sets) > 1 else None,
            "always": [],
        },
    )
