"""Quantile treatment effect estimation.

Methods exposed by :func:`qte`
------------------------------
``'firpo_qte'``
    Firpo (2007) efficient **unconditional QTE**,
    ``F^-1_{Y(1)}(τ) − F^-1_{Y(0)}(τ)``, by propensity-score reweighting
    with ``D/p(X)`` and ``(1−D)/(1−p(X))``.
``'firpo_qtt'``
    Firpo (2007) **QTT**: same contrast among the treated, reweighting
    controls by ``p/(1−p)``.
``'conditional_qr'``
    Coefficient on ``D`` in a quantile regression of ``Y`` on ``D + X``
    (Koenker & Bassett 1978). A **conditional** QTE — a different estimand
    from Firpo's, with no causal reading absent rank invariance.
``'distribution'``
    IPW counterfactual-distribution estimator. Computes the **QTT**.

Also here
---------
:func:`qdid`
    **Quantile DiD (QDiD)**: the DiD contrast applied to quantiles,
    ``[Q₁₁(τ) − Q₁₀(τ)] − [Q₀₁(τ) − Q₀₀(τ)]``. Note this is *not*
    Changes-in-Changes: Athey & Imbens (2006) propose CiC and explicitly
    criticise QDiD. For CiC use :func:`statspai.cic`.

.. versionchanged:: 1.21.0
    ``method='quantile_regression'`` was labelled Firpo (2007) but computed
    the conditional estimand; it is renamed ``'conditional_qr'`` and the
    genuine Firpo estimators were added. :func:`qdid` no longer claims to
    implement Athey & Imbens (2006). See MIGRATION.md.

References
----------
firpo2007efficient, koenker1978regression, athey2006identification,
callaway2018quantile
"""

from __future__ import annotations

import warnings
from typing import Any, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._core import check_quantile_type, ecdf_at, quantile_type1

# ══════════════════════════════════════════════════════════════════════
#  QTEResult
# ══════════════════════════════════════════════════════════════════════


class QTEResult(ResultProtocolMixin):
    """Container for quantile treatment effect estimates.

    Attributes
    ----------
    quantiles : np.ndarray
        Quantile grid.
    effects : np.ndarray
        QTE point estimates.
    se : np.ndarray
        Bootstrap / analytical standard errors.
    ci_lower, ci_upper : np.ndarray
        Confidence interval bounds.
    ate : float
        Average treatment effect (for comparison).
    method : str
        Estimation method label.
    n_obs : int
        Sample size.
    alpha : float
        Significance level.

    Examples
    --------
    A :class:`QTEResult` is produced by estimators such as :func:`qte` and
    :func:`qdid`; inspect the quantile grid, per-quantile effects and the
    mean ATE:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> d = rng.integers(0, 2, n)
    >>> y = 1.0 + 1.5 * d + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"y": y, "d": d})
    >>> res = sp.qte(df, y="y", treatment="d",
    ...              quantiles=[0.25, 0.5, 0.75], n_boot=50, seed=0)
    >>> isinstance(res, sp.QTEResult)
    True
    >>> res.quantiles.tolist()
    [0.25, 0.5, 0.75]
    >>> res.effects.shape
    (3,)
    """

    def __init__(
        self,
        quantiles: np.ndarray,
        effects: np.ndarray,
        se: np.ndarray,
        ci_lower: np.ndarray,
        ci_upper: np.ndarray,
        ate: float,
        method: str,
        n_obs: int,
        alpha: float = 0.05,
        model_info: Optional[dict] = None,
        ci_lower_uniform: Optional[np.ndarray] = None,
        ci_upper_uniform: Optional[np.ndarray] = None,
        uniform_crit: float = float("nan"),
    ):
        self.quantiles = np.asarray(quantiles)
        self.effects = np.asarray(effects)
        self.se = np.asarray(se)
        self.ci_lower = np.asarray(ci_lower)
        self.ci_upper = np.asarray(ci_upper)
        self.ate = float(ate)
        self.method = method
        self.n_obs = int(n_obs)
        self.alpha = float(alpha)
        self.model_info = model_info or {}
        # Simultaneous band over the whole quantile grid. A pointwise band
        # covers each tau separately; claims like "the effect is zero at
        # every quantile" need this one. None when the estimator cannot
        # supply influence functions (bootstrap-only paths).
        self.ci_lower_uniform = (
            None if ci_lower_uniform is None else np.asarray(ci_lower_uniform)
        )
        self.ci_upper_uniform = (
            None if ci_upper_uniform is None else np.asarray(ci_upper_uniform)
        )
        self.uniform_crit = float(uniform_crit)

    # ── pretty printing ──────────────────────────────────────────── #

    @staticmethod
    def _stars(pv: float) -> str:
        if np.isnan(pv):
            return ""
        if pv < 0.01:
            return "***"
        if pv < 0.05:
            return "**"
        if pv < 0.1:
            return "*"
        return ""

    def summary(self) -> str:
        lines = []
        lines.append("━" * 64)
        lines.append(f"  {self.method}")
        lines.append("━" * 64)
        pct = f"{100 * (1 - self.alpha):g}"
        lines.append(
            f"  {'τ':>6s}  {'QTE':>10s}  {'SE':>9s}  "
            f"{'[' + str(pct) + '% CI]':>22s}"
        )
        lines.append("  " + "-" * 58)

        for i, tau in enumerate(self.quantiles):
            eff = self.effects[i]
            se_i = self.se[i]
            lo = self.ci_lower[i]
            hi = self.ci_upper[i]
            pv = 2 * stats.norm.sf(abs(eff / se_i)) if se_i > 0 else np.nan
            s = self._stars(pv)
            lines.append(
                f"  {tau:6.2f}  {eff:>10.4f}{s:<3s}  ({se_i:.4f})  "
                f"[{lo:.4f}, {hi:.4f}]"
            )

        lines.append("  " + "-" * 58)
        lines.append(f"  ATE (mean):  {self.ate:.4f}")
        lines.append(f"  Observations: {self.n_obs:,}")
        lines.append("━" * 64)
        lines.append("  * p<0.1, ** p<0.05, *** p<0.01")
        out = "\n".join(lines)
        print(out)
        return out

    def _repr_html_(self) -> str:
        """Jupyter notebook HTML rendering."""
        pct = f"{100 * (1 - self.alpha):g}"
        rows = ""
        for i, tau in enumerate(self.quantiles):
            eff = self.effects[i]
            se_i = self.se[i]
            lo = self.ci_lower[i]
            hi = self.ci_upper[i]
            pv = 2 * stats.norm.sf(abs(eff / se_i)) if se_i > 0 else np.nan
            s = self._stars(pv)
            rows += (
                f"<tr><td>{tau:.2f}</td><td>{eff:.4f}{s}</td>"
                f"<td>({se_i:.4f})</td><td>[{lo:.4f}, {hi:.4f}]</td></tr>\n"
            )
        return (
            f"<h4>{self.method}</h4>"
            f"<table><thead><tr><th>&tau;</th><th>QTE</th><th>SE</th>"
            f"<th>{pct}% CI</th></tr></thead><tbody>{rows}</tbody></table>"
            f"<p>ATE = {self.ate:.4f} &nbsp;|&nbsp; N = {self.n_obs:,}</p>"
        )

    def __repr__(self) -> str:
        return (
            f"QTEResult(method='{self.method}', "
            f"quantiles={list(self.quantiles)}, ate={self.ate:.4f})"
        )

    def to_frame(self) -> pd.DataFrame:
        """Tidy per-quantile table, including the uniform band when present."""
        out = pd.DataFrame(
            {
                "quantile": self.quantiles,
                "qte": self.effects,
                "se": self.se,
                "ci_lower": self.ci_lower,
                "ci_upper": self.ci_upper,
            }
        )
        if self.ci_lower_uniform is not None:
            out["ci_lower_uniform"] = self.ci_lower_uniform
            out["ci_upper_uniform"] = self.ci_upper_uniform
        return out

    @property
    def detail(self) -> pd.DataFrame:
        """Per-quantile table, the same as :meth:`to_frame` (a fresh copy).

        Named like ``CausalResult.detail`` so code written for the other
        result classes reads a QTE result the same way.
        """
        return self.to_frame()

    # ── functional (curve-level) inference ────────────────────────── #

    def test_no_effect(
        self, kind: str = "ks", n_boot: int = 1000, seed: int = 0
    ) -> Any:
        """Test ``QTE(tau) = 0 at EVERY tau`` against "somewhere non-zero".

        Not what a row of pointwise p-values tests: with 19 quantiles at the
        5% level, roughly one spurious rejection is expected under the null.
        Requires ``se='analytic'``.
        """
        return self._functional_test(None, kind, n_boot, seed)

    def test_constant_effect(
        self, kind: str = "ks", n_boot: int = 1000, seed: int = 0
    ) -> Any:
        """Test ``QTE(tau)`` is the same at every tau against "it varies".

        Rejecting means treatment does something an average effect cannot
        express. Failing to reject means the ATE is an adequate summary.
        """
        # The estimand is the DEVIATION from the average effect, whose
        # influence function is psi_ik - mean_j(psi_ij): the component common
        # to every quantile cancels. Using the raw psi would overstate the
        # variance and make the test useless (measured: 0.000 rejection under
        # its own null).
        influence = self._influence()
        centered_est = self.effects - float(np.mean(self.effects))
        centered_inf = influence - influence.mean(axis=1, keepdims=True)
        from ._core import functional_test

        return functional_test(
            centered_est,
            centered_inf,
            null=None,
            kind=kind,
            n_boot=n_boot,
            seed=seed,
        )

    def _influence(self) -> np.ndarray:
        influence = self.model_info.get("influence")
        if influence is None:
            raise ValueError(
                "Curve-level tests need influence functions, which only the "
                "analytic standard-error path produces. Re-run with "
                "se='analytic' (available for method='firpo_qte' / "
                "'firpo_qtt')."
            )
        return np.asarray(influence, dtype=float)

    def _functional_test(self, null: Any, kind: str, n_boot: int, seed: int) -> Any:
        from ._core import functional_test

        return functional_test(
            self.effects,
            self._influence(),
            null=null,
            kind=kind,
            n_boot=n_boot,
            seed=seed,
        )

    # ── plot ──────────────────────────────────────────────────────── #

    def plot(self, ax: Any = None) -> Any:
        """QTE plot with CI bands and ATE reference line.

        Returns (fig, ax).
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.get_figure()

        ax.plot(
            self.quantiles,
            self.effects,
            "o-",
            color="#2c7bb6",
            linewidth=2,
            markersize=5,
            label="QTE",
        )
        ax.fill_between(
            self.quantiles,
            self.ci_lower,
            self.ci_upper,
            alpha=0.2,
            color="#2c7bb6",
        )
        ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
        ax.axhline(
            self.ate,
            color="#d7191c",
            linestyle=":",
            linewidth=1.2,
            label=f"ATE = {self.ate:.4f}",
        )
        ax.set_xlabel("Quantile (τ)")
        ax.set_ylabel("Treatment Effect")
        ax.set_title(self.method)
        ax.legend()
        fig.tight_layout()
        return fig, ax


# ══════════════════════════════════════════════════════════════════════
#  Empirical quantile helpers
# ══════════════════════════════════════════════════════════════════════


def _quantile_func(x: np.ndarray, probs: np.ndarray) -> np.ndarray:
    xs = np.sort(x)
    cdf = np.arange(1, len(xs) + 1) / len(xs)
    return np.asarray(np.interp(probs, cdf, xs))


def _qdid_point(
    y00: np.ndarray,
    y01: np.ndarray,
    y10: np.ndarray,
    y11: np.ndarray,
    taus: np.ndarray,
    qtype: Optional[int],
    mdid: bool = False,
) -> np.ndarray:
    """QDiD (or MDiD) curve under the quantile convention ``qtype``.

    See :func:`qdid` for the conventions.
    """
    if mdid:
        # Treated pre-period sample shifted by the control mean change.
        cf = y10 + (np.mean(y01) - np.mean(y00))
        if qtype == 1:
            return np.asarray(quantile_type1(y11, taus) - quantile_type1(cf, taus))
        if qtype == 7:
            return np.asarray(np.quantile(y11, taus) - np.quantile(cf, taus))
        return np.asarray(_quantile_func(y11, taus) - _quantile_func(cf, taus))
    if qtype == 1:
        # qte >= 2.1.0: shift each treated pre-period outcome by the control
        # change at its own rank, then compare type-1 quantiles.
        u = ecdf_at(y10, y10)
        cf = y10 + quantile_type1(y01, u) - quantile_type1(y00, u)
        return np.asarray(quantile_type1(y11, taus) - quantile_type1(cf, taus))
    if qtype == 7:

        def q(x: np.ndarray) -> np.ndarray:
            return np.asarray(np.quantile(x, taus))

    else:

        def q(x: np.ndarray) -> np.ndarray:
            return _quantile_func(x, taus)

    return np.asarray(q(y11) - q(y10) - (q(y01) - q(y00)))


# ══════════════════════════════════════════════════════════════════════
#  Quantile DID
# ══════════════════════════════════════════════════════════════════════


def qdid(
    data: pd.DataFrame,
    y: str,
    group: str,
    time: str,
    quantiles: Optional[List[float]] = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "qdid",
    quantile_type: Optional[Literal[7, 1]] = 1,
    id: Optional[str] = None,
) -> Any:
    """Quantile Difference-in-Differences (QDiD) and its alternatives.

    .. warning::

        **This is not Changes-in-Changes.** Versions <= 1.20.0 described and
        labelled this function as Athey & Imbens (2006) CiC. It is not:
        Athey & Imbens propose CiC *instead of* QDiD and criticise QDiD
        directly, because differencing quantiles presumes the untreated
        outcome distribution shifts by the same amount at every rank. R's
        ``qte`` package keeps ``QDiD()`` and ``CiC()`` separate for the same
        reason. The numbers never changed -- only the attribution. Use
        ``method='cic'`` for changes-in-changes.

    ``method='cic'`` delegates to :func:`statspai.cic` and returns its
    ``CausalResult``. ``method='mdid'`` is mean DiD applied to the whole
    distribution, as in ``qte::mdid``. ``method='ddid2'`` is the
    distributional DiD of Callaway, Li and Oka (2018), ``qte::ddid2`` (named
    ``ddid`` since qte 2.0.0); it needs a balanced panel and ``id=``.

    Without treatment, a treated unit at rank ``u`` of its pre-period
    distribution is assumed to change as the control quantiles at that rank
    do. Each treated pre-period outcome ``y`` becomes
    ``y + Q01(u) - Q00(u)`` with ``u = F10(y)``, and

    ``QTT(τ) = Q11(τ) - (τ-quantile of these counterfactual outcomes)``.

    In a continuous distribution where the counterfactual keeps the order of
    the outcomes this is the contrast of four quantiles,
    ``Q11(τ) - Q10(τ) - [Q01(τ) - Q00(τ)]``, which ``quantile_type=7`` and
    ``None`` compute directly. An outcome with many equal values has no
    unique rank there, and the function warns.

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome variable.
    group : str
        Binary group indicator (0 = control, 1 = treated).
    time : str
        Binary time indicator (0 = pre, 1 = post).
    quantiles : list of float, optional
        Defaults to ``[0.1, 0.25, 0.5, 0.75, 0.9]``.
    n_boot : int
        Bootstrap replications.
    alpha : float
        Significance level.
    seed : int
        Random seed.
    method : {'qdid', 'mdid', 'ddid2', 'cic'}, default 'qdid'
        ``'qdid'`` is quantile DiD. ``'mdid'`` is mean DiD: the untreated
        post-period distribution of the treated is their pre-period
        distribution shifted by the control group's mean change, so
        ``QTT(tau) = Q11(tau) - Q(y10 + mean(y01) - mean(y00), tau)``. It
        is stronger than parallel trends in means, because it also fixes
        the shape of that distribution. ``'ddid2'`` is the distributional
        DiD of Callaway, Li and Oka (2018). It assumes distributional
        parallel trends and that the dependence between the untreated
        change and the pre-period rank is the same in both groups. Each
        control unit ``j`` gives a counterfactual
        ``(y01_j - y00_j) + Q10(F00(y00_j))``, with ``F00`` the ECDF of the
        control pre-period outcomes and ``Q10`` the type-1 quantile of the
        treated pre-period outcomes. The QTT is ``Q11(tau)`` minus the
        type-1 quantile of those counterfactuals. It needs ``id=`` and a
        balanced panel. ``'cic'`` delegates to :func:`statspai.cic`.
    quantile_type : {1, 7, None}, default 1
        Which quantile convention, and so which reference, the curve
        follows. ``method='qdid'``, ``'mdid'`` and ``'ddid2'`` only. For
        ``'mdid'``, ``7`` reproduces ``qte::MDiD`` 1.3.1 and ``1``
        reproduces ``qte::mdid`` 2.1.0 (type-1 quantiles of the shifted
        sample); ``None`` uses the same shifted sample with the
        interpolated convention below. For ``'ddid2'``, ``1`` (and
        ``None``, as there is no older behaviour to keep) reproduces
        ``qte::ddid`` 2.1.0 and ``7`` reproduces ``qte::ddid2`` 1.3.1,
        which takes ``Q11`` as a type-7 quantile. The rest of this entry
        describes ``'qdid'``.

        ``1``
            The construction above, with ``F10`` the right-continuous ECDF
            of the treated pre-period outcomes and ``Q`` the type-1
            quantile (the smallest order statistic whose ECDF reaches the
            level). Reproduces ``qte::qdid`` 2.1.0.
        ``7``
            The contrast of four quantiles with R's default type-7
            quantiles. Reproduces ``qte::QDiD`` 1.3.1.
        ``None``
            The same contrast with a linear interpolation of the empirical
            CDF through ``(k / n, x_(k))``, the default through 1.63. No
            other program computes it.

        With mass points the three choices part widely (by about 3e3 at
        the low quantiles of ``lalonde.psid.panel`` earnings).

        The bootstrap replicates use the same convention. The reported
        ``ate`` (the mean DiD) does not depend on it, except under
        ``'ddid2'`` with ``quantile_type`` 1 or None. There it is the ATT
        that ``qte::ddid`` 2.1.0 reports: the mean of ``y11`` minus the
        mean of the counterfactual sample.
    id : str, optional
        Unit identifier. Required by ``method='ddid2'``, whose bootstrap
        resamples whole units within each group; rejected by the other
        methods, which use only the four cell distributions. ``'ddid2'``
        takes no covariates, so ``qte::ddid(xformula=)`` has no
        counterpart here.

    Notes
    -----
    Standard errors come from this function's own bootstrap. They are not
    meant to equal qte's, which uses a different (and also random)
    bootstrap. For ``'ddid2'`` both resample units within groups, and
    the two sets of standard errors agree up to Monte Carlo error. The
    point estimates are deterministic and are pinned to qte by
    ``tests/reference_parity/test_qte21_parity.py``,
    ``test_qdid_qte131_parity.py`` and ``test_qdid_ddid2_parity.py``.

    Returns
    -------
    QTEResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> g = rng.integers(0, 2, n)
    >>> t = rng.integers(0, 2, n)
    >>> y = (1.0 + 0.5 * g + 0.3 * t + 2.0 * g * t
    ...      + rng.normal(0, 1, n))
    >>> df = pd.DataFrame({"y": y, "g": g, "t": t})
    >>> res = sp.qdid(df, y="y", group="g", time="t",
    ...               quantiles=[0.25, 0.5, 0.75], n_boot=50)
    >>> round(res.ate, 2)  # true effect = 2.0
    2.14
    >>> np.round(res.effects, 2)  # QTE at each quantile
    array([2.01, 1.87, 2.27])
    """
    if method not in ("qdid", "mdid", "ddid2", "cic"):
        raise ValueError(
            f"method must be 'qdid', 'mdid', 'ddid2' or 'cic', got {method!r}."
        )
    check_quantile_type(quantile_type, "sp.qdid", allow_none=True)
    if method == "ddid2":
        return _qdid_ddid2(
            data, y, group, time, id, quantiles, n_boot, alpha, seed, quantile_type
        )
    if id is not None:
        raise MethodIncompatibility(
            f"sp.qdid: id= is used by method='ddid2' only; method={method!r} "
            "compares the four cell distributions and ignores unit links.",
            recovery_hint="Drop id=, or use method='ddid2' on a balanced panel.",
            diagnostics={"method": method, "id": id},
        )
    if method == "cic":
        if quantile_type not in (None, 1):
            raise MethodIncompatibility(
                "sp.qdid: quantile_type= applies to method='qdid', 'mdid' or "
                "'ddid2' only; method='cic' delegates to sp.cic, which has its "
                "own exact-rank rule.",
                recovery_hint="Drop quantile_type= or use method='qdid'.",
                diagnostics={"method": method, "quantile_type": quantile_type},
            )
        # Delegate rather than keep a second changes-in-changes
        # implementation (CLAUDE.md §12). sp.cic takes the same signature.
        from ..did import cic as _cic

        return _cic(
            data,
            y=y,
            group=group,
            time=time,
            quantiles=quantiles,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )

    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    taus = np.asarray(quantiles)

    df = data[[y, group, time]].dropna()
    gv = df[group].astype(int).values
    tv = df[time].astype(int).values
    yv = df[y].values.astype(float)

    y00 = yv[(gv == 0) & (tv == 0)]
    y01 = yv[(gv == 0) & (tv == 1)]
    y10 = yv[(gv == 1) & (tv == 0)]
    y11 = yv[(gv == 1) & (tv == 1)]

    for label, arr in [
        ("control-pre", y00),
        ("control-post", y01),
        ("treated-pre", y10),
        ("treated-post", y11),
    ]:
        if len(arr) < 2:
            raise ValueError(f"Too few observations in {label} cell ({len(arr)}).")

    qtype = None if quantile_type is None else int(quantile_type)
    is_mdid = method == "mdid"
    tied = float(np.unique(y10, return_counts=True)[1].max()) / len(y10)
    if qtype == 1 and not is_mdid and tied > 0.2:
        warnings.warn(
            f"qdid: {tied:.0%} of the treated pre-period outcomes share one "
            "value. They all get the same rank, so their counterfactual "
            "change is read at a single control quantile and the effects at "
            "low quantiles can be far off. QDiD assumes a continuous outcome. "
            "Compare with quantile_type=7, or use method='cic'. The mean "
            "DiD (`ate`) is not affected.",
            AssumptionWarning,
            stacklevel=2,
        )
    qte_point = _qdid_point(y00, y01, y10, y11, taus, qtype, is_mdid)
    ate = float(np.mean(y11) - np.mean(y10) - (np.mean(y01) - np.mean(y00)))

    # Bootstrap
    rng = np.random.RandomState(seed)
    idx00 = np.where((gv == 0) & (tv == 0))[0]
    idx01 = np.where((gv == 0) & (tv == 1))[0]
    idx10 = np.where((gv == 1) & (tv == 0))[0]
    idx11 = np.where((gv == 1) & (tv == 1))[0]

    boot = np.empty((n_boot, len(taus)))
    for b in range(n_boot):
        b00 = yv[rng.choice(idx00, len(idx00), replace=True)]
        b01 = yv[rng.choice(idx01, len(idx01), replace=True)]
        b10 = yv[rng.choice(idx10, len(idx10), replace=True)]
        b11 = yv[rng.choice(idx11, len(idx11), replace=True)]
        boot[b] = _qdid_point(b00, b01, b10, b11, taus, qtype, is_mdid)

    se = np.std(boot, axis=0, ddof=1)
    ci_lo = np.percentile(boot, 100 * alpha / 2, axis=0)
    ci_hi = np.percentile(boot, 100 * (1 - alpha / 2), axis=0)

    return QTEResult(
        quantiles=taus,
        effects=qte_point,
        se=se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ate=ate,
        method="Mean DiD (MDiD) QTT" if is_mdid else "Quantile DiD (QDiD)",
        n_obs=len(df),
        alpha=alpha,
        model_info={
            "n_boot": n_boot,
            "quantile_type": qtype,
            "method": method,
            "tie_fraction_max": tied,
        },
    )


def _qdid_ddid2(
    data: pd.DataFrame,
    y: str,
    group: str,
    time: str,
    id: Optional[str],
    quantiles: Optional[List[float]],
    n_boot: int,
    alpha: float,
    seed: int,
    quantile_type: Optional[int],
) -> QTEResult:
    """``sp.qdid(method='ddid2')``; the estimator lives in ``_ddid.py``."""
    from ._ddid import ddid2_cells, ddid2_fit

    if id is None:
        raise MethodIncompatibility(
            "sp.qdid(method='ddid2') needs id=: the estimator uses each "
            "control unit's own change between the two periods.",
            recovery_hint="Pass id='<unit column>' with a balanced two-period "
            "panel, or use method='qdid' / 'mdid' for repeated cross sections.",
            diagnostics={"method": "ddid2"},
        )
    taus = np.asarray([0.1, 0.25, 0.5, 0.75, 0.9] if quantiles is None else quantiles)
    qtype = 1 if quantile_type is None else int(quantile_type)
    cells = ddid2_cells(data, y, group, time, id)
    fit = ddid2_fit(cells, taus, qtype, n_boot, alpha, seed)
    return QTEResult(
        quantiles=taus,
        effects=fit["effects"],
        se=fit["se"],
        ci_lower=fit["ci_lower"],
        ci_upper=fit["ci_upper"],
        ate=fit["ate"],
        method="Distributional DiD QTT (Callaway, Li and Oka 2018)",
        n_obs=cells["n_obs"],
        alpha=alpha,
        model_info={
            "n_boot": n_boot,
            "quantile_type": qtype,
            "method": "ddid2",
            "n_treated": fit["n_treated"],
            "n_control": fit["n_control"],
            "bootstrap": "units resampled within group",
        },
    )


# ══════════════════════════════════════════════════════════════════════
#  QTE via Quantile Regression (Firpo 2007)
# ══════════════════════════════════════════════════════════════════════


def _qreg_coef(y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    """Quantile-regression coefficients: the exact check-function minimiser.

    Delegates to the solver of ``sp.qreg`` (``regression.quantile._qreg_fit``,
    the dual LP finished at its vertex), which matches ``quantreg::rq``. Until
    2026-10-27 this was an iteratively reweighted least-squares loop stopped
    at a coefficient change of 1e-6, which lands near the minimiser but not
    on it (off by up to 0.04 on a 500-row example).
    """
    from ..regression.quantile import _qreg_fit

    return np.asarray(_qreg_fit(np.asarray(y, float), np.asarray(X, float), tau))


_QTE_METHODS = ("firpo_qte", "firpo_qtt", "conditional_qr", "distribution")


@accepts_aliases(covariates="controls", treat="treatment")
@_expands_categorical("controls")
def qte(
    data: pd.DataFrame,
    y: str,
    treatment: str,
    quantiles: Optional[List[float]] = None,
    method: str = "firpo_qte",
    controls: Optional[List[str]] = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
    se: Literal["auto", "analytic", "bootstrap", "ivqte"] = "auto",
    trim: float = 0.001,
    trim_method: str = "clip",
    *,
    parity: Optional[Literal["stata"]] = None,
) -> QTEResult:
    """Quantile treatment effect estimation.

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome variable.
    treatment : str
        Binary treatment indicator.
    quantiles : list of float, optional
        Defaults to ``[0.1, 0.25, 0.5, 0.75, 0.9]``.
    method : {'firpo_qte', 'firpo_qtt', 'conditional_qr', 'distribution'}
        Which estimand to compute. **The default changed in 1.21.0** from
        the conditional quantile regression to ``'firpo_qte'``; see Notes.

        ``'firpo_qte'``
            Firpo (2007) efficient **unconditional QTE**:
            ``F^-1_{Y(1)}(tau) - F^-1_{Y(0)}(tau)``, propensity-score
            reweighted with ``D/p`` and ``(1-D)/(1-p)``.
        ``'firpo_qtt'``
            Firpo (2007) **QTT**, i.e. the same contrast among the treated,
            reweighting controls by ``p/(1-p)``.
        ``'conditional_qr'``
            Coefficient on ``D`` in a quantile regression of ``Y`` on
            ``D + controls`` (Koenker & Bassett 1978). This is a
            **conditional** QTE and is not Firpo's estimator.
        ``'distribution'``
            IPW counterfactual-distribution estimator. This computes the
            **QTT**, not the QTE.
    controls : list of str, optional
        Covariates. Enter the propensity model for the Firpo/distribution
        methods and the design matrix for ``'conditional_qr'``.
    n_boot : int
        Bootstrap replications.
    alpha : float
        Significance level.
    seed : int
        Random seed.
    se : {'auto', 'analytic', 'bootstrap', 'ivqte'}
        Standard-error method for the Firpo estimators. ``'auto'`` uses the
        analytic influence function without covariates and the bootstrap with
        them. With ``controls`` the analytic influence function stacks the
        propensity logit's score with the quantile equations, so the
        first-stage estimation of ``p(X)`` is accounted for (it lowers the
        variance). Ignored by the other methods, which are bootstrap-only.

        Stata ``ivqte, variance`` reports larger standard errors: its
        plug-in formula (``as_var1`` in ``ivqte.ado`` 2.1.15) *adds* the
        term ``E[p(1-p)(fi1/p + fi0/(1-p))^2]``, with
        ``fi_d = (tau - P(Y <= q_d | X, D = d)) / f_d(q_d)``, to the
        known-score variance where the efficient variance subtracts it.
        In a Monte Carlo of 200 ``ivqte`` runs in Stata 18 (n = 3,000,
        correctly specified logit) its mean reported SE was 0.129 / 0.117 /
        0.130 at tau = .25 / .5 / .75 against a sampling SD of its own
        estimates of 0.079 / 0.062 / 0.079; this estimator's SE tracks the
        sampling SD. ``se='ivqte'`` returns Stata's numbers, for comparison
        with ``ivqte`` output only; it needs ``parity='stata'`` and
        ``controls``. A few quantiles can still differ in the third digit:
        whether ``ivqte`` counts the observation at the quantile as below
        it depends on its rounding.

        .. versionchanged:: 1.50
           With ``controls`` the analytic SE treated the fitted ``p(X)``
           as known, which overstated it (0.0699 against 0.0655 at the
           first quartile of the Cameron-Trivedi MEPS example).
    trim : float, default 0.001
        Propensity-score bound for the Firpo estimators with ``controls``:
        fitted scores outside ``[trim, 1 - trim]`` are handled by
        ``trim_method``. Must lie in ``[0, 0.5)``. Without controls the
        score is the constant treated share and is not trimmed.
    trim_method : {'clip', 'drop'}, default 'clip'
        ``'clip'`` moves out-of-range scores to the bound and keeps the
        rows (a clipped control keeps a weight of about one, so on data
        with poor overlap the estimate stays close to the raw quantile
        difference). ``'drop'`` removes those rows before the quantiles
        are computed, keeping the original scores of the other rows: the
        rule of Stata ``ivqte, trim()``, whose default is the same 0.001.
        Either way the counts are in ``model_info['n_trimmed_low']`` /
        ``['n_trimmed_high']`` and a warning reports them. The bootstrap
        applies the same rule in every replicate.
    parity : {'stata'}, optional
        For ``method='firpo_qte'`` with ``controls``: the quantiles of Stata
        ``ivqte``. It drops rows outside the bound (``trim_method='drop'``
        whatever is passed) and then shifts the weights of the rows left by
        ``c = mean(D/p - (1-D)/(1-p))``, down for the treated and up for the
        controls, so that the two arms have the same total. ``c`` is zero in
        expectation at the true score, but a step function can move by a
        whole data point: on the LaLonde-CPS sample with many scores near the
        bound the shift changes the quantile effects by 1 to 5 percent. Standard
        errors stay those of this function and account for the shift. The
        default keeps the unshifted weights of [@firpo2007efficient].

    Returns
    -------
    QTEResult

    Notes
    -----
    .. versionchanged:: 1.21.0
        ``method='quantile_regression'`` was documented and labelled as
        Firpo (2007) but computed the coefficient on ``D`` in a
        *conditional* quantile regression — a different estimand with no
        causal interpretation absent rank invariance. It is renamed
        ``'conditional_qr'``, the Firpo attribution is removed from it,
        and the genuine Firpo estimators are available as ``'firpo_qte'`` /
        ``'firpo_qtt'``. ``method='distribution'`` is unchanged numerically
        but is now correctly labelled QTT rather than QTE.

    .. versionchanged:: 1.41
        The old name ``method='quantile_regression'`` (deprecated in 1.21)
        is removed and raises :class:`statspai.exceptions.MethodIncompatibility`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 2000
    >>> d = rng.integers(0, 2, n)
    >>> y = 1.0 + 1.5 * d + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"y": y, "d": d})
    >>> res = sp.qte(df, y="y", treatment="d", quantiles=[0.25, 0.5, 0.75])
    >>> bool(np.all(np.abs(res.effects - 1.5) < 0.25))  # true effect = 1.5
    True

    References
    ----------
    firpo2007efficient, koenker1978regression
    """
    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    taus = np.asarray(quantiles, dtype=float)
    if np.any((taus <= 0) | (taus >= 1)):
        raise ValueError(
            f"sp.qte: quantiles must lie strictly inside (0, 1); got {taus.tolist()}."
        )

    if method == "quantile_regression":
        raise MethodIncompatibility(
            "sp.qte(method='quantile_regression') was removed in 1.41 (it "
            "was deprecated in 1.21). It was labelled Firpo (2007) but "
            "computed a CONDITIONAL quantile treatment effect.",
            recovery_hint="Use method='conditional_qr' for the same numbers "
            "under the correct name, or method='firpo_qte' for the Firpo "
            "(2007) unconditional QTE. See MIGRATION.md.",
            diagnostics={"method": method, "valid_methods": list(_QTE_METHODS)},
        )
    if method not in _QTE_METHODS:
        raise MethodIncompatibility(
            f"Unknown QTE method {method!r}. Use one of {_QTE_METHODS}.",
            recovery_hint=f"Pass method= one of {', '.join(_QTE_METHODS)}.",
            diagnostics={"method": method, "valid_methods": list(_QTE_METHODS)},
        )

    cols = [y, treatment] + (controls or [])
    df = data[cols].dropna()
    yv = df[y].values.astype(float)
    # check before converting: astype(int) would truncate 0.6 to 0
    dv_raw = df[treatment].to_numpy(dtype=float)
    if not np.all(np.isin(dv_raw, (0.0, 1.0))):
        raise ValueError("treatment must be binary (0/1).")
    dv = dv_raw.astype(int)

    if parity not in (None, "stata"):
        raise MethodIncompatibility(
            f"sp.qte: parity must be None or 'stata', got {parity!r}."
        )
    if parity == "stata":
        if method != "firpo_qte":
            raise MethodIncompatibility(
                f"sp.qte: parity='stata' is the Firpo QTE of ivqte; got "
                f"method={method!r}.",
                recovery_hint="Use method='firpo_qte', or drop parity=.",
                diagnostics={"method": method},
            )
        trim_method = "drop"

    if method in ("firpo_qte", "firpo_qtt"):
        return _qte_firpo(
            df,
            yv,
            dv,
            taus,
            y,
            controls,
            method,
            n_boot,
            alpha,
            seed,
            se,
            *_check_trim(trim, trim_method),
            equalize=parity == "stata",
        )
    if trim != 0.001 or trim_method != "clip":
        raise MethodIncompatibility(
            f"sp.qte: trim= / trim_method= apply to the Firpo estimators "
            f"only; method={method!r} does not trim a propensity score.",
            recovery_hint="Use method='firpo_qte' or 'firpo_qtt', or drop "
            "trim= / trim_method=.",
            diagnostics={"method": method},
        )
    if method == "conditional_qr":
        return _qte_qreg(df, yv, dv, taus, y, treatment, controls, n_boot, alpha, seed)
    if method == "distribution":
        return _qte_distribution(
            df, yv, dv, taus, y, treatment, controls, n_boot, alpha, seed
        )
    raise AssertionError(method)  # pragma: no cover - validated above


def _check_trim(trim: Any, trim_method: Any) -> Tuple[float, str]:
    """Validate ``trim`` / ``trim_method`` of the Firpo estimators."""
    if trim_method not in ("clip", "drop"):
        raise MethodIncompatibility(
            f"sp.qte: trim_method must be 'clip' or 'drop', got {trim_method!r}.",
            recovery_hint="Use trim_method='drop' for the Stata ivqte rule.",
            diagnostics={"trim_method": trim_method},
        )
    try:
        t = float(trim)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"sp.qte: trim must be a number in [0, 0.5), got {trim!r}."
        ) from exc
    if not (0.0 <= t < 0.5):
        raise MethodIncompatibility(
            f"sp.qte: trim must be a number in [0, 0.5), got {trim!r}."
        )
    return t, trim_method


def _qte_firpo(
    df: pd.DataFrame,
    yv: np.ndarray,
    dv: np.ndarray,
    taus: np.ndarray,
    y_col: str,
    controls: Optional[List[str]],
    method: str,
    n_boot: int,
    alpha: float,
    seed: int,
    se: str,
    trim: float = 0.001,
    trim_method: str = "clip",
    equalize: bool = False,
) -> QTEResult:
    """Firpo (2007) efficient unconditional QTE / QTT."""
    from ._firpo import (
        firpo_influence_se,
        firpo_quantiles,
        firpo_weights,
        logit_pscore,
        trim_pscore,
    )

    estimand = "qte" if method == "firpo_qte" else "qtt"
    X = df[controls].values.astype(float) if controls else None
    n_input = len(yv)
    # the bootstrap resamples the input rows and re-applies the trim rule
    y_in, d_in, X_in = yv, dv, X
    n_low = n_high = 0
    p_raw = keep = None
    if X is None:
        pscore = logit_pscore(None, dv)
    else:
        p_raw = logit_pscore(X, dv, trim=None)
        pscore, keep, n_low, n_high = trim_pscore(p_raw, trim, trim_method)
        if not keep.all():
            yv, dv, X = yv[keep], dv[keep], X[keep]
            if dv.min() == dv.max():
                raise DataInsufficient(
                    f"sp.qte({method}): trim_method='drop' with trim={trim} "
                    f"removed every {'control' if dv.min() == 1 else 'treated'}"
                    " unit; the propensity model leaves no overlap.",
                    recovery_hint="Lower trim=, simplify the propensity "
                    "model, or use trim_method='clip'.",
                    diagnostics={"n_trimmed_low": n_low, "n_trimmed_high": n_high},
                )
        if n_low + n_high:
            action = "clipped to the bound" if trim_method == "clip" else "dropped"
            hint = (
                " trim_method='drop' removes them instead (Stata ivqte's rule)."
                if trim_method == "clip"
                else ""
            )
            warnings.warn(
                f"sp.qte({method}): {n_low + n_high} of {n_input} propensity "
                f"scores lie outside [{trim}, {1 - trim}] ({n_low} below, "
                f"{n_high} above) and were {action}.{hint}",
                AssumptionWarning,
                stacklevel=3,
            )

    q1, q0 = firpo_quantiles(yv, dv, pscore, taus, estimand, equalize)
    effects = q1 - q0

    w1, w0 = firpo_weights(dv, pscore, estimand, equalize)
    ate = float(np.sum(w1 * yv) / np.sum(w1) - np.sum(w0 * yv) / np.sum(w0))

    if se == "auto":
        se = "bootstrap" if controls else "analytic"
    if se not in ("analytic", "bootstrap", "ivqte"):
        raise ValueError(
            f"se must be 'auto', 'analytic', 'bootstrap' or 'ivqte', got {se!r}"
        )
    if se == "ivqte" and (X is None or not equalize):
        raise MethodIncompatibility(
            "sp.qte: se='ivqte' is the variance formula of Stata ivqte; it "
            "goes with parity='stata' and controls=.",
            recovery_hint="Pass parity='stata' and controls=, or se='analytic'.",
            diagnostics={"controls": controls, "method": method},
        )

    uni_lo = uni_hi = None
    uni_crit = float("nan")
    influence = None
    if se == "ivqte":
        from ._firpo import firpo_ivqte_se

        assert X is not None
        se_arr = firpo_ivqte_se(yv, dv, X, pscore, taus, q1, q0)
        z = stats.norm.ppf(1 - alpha / 2)
        ci_lo, ci_hi = effects - z * se_arr, effects + z * se_arr
    elif se == "analytic":
        from ._core import uniform_band
        from ._firpo import firpo_influence_matrix

        if X is None:
            # constant share: with self-normalised weights the estimated
            # p cancels, so the known-score influence function is exact
            se_arr = firpo_influence_se(yv, dv, pscore, taus, q1, q0, estimand)
            influence = firpo_influence_matrix(yv, dv, pscore, taus, q1, q0, estimand)
        else:
            # fitted logit: stack its score with the quantile equations
            # (the known-score form ignores the first stage and overstates
            # the variance)
            from ._firpo import firpo_influence_logit

            assert p_raw is not None and keep is not None and X_in is not None
            p_used = p_raw.copy()
            p_used[keep] = pscore
            influence = firpo_influence_logit(
                y_in,
                d_in,
                X_in,
                p_raw,
                p_used,
                keep,
                taus,
                q1,
                q0,
                estimand,
                equalize,
            )
            se_arr = np.std(influence, axis=0, ddof=1) / np.sqrt(len(y_in))
        z = stats.norm.ppf(1 - alpha / 2)
        ci_lo, ci_hi = effects - z * se_arr, effects + z * se_arr
        # Simultaneous band over the whole quantile grid (WP-7). Only the
        # analytic path can supply it: it needs influence functions.
        if np.isfinite(influence).all() and len(taus) > 1:
            uni_lo, uni_hi, _, uni_crit = uniform_band(
                effects, influence, alpha=alpha, seed=seed
            )
    else:
        rng = np.random.RandomState(seed)
        n = len(y_in)
        boot = np.full((n_boot, len(taus)), np.nan)
        for b in range(n_boot):
            idx = rng.choice(n, n, replace=True)
            db = d_in[idx]
            if db.min() == db.max():
                continue
            yb = y_in[idx]
            try:
                if X_in is None:
                    pb = logit_pscore(None, db)
                else:
                    pb, kb, _, _ = trim_pscore(
                        logit_pscore(X_in[idx], db, trim=None), trim, trim_method
                    )
                    yb, db = yb[kb], db[kb]
                    if db.size == 0 or db.min() == db.max():
                        continue
                qb1, qb0 = firpo_quantiles(yb, db, pb, taus, estimand, equalize)
                boot[b] = qb1 - qb0
            except ValueError:
                continue
        n_ok = np.isfinite(boot).sum(axis=0)
        if (n_ok < 2).any():
            warnings.warn(
                f"sp.qte({method}): bootstrap collapsed for "
                f"{int((n_ok < 2).sum())}/{len(taus)} quantile(s); those SEs "
                "are NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        se_arr = np.where(n_ok >= 2, np.nanstd(boot, axis=0, ddof=1), np.nan)
        ci_lo = np.nanpercentile(boot, 100 * alpha / 2, axis=0)
        ci_hi = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=0)

    label = (
        "Unconditional QTE (Firpo, 2007)"
        if estimand == "qte"
        else "QTT on the treated (Firpo, 2007)"
    )
    return QTEResult(
        quantiles=taus,
        effects=effects,
        se=se_arr,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ate=ate,
        method=label,
        n_obs=len(yv),
        alpha=alpha,
        model_info={
            "controls": controls,
            "estimand": estimand,
            "se_method": se,
            "n_boot": n_boot if se == "bootstrap" else None,
            "pscore_min": float(pscore.min()),
            "pscore_max": float(pscore.max()),
            "influence": influence,
            "trim": trim if X is not None else None,
            "trim_method": trim_method if X is not None else None,
            "n_trimmed_low": n_low,
            "n_trimmed_high": n_high,
            "n_obs_input": n_input,
            "parity": "stata" if equalize else None,
        },
        ci_lower_uniform=uni_lo,
        ci_upper_uniform=uni_hi,
        uniform_crit=uni_crit,
    )


def _qte_qreg(
    df: pd.DataFrame,
    yv: np.ndarray,
    dv: np.ndarray,
    taus: np.ndarray,
    y_col: str,
    treat_col: str,
    controls: Optional[List[str]],
    n_boot: int,
    alpha: float,
    seed: int,
) -> QTEResult:
    """QTE via quantile regression."""
    # Build design matrix: [intercept, treatment, controls...]
    X_cols = [treat_col] + (controls or [])
    X = np.column_stack([np.ones(len(yv)), df[X_cols].values.astype(float)])
    treat_idx = 1  # treatment is the second column

    # Point estimates
    qte_point = np.empty(len(taus))
    for i, tau in enumerate(taus):
        beta = _qreg_coef(yv, X, tau)
        qte_point[i] = beta[treat_idx]

    ate = float(np.mean(yv[dv == 1]) - np.mean(yv[dv == 0]))

    # Bootstrap
    rng = np.random.RandomState(seed)
    boot = np.empty((n_boot, len(taus)))
    n = len(yv)
    for b in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yb = yv[idx]
        Xb = X[idx]
        for i, tau in enumerate(taus):
            beta = _qreg_coef(yb, Xb, tau)
            boot[b, i] = beta[treat_idx]

    se = np.std(boot, axis=0, ddof=1)
    ci_lo = np.percentile(boot, 100 * alpha / 2, axis=0)
    ci_hi = np.percentile(boot, 100 * (1 - alpha / 2), axis=0)

    return QTEResult(
        quantiles=taus,
        effects=qte_point,
        se=se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ate=ate,
        method="Conditional QTE via Quantile Regression (Koenker & Bassett, 1978)",
        n_obs=len(df),
        alpha=alpha,
        model_info={"n_boot": n_boot, "controls": controls},
    )


def _qte_distribution(
    df: pd.DataFrame,
    yv: np.ndarray,
    dv: np.ndarray,
    taus: np.ndarray,
    y_col: str,
    treat_col: str,
    controls: Optional[List[str]],
    n_boot: int,
    alpha: float,
    seed: int,
) -> QTEResult:
    """QTE via propensity-score reweighting (distribution method)."""
    from ._firpo import logit_pscore

    # the maximum-likelihood logit; a quasi-Newton search that stopped early
    # moved the estimates with the units of the controls until 2026-12-27
    Xc = df[controls].values.astype(float) if controls else None
    pscore = logit_pscore(Xc, dv, trim=0.01)

    def _weighted_quantiles(
        y_: np.ndarray,
        d_: np.ndarray,
        ps_: np.ndarray,
        taus_: np.ndarray,
    ) -> np.ndarray:
        """IPW-based quantile estimates for treated and counterfactual."""
        # Treated quantiles (unweighted among treated)
        y1 = y_[d_ == 1]
        q1 = _quantile_func(y1, taus_)

        # Counterfactual quantiles via IPW reweighting of controls
        y0 = y_[d_ == 0]
        w0 = ps_[d_ == 0] / (1 - ps_[d_ == 0])
        # Weighted quantile function
        order = np.argsort(y0)
        y0s = y0[order]
        w0s = w0[order]
        wcdf = np.cumsum(w0s) / np.sum(w0s)
        q0 = np.interp(taus_, wcdf, y0s)
        return np.asarray(q1 - q0)

    qte_point = _weighted_quantiles(yv, dv, pscore, taus)
    ate = float(
        np.mean(yv[dv == 1])
        - np.sum(yv[dv == 0] * pscore[dv == 0] / (1 - pscore[dv == 0]))
        / np.sum(pscore[dv == 0] / (1 - pscore[dv == 0]))
    )

    # Bootstrap
    rng = np.random.RandomState(seed)
    boot = np.full((n_boot, len(taus)), np.nan)
    n = len(yv)
    for b in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yb = yv[idx]
        db = dv[idx]
        if np.sum(db == 1) < 2 or np.sum(db == 0) < 2:
            continue
        psb = logit_pscore(None if Xc is None else Xc[idx], db, trim=0.01)
        boot[b] = _weighted_quantiles(yb, db, psb, taus)

    se = np.nanstd(boot, axis=0, ddof=1)
    ci_lo = np.nanpercentile(boot, 100 * alpha / 2, axis=0)
    ci_hi = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=0)

    return QTEResult(
        quantiles=taus,
        effects=qte_point,
        se=se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ate=ate,
        method="QTT via IPW counterfactual distribution",
        n_obs=len(df),
        alpha=alpha,
        model_info={"n_boot": n_boot, "controls": controls},
    )


__all__ = ["qdid", "qte", "QTEResult"]
