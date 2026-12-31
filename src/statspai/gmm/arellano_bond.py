"""
Arellano-Bond (1991) and Blundell-Bond (1998) dynamic panel GMM.

Estimates dynamic panel models of the form:

    Y_{it} = ρ Y_{i,t-1} + X_{it}'β + α_i + ε_{it}

using GMM with lagged levels (Arellano-Bond) or lagged levels and
differences (Blundell-Bond system GMM) as instruments.

The Arellano-Bond first-differenced estimator removes the fixed effect
α_i by first-differencing and then exploits the **block-diagonal**
GMM moment conditions E[Y_{i,s} ΔU_{it}] = 0 for s ≤ t-2: every lagged
level that is available for period t is a separate instrument for that
period's differenced equation. The one-step weight matrix is
(Σ_i Z_i' H Z_i)⁻¹ where H encodes the MA(1) structure of the
first-differenced i.i.d. errors (2 on the diagonal, -1 on the first
off-diagonals). This matches Stata's ``xtabond`` and ``xtdpd``.

All standard errors, the Sargan/Hansen over-identification tests, and the
Arellano-Bond AR(1)/AR(2) serial-correlation tests are validated to
machine precision against Stata 18 ``xtabond ..., noconstant`` (one-step
robust and non-robust, two-step conventional, and two-step
Windmeijer-corrected) on the canonical ``abdata`` employment panel — see
``tests/reference_parity/test_dynpanel_abdata_parity.py``.

The numerics live in :mod:`statspai.gmm._dynpanel`; this module is the
documented user-facing surface.

References
----------
Arellano, M. and Bond, S. (1991).
"Some Tests of Specification for Panel Data: Monte Carlo Evidence
and an Application to Employment Equations."
*Review of Economic Studies*, 58(2), 277-297. [@arellano1991some]

Blundell, R. and Bond, S. (1998).
"Initial Conditions and Moment Restrictions in Dynamic Panel Data
Models."
*Journal of Econometrics*, 87(1), 115-143. [@blundell1998initial]

Roodman, D. (2009).
"How to Do xtabond2: An Introduction to Difference and System GMM
in Stata."
*Stata Journal*, 9(1), 86-136. [@roodman2009xtabond]

Windmeijer, F. (2005).
"A Finite Sample Correction for the Variance of Linear Efficient
Two-Step GMM Estimators."
*Journal of Econometrics*, 126(1), 25-51. [@windmeijer2005finite]
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._call_record import records_call
from ..core._validate import require_bool_flag as _require_bool
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ._dynpanel import fit_dynamic_panel
from ._dynpanel._moments import first_difference_H as _ab_H  # noqa: F401  (re-export)

__all__ = ["xtabond", "xtdpdsys"]


@records_call("xtabond")
@accepts_vce(default="robust", native={"nonrobust": {"robust": False}})
def xtabond(
    data: pd.DataFrame,
    y: str,
    x: Optional[Sequence[str]] = None,
    id: str = "id",
    time: str = "time",
    lags: int = 1,
    gmm_lags: Tuple[int, Optional[int]] = (2, None),
    method: str = "difference",
    twostep: bool = False,
    robust: bool = True,
    alpha: float = 0.05,
    predetermined: Optional[Sequence[str]] = None,
    endogenous: Optional[Sequence[str]] = None,
    predetermined_lags: Optional[Tuple[Optional[int], Optional[int]]] = None,
    endogenous_lags: Optional[Tuple[Optional[int], Optional[int]]] = None,
    collapse: bool = False,
    time_dummies: bool = False,
    orthogonal: bool = False,
    cluster: Optional[str] = None,
    steps: Optional[object] = None,
    iter_tol: float = 1e-10,
    iter_maxiter: int = 100,
    ah_instrument: str = "levels",
    constant: Optional[bool] = None,
    h: int = 3,
    iv_equation: Optional[str] = None,
    time_dummy_rule: Optional[str] = None,
    iv_instruments: Optional[Sequence[str]] = None,
    instrumented: Optional[Sequence[str]] = None,
    sample: Optional[str] = None,
    iv_missing: str = "drop",
    singular_weight: str = "refuse",
    small: bool = False,
    artests: int = 2,
    sigma2_divisor: str = "n-k",
) -> CausalResult:
    """
    Arellano-Bond / Blundell-Bond dynamic panel GMM estimator.

    Equivalent to Stata's ``xtabond`` / ``xtabond2``.

    Parameters
    ----------
    data : pd.DataFrame
        Balanced or unbalanced panel in long format.
    y : str
        Dependent variable.
    x : list of str, optional
        Strictly exogenous regressors. Entered in first differences both
        as regressors and as their own (standard) instruments. Accepts
        Stata lag-operator syntax — ``"w"``, ``"L.w"``, ``"L2.k"``,
        ``"L(0/2).k"`` — so the canonical Arellano-Bond (1991) employment
        equation is a single call:
        ``x=["l(0/1).w", "l(0/2).k"], lags=2``.
    id : str, default 'id'
        Unit identifier.
    time : str, default 'time'
        Time period variable. Treated as an **ordinal** sequence: the
        sorted distinct values define consecutive periods, so a missing
        period (gap) is recognised, but non-integer / irregularly-spaced
        codes are collapsed to their rank order.
    lags : int, default 1
        Number of lags of Y to include (ρ₁ Y_{t-1} + ... + ρ_p Y_{t-p}).
    gmm_lags : tuple (min, max), default (2, None)
        Range of lags of Y (in levels) used as GMM instruments. ``min``
        must be ≥ 2 (deeper lags are orthogonal to the differenced error).
        ``max=None`` uses **all** available deeper lags, matching Stata's
        ``xtabond`` default. Setting ``max`` caps the instrument count
        (Stata's ``maxldep()``).
    method : str, default 'difference'
        ``'difference'`` — Arellano-Bond first-differenced GMM; parity with
        Stata's ``xtabond ..., noconstant``.

        ``'system'`` — Blundell-Bond (1998) system GMM: the level equation
        is stacked alongside the transformed one and instrumented with
        lagged *differences* (E[Δy_{i,t-1}(α_i + ε_{it})] = 0), and an
        intercept becomes identified. Prefer it when the series is
        persistent: as ρ approaches 1 the lagged levels become weak
        instruments for the differences and difference GMM is badly biased
        (on ``abdata`` it returns ρ̂ = 1.02; system GMM returns 0.69).
        Parity with ``xtabond2 ... robust`` — one-step, two-step
        Windmeijer, and collapsed — to machine precision.

        The extra level moments are an *additional* assumption (the
        deviations of the initial conditions from the long-run mean must be
        uncorrelated with α_i). Report the difference-in-Hansen test for
        the level instruments before relying on them.

        ``'ah'`` — Anderson-Hsiao (1981) simple IV: **one** pooled
        instrument for the differenced lagged dependent variable instead of
        the block-diagonal set, chosen by ``ah_instrument``. Consistent but
        inefficient, and the natural robustness check on an Arellano-Bond
        fit: it uses so few moments that instrument proliferation cannot be
        driving the answer, so a large gap between the two is informative
        about the instrument set rather than about the data.
    twostep : bool, default False
        Use two-step GMM with the efficient weight matrix. When
        ``robust=True`` the Windmeijer (2005) finite-sample correction is
        applied to the two-step standard errors; with ``robust=False`` the
        conventional (downward-biased) two-step SEs are returned and a
        warning is issued.
    robust : bool, default True
        Heteroskedasticity-robust standard errors (Windmeijer-corrected
        for two-step). When ``False``, the classical one/two-step VCE.
    alpha : float, default 0.05
        Significance level.
    predetermined : list of str, optional
        Regressors that are *predetermined* (weakly exogenous):
        E[x_{is} ε_{it}] = 0 for s ≤ t but not for s > t. Their own lags
        from ``predetermined_lags`` (default 1 and deeper) enter as
        block-diagonal GMM instruments rather than as a single Δx column.
        Accepts the same lag-operator syntax as ``x``. Equivalent to
        Stata's ``xtabond ..., pre()`` / ``xtabond2 ... gmm(x, lag(1 .))``.
    endogenous : list of str, optional
        Regressors correlated with the *contemporaneous* error. Their lags
        from ``endogenous_lags`` (default 2 and deeper) are used as GMM
        instruments. Equivalent to ``xtabond ..., endogenous()`` /
        ``xtabond2 ... gmm(x, lag(2 .))``.
    predetermined_lags, endogenous_lags : tuple (min, max), optional
        Instrument lag windows for the two classes above. ``None`` on
        either element means "class default" for the minimum and "all
        available deeper lags" for the maximum.

        Lags are **absolute**, i.e. counted from the equation period, which
        is ``xtabond2``'s ``gmm(x, lag(a b))`` convention and the one the
        modern literature states. Stata's older ``xtabond`` counts *further*
        lags beyond the deepest lag of the variable that appears as a
        regressor, so ``xtabond ..., pre(w, lagstruct(p, .))`` maps to
        ``predetermined=['l(0/p).w'], predetermined_lags=(p + 1, None)`` and
        ``endogenous(w, lagstruct(p, .))`` to
        ``endogenous_lags=(p + 2, None)``. Both mappings are pinned by
        reference-parity tests.
    collapse : bool, default False
        Collapse the block-diagonal instrument sets — one column per lag
        *distance* instead of one per (period, distance) pair. This is
        Roodman's (2009) remedy for instrument proliferation: the
        uncollapsed count grows as O(T²), which overfits the endogenous
        regressor, biases the estimate toward the within estimator, and
        pushes the Hansen p-value toward an uninformative 1.0. Matches
        ``xtabond2, collapse``.
    orthogonal : bool, default False
        Use Arellano-Bover (1995) forward orthogonal deviations instead of first
        differences for the transformed equation: subtract from each
        observation the mean of its *available future* ones, scaled so the
        transformed errors stay serially uncorrelated. Prefer it on gappy
        panels — first differencing destroys the equations on both sides of
        a hole, forward deviations only the one at the hole. Matches
        ``xtabond2, orthogonal`` (difference and system, one- and two-step).
    time_dummies : bool, default False
        Add period dummies as regressors *and* as their own standard
        instruments. Dummies of periods that the lags remove from the
        transformed equation are left out (in system GMM see
        ``time_dummy_rule`` for the first level-equation period); with a
        constant one more is omitted from the regressors and kept as an
        instrument, as Stata's ``xtdpd`` does. Roodman (2009) recommends these as
        a default: they absorb common shocks, which is what makes the
        no-cross-sectional-dependence assumption behind the moment
        conditions plausible.
    cluster : str, optional
        Column to cluster the standard errors on, instead of the panel unit.
        The moment conditions are summed within a unit by construction, so
        the cluster must be at least as **coarse** as the unit (industry,
        region, cohort) and constant within it; a finer variable raises.
        Only the meat of the sandwich re-groups — the one-step weight
        ``(Z'HZ)^{-1}`` stays a within-unit object because ``H`` encodes the
        serial structure the transform induces. Matches
        ``xtabond2, cluster()``.
    steps : int or {'iterated', 'cue'}, optional
        Generalises ``twostep``. ``1`` and ``2`` are the one- and two-step
        estimators (``steps=2`` is exactly ``twostep=True``); an integer
        above 2 repeats the same recursion — re-estimate the moment
        covariance at the current residuals, re-solve — that many times.

        ``'iterated'`` runs the recursion to a fixed point, at which the
        coefficient vector and the weight matrix it implies are mutually
        consistent, removing the arbitrariness of stopping at two.
        ``'cue'`` is the continuously-updated estimator (Hansen, Heaton &
        Yaron 1996), which re-evaluates the weight *inside* the objective
        and so never depends on preliminary residuals at all — the
        dependence the Windmeijer correction exists to patch. CUE optimises
        a non-convex objective numerically; ``converged`` is reported in
        ``model_info``.

        Passing both ``twostep`` and ``steps`` raises. On a heavily
        over-identified fit the iterated and CUE estimates can sit well away
        from the two-step one; that is information about the instrument set,
        not noise.
    iter_tol, iter_maxiter : float, int
        Convergence tolerance on the maximum coefficient change, and the
        iteration cap, for ``steps='iterated'`` / ``'cue'``. Failure to
        converge warns rather than silently returning the last iterate.
    ah_instrument : {'levels', 'differences'}, default 'levels'
        Which Anderson-Hsiao instrument to use for ``method='ah'``:
        ``y_{t-2}`` in levels, or its first difference ``Δy_{t-2}``. The
        differences variant costs one further period of data (it reaches
        back to ``y_{t-3}``) and is usually the weaker instrument, but it is
        valid under slightly weaker assumptions about the initial
        conditions. Ignored for the other methods.
    constant : bool, optional
        Include an intercept. Defaults to ``True`` for ``method='system'``
        (where the level equation identifies it, as in ``xtabond2``) and
        ``False`` for ``method='difference'`` (where it differences away).
        ``constant=True`` with difference GMM is Stata's own ``xtabond``
        default: one more moment, that the level residuals average to zero,
        identifies ``_cons``. The slopes do not change, because the moment
        brings one parameter with it. Their classical standard errors move
        with the ``N - k`` divisor, and ``n_instruments`` goes up by one.
    h : {1, 2, 3}, default 3
        ``xtabond2``'s ``h()``: the a-priori error covariance weighting the
        one-step moments. ``3`` is ``[[MM', M], [M', I]]``; ``2`` zeroes the
        cross quadrants for system GMM (DPD for Ox, and Stata's
        ``xtdpdsys``); ``1`` is the identity (one-step GMM becomes 2SLS).
    iv_equation : {'both', 'diff', 'level'}, optional
        Which equation(s) the strictly exogenous regressors instrument in
        system GMM. ``None`` means ``'both'`` -- ``xtabond2``'s ``iv()``
        default, one combined column; Stata's ``xtdpdsys`` uses ``'diff'``
        (``D.x`` in the differenced equation only). Ignored for difference
        GMM.
    time_dummy_rule : {'xtabond2', 'xtdpd'}, optional
        Which periods get a dummy when ``time_dummies=True`` in system GMM.
        The level equation starts one period before the transformed one.
        ``'xtabond2'`` (the default of ``sp.xtabond``) keeps that period's
        dummy, as ``xtabond2 ..., i.year`` does; ``'xtdpd'`` (the default
        of ``sp.xtdpdsys``) drops it, as Stata's ``xtdpd`` / ``xtdpdsys``
        do. The two are different models, not two parametrisations of one.
        Ignored for difference GMM, where both rules coincide.

        .. versionchanged:: 1.48.0
           ``sp.xtabond(method='system', time_dummies=True)`` used the
           ``'xtdpd'`` rule although every other default follows
           ``xtabond2``; pass ``time_dummy_rule='xtdpd'`` for the old
           estimate.
    iv_instruments : list of str, optional
        Extra standard ("IV-style") instruments, one column each, in the
        lag-operator syntax of ``x``. Like the instruments of ``x`` they
        enter differenced in the transformed equation (and in levels in the
        level equation, see ``iv_equation``). ``iv_instruments=['L2.income']``
        is ``xtabond2 ..., iv(L2.income)`` and the third part
        ``| lag(income, 2)`` of a ``plm::pgmm`` formula. Not available with
        ``orthogonal=True`` unless the term is also a regressor.
    instrumented : list of str, optional
        Endogenous regressors that get **no** instruments of their own (no
        GMM-style block): they are identified by ``iv_instruments`` and the
        other moments only, as a regressor that appears in neither
        ``gmm()`` nor ``iv()`` of ``xtabond2``. Same lag-operator syntax.
        Requires ``iv_instruments``.
    sample : str, optional
        Name of a 0/1 column marking the estimation sample. Lags, differences
        and instruments are built on the whole panel; only the equations of
        the unit-periods with ``sample == 1`` enter the estimation. This is
        ``xtabond2 ... if sample == 1`` and ``plm::pgmm(..., subset =
        sample == 1)``; dropping the other rows before the call is a
        different estimator, because their values can no longer serve as
        lags or instruments. Missing values count as outside the sample.
    iv_missing : {'drop', 'zero'}, default 'drop'
        What an unobserved standard-instrument value does. ``'drop'``
        removes the equation, as ``xtabond2``'s ``iv()``; ``'zero'`` sets the
        instrument to zero and keeps the equation, as ``plm::pgmm`` does
        (and as GMM-style instruments always do).
    singular_weight : {'refuse', 'invsym', 'pinv'}, default 'refuse'
        What a multi-step fit does when there are at least as many moment
        conditions as clusters, so that the efficient weight matrix is
        singular. ``'refuse'`` raises (the estimate then depends on the
        choice of generalized inverse). ``'invsym'`` uses the pivoted-sweep
        inverse of Mata's ``invsym``, which reproduces ``xtabond2``;
        ``'pinv'`` the Moore-Penrose inverse, which reproduces
        ``plm::pgmm``. Both warn. The two give different estimates.

        The option also sets the Windmeijer correction whenever the weight
        is a generalized inverse. ``'invsym'`` and ``'pinv'`` keep the
        whole one-step covariance in it, as ``xtabond2`` and ``pgmm`` do.
        The default leaves out the moments the sweep set to zero, as
        Stata's ``xtdpd`` does. That only matters when the weight is
        singular although there are more clusters than moments (for example
        moments dated in sparsely observed periods).
    small : bool, default False
        Finite-sample inference, as ``xtabond2 ..., small``: t instead of
        normal quantiles, and the robust, clustered and two-step covariances
        times ``(N - 1) / (N - k) * G / (G - 1)``. ``N`` is ``n_obs`` and
        ``G`` the number of units or clusters. The degrees of freedom are
        ``N - k`` for the classical one-step covariance, else ``G - 1``, and
        ``G`` in a model without a constant. They are kept in
        ``model_info['df_inference']``. The Sargan and Hansen statistics
        and the serial correlation tests do not change. ``xtabond2`` rescales
        part of the variance of the serial correlation tests as well when the
        covariance is classical, and the tests of a ``cluster=`` fit.
    artests : int, default 2
        Highest order of the Arellano-Bond test for serial correlation
        (``xtabond``'s and ``xtabond2``'s ``artests()``). Orders 1 and 2 are
        always computed; ``artests=3`` adds ``ar3_z`` and ``ar3_p`` to
        ``model_info`` and a row to ``sp.estat(fit, "abond")``.
    sigma2_divisor : {'n-k', 'n'}, default 'n-k'
        Divisor of the error variance, where ``N`` counts the transformed
        equations. ``'n-k'`` is Stata's ``xtabond``; ``'n'`` is ``xtabond2``.
        It sets the scale of the Sargan statistic and, for the classical
        one-step covariance, of the standard errors and of the serial
        correlation tests. Robust results do not depend on it. With
        ``small=True`` the covariance and the serial correlation tests use
        ``n-k`` in any case and the Sargan statistic follows this option, as
        in ``xtabond2``.

    Returns
    -------
    CausalResult
        ``estimate`` / ``se`` are the lagged-Y (ρ₁) coefficient. ``detail``
        carries the per-coefficient table (lagged Y first, then exogenous
        regressors, then predetermined, endogenous, time dummies and — for
        system GMM — ``_cons``).

        ``model_info`` holds the diagnostics: ``n_obs`` (transformed-equation
        rows for difference GMM, level-equation rows for system GMM — the
        counts ``xtabond`` and ``xtabond2`` respectively print, with
        ``n_obs_diff`` / ``n_obs_level`` / ``n_obs_total`` always available),
        ``n_instruments``, the AR(1)/AR(2) Arellano-Bond statistics, the
        Sargan test (valid under homoskedasticity) and the Hansen J
        (heteroskedasticity-robust, reported for one-step fits too).

        The Sargan statistic uses ``xtabond``'s scale
        ``σ̂² = ê*'ê* / (2 (N* − k))`` over the *transformed* rows only
        (level residuals still contain α_i and carry no information about
        σ²). ``xtabond2`` divides by ``2 N*`` instead, so its Sargan sits a
        factor ``N*/(N* − k)`` higher; ``sigma2_divisor='n'`` reproduces it.
        The Hansen J, which has no such free scale, matches ``xtabond2``
        exactly.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for firm in range(40):  # build a dynamic panel
    ...     alpha = rng.normal(0, 1)
    ...     y_prev = rng.normal(0, 1)
    ...     for t in range(8):
    ...         capital = rng.normal(0, 1)
    ...         labor = rng.normal(0, 1)
    ...         y = (0.5 * y_prev + 0.3 * capital + 0.2 * labor
    ...              + alpha + rng.normal(0, 1))
    ...         rows.append({'firm': firm, 'year': 2000 + t, 'output': y,
    ...                      'capital': capital, 'labor': labor})
    ...         y_prev = y
    >>> df = pd.DataFrame(rows)
    >>> # Arellano-Bond (difference GMM)
    >>> result = sp.xtabond(df, y='output', x=['capital', 'labor'],
    ...                     id='firm', time='year')
    >>> print(result.summary())  # doctest: +SKIP

    >>> # Two-step with Windmeijer-corrected SEs
    >>> result = sp.xtabond(df, y='output', x=['capital', 'labor'],
    ...                     id='firm', time='year', twostep=True)

    >>> # Blundell-Bond system GMM (use when the series is persistent)
    >>> result = sp.xtabond(df, y='output', x=['capital', 'labor'],
    ...                     id='firm', time='year', method='system',
    ...                     twostep=True, collapse=True)

    >>> # Lag operators, a predetermined regressor, and collapsed instruments
    >>> result = sp.xtabond(df, y='output', x=['l(0/1).capital'],
    ...                     predetermined=['labor'], id='firm', time='year',
    ...                     collapse=True)

    Notes
    -----
    **Arellano-Bond (1991)**: First-differences the equation to remove
    fixed effects α_i, then uses lagged levels Y_{i,t-2}, Y_{i,t-3}, ...
    as a block-diagonal set of GMM instruments for ΔY_{i,t-1}.

    No constant is included by default (unlike Stata's *default*
    ``xtabond``, which adds a ``_cons`` via a level moment). This matches
    Stata's ``xtabond ..., noconstant``; ``constant=True`` gives Stata's
    default. The ρ / β coefficients are the same in the two runs.

    **Missing values are handled per variable, not per row.** A covariate
    that is unobserved at period *t* costs only the equations that need it;
    ``y_{i,t}`` remains available as a GMM instrument and as a lag source.
    (Before v1.21 a listwise ``dropna`` deleted the whole row, which
    amputated the instrument set whenever a lagged regressor was used — on
    ``abdata`` that moved ρ̂ from 0.849 to 0.660. See ``MIGRATION.md``.)

    **Balanced vs gapped panels.** Coefficients, standard errors, the
    Sargan/Hansen tests and the AR(1)/AR(2) tests are validated to machine
    precision against Stata for balanced panels, ragged-but-gap-free panels,
    and panels with *interior* gaps alike. A warning is emitted on gapped
    panels, but it is an efficiency advisory only: first differencing loses
    two equations per hole where forward orthogonal deviations lose one, so
    ``orthogonal=True`` is usually preferable there.

    When cross-checking a gapped panel against ``xtabond2``, write the
    instrument set on the level — ``gmm(y, lag(a b))``, matching
    ``gmm_lags=(a, b)`` — rather than on a lagged expression such as
    ``gmm(L.y, lag(a-1 b-1))``. The two are the same moment set on a
    gap-free panel and different once the panel has holes, because Stata
    materialises ``L.y`` row by row before ``xtabond2`` lags it again.

    Key diagnostics:
    - **AR(1) test**: Should reject (expected in first differences).
    - **AR(2) test**: Should NOT reject (validates instrument exogeneity).
    - **Sargan / Hansen test**: Should NOT reject (overidentification).
      Sargan (one-step) is not robust to heteroskedasticity; prefer the
      two-step Hansen J when that is a concern.
    - **Instrument count**: reported in ``model_info['n_instruments']``;
      a warning fires when it reaches the number of units. The degrees of
      freedom of the Sargan and Hansen tests use
      ``model_info['instrument_rank']``, the number of linearly independent
      instruments; Stata drops the redundant columns and prints that number.

    See Roodman (2009, *Stata Journal*) for practical guidance.

    References
    ----------
    Arellano, M. and Bond, S. (1991). Some tests of specification for panel
    data: Monte Carlo evidence and an application to employment equations.
    *Review of Economic Studies*. [@arellano1991some]
    Roodman, D. (2009). How to do xtabond2: An introduction to difference and
    system GMM in Stata. *Stata Journal*. [@roodman2009xtabond]
    """
    if method not in ("difference", "system", "ah"):
        raise ValueError(
            f"method must be 'difference', 'system' or 'ah', got {method!r}."
        )

    robust = _require_bool(robust, argument="robust")
    if time_dummy_rule is None:
        time_dummy_rule = "xtabond2"

    fit = fit_dynamic_panel(
        data,
        y=y,
        x=x,
        id=id,
        time=time,
        lags=lags,
        gmm_lags=gmm_lags,
        twostep=twostep,
        robust=robust,
        predetermined=predetermined,
        endogenous=endogenous,
        predetermined_lags=predetermined_lags,
        endogenous_lags=endogenous_lags,
        collapse=collapse,
        time_dummies=time_dummies,
        method=method,
        transform="fod" if orthogonal else "fd",
        cluster=cluster,
        steps=steps,
        iter_tol=iter_tol,
        iter_maxiter=iter_maxiter,
        ah_instrument=ah_instrument,
        constant=constant,
        time_dummy_rule=time_dummy_rule,
        h=h,
        iv_equation=iv_equation,
        stacklevel=3,
        iv_instruments=iv_instruments,
        instrumented=instrumented,
        sample=sample,
        iv_missing=iv_missing,
        singular_weight=singular_weight,
        small=_require_bool(small, argument="small"),
        artests=artests,
        sigma2_divisor=sigma2_divisor,
    )

    beta = np.asarray(fit["beta"], dtype=float)
    se = np.asarray(fit["se"], dtype=float)
    names = list(fit["names"])

    # reference distribution: normal, or t with small=True
    dist = stats.norm if fit["df_small"] is None else stats.t(fit["df_small"])
    z_crit = dist.ppf(1 - alpha / 2)
    rho = float(beta[0])
    rho_se = float(se[0])
    z_val = rho / rho_se if rho_se > 0 else np.nan
    pvalue = float(2 * dist.sf(abs(z_val))) if np.isfinite(z_val) else np.nan
    ci = (rho - z_crit * rho_se, rho + z_crit * rho_se)

    with np.errstate(divide="ignore", invalid="ignore"):
        z_stats = np.where(se > 0, beta / se, np.nan)
    pvals = 2 * dist.sf(np.abs(z_stats))
    detail = pd.DataFrame(
        {
            "variable": names,
            "coefficient": beta,
            "se": se,
            "z": z_stats,
            "pvalue": pvals,
            "ci_lower": beta - z_crit * se,
            "ci_upper": beta + z_crit * se,
        }
    )

    ar1, ar2 = fit["ar1"], fit["ar2"]
    sargan, hansen = fit["sargan"], fit["hansen"]
    # steps=2 is the same estimator as twostep=True (bit for bit); read the
    # resolved request, not the twostep flag, so the labels say so.
    requested = fit["steps_requested"]
    is_twostep = requested == 2
    step_label = {1: "One-step", 2: "Two-step"}.get(
        requested,
        (
            str(requested).capitalize()
            if isinstance(requested, str)
            else f"{requested}-step"
        ),
    )
    model_info = {
        "method": {
            "system": "SYSTEM GMM",
            "ah": "ANDERSON-HSIAO IV",
        }.get(method, "DIFFERENCE GMM"),
        "n_obs_diff": fit["n_obs_diff"],
        "n_obs_level": fit["n_obs_level"],
        "n_obs_total": fit["n_obs_total"],
        "constant": fit["constant"],
        "twostep": is_twostep,
        "robust": robust,
        "windmeijer": bool(is_twostep and robust),
        "collapse": bool(collapse),
        "transform": "orthogonal deviations" if orthogonal else "first differences",
        "time_dummies": list(fit["time_dummies"]),
        "n_units": fit["n_units"],
        "n_clusters": fit["n_clusters"],
        "cluster": fit["cluster"],
        "steps": fit["steps"],
        "steps_requested": fit["steps_requested"],
        "converged": fit["converged"],
        "ah_instrument": fit["ah_instrument"],
        "n_obs": fit["n_obs"],
        "n_instruments": fit["n_instruments"],
        "instrument_rank": fit["instrument_rank"],
        "n_regressors": fit["n_params"],
        "gmm_lags": fit["gmm_lags"],
        "sample": sample,
        "singular_weight": singular_weight,
        "ar1_z": ar1["z"],
        "ar1_p": ar1["pvalue"],
        "ar2_z": ar2["z"],
        "ar2_p": ar2["pvalue"],
        "sargan_stat": sargan["stat"],
        "sargan_df": sargan["df"],
        "sargan_p": sargan["pvalue"],
        "hansen_stat": hansen["stat"],
        "hansen_df": hansen["df"],
        "difference_in_hansen": fit["difference_in_hansen"],
        "hansen_p": hansen["pvalue"],
        "small_sample": fit["small"],
        "artests": max(fit["artests"], 2),
        "sigma2_divisor": sigma2_divisor,
        "sigma2": fit["sigma2"],
    }
    for order, test in enumerate(fit["ar_tests"][2:], start=3):
        model_info[f"ar{order}_z"] = test["z"]
        model_info[f"ar{order}_p"] = test["pvalue"]
    if fit["df_small"] is not None:
        model_info["df_inference"] = fit["df_small"]
    for key, note in (
        ("gap_warning", fit["gap_warning"]),
        ("instrument_warning", fit["instrument_warning"]),
        ("hansen_warning", fit["hansen_warning"]),
    ):
        if note:
            model_info[key] = note

    return CausalResult(
        method=(
            f"{'Blundell-Bond system' if method == 'system' else 'Arellano-Bond'} "
            f"({step_label} GMM)"
        ),
        estimand="rho (AR coefficient)",
        estimate=rho,
        se=rho_se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=fit["n_obs"],
        detail=detail,
        model_info=model_info,
        _citation_key="arellano_bond",
    )


@records_call("xtdpdsys")
@accepts_vce(
    default="robust",
    cluster=None,
    native={"robust": {"robust": True}, "nonrobust": {"robust": False}},
)
def xtdpdsys(
    data: pd.DataFrame,
    y: str,
    x: Optional[Sequence[str]] = None,
    id: str = "id",
    time: str = "time",
    lags: int = 1,
    gmm_lags: Tuple[int, Optional[int]] = (2, None),
    twostep: bool = False,
    robust: bool = True,
    alpha: float = 0.05,
    **kwargs,
) -> CausalResult:
    """
    Blundell-Bond (1998) system GMM for dynamic panels.

    Thin alias for ``sp.xtabond(..., method='system')``, named after Stata's
    ``xtdpdsys`` so the estimator is discoverable under the name applied
    researchers already use. Every keyword of :func:`xtabond` is accepted.

    Parameters
    ----------
    data, y, x, id, time, lags, gmm_lags, twostep, robust, alpha
        As in :func:`xtabond`.
    **kwargs
        Forwarded to :func:`xtabond` — ``predetermined``, ``endogenous``,
        ``collapse``, ``time_dummies``, ``constant``, and the instrument
        lag windows.

    Returns
    -------
    CausalResult
        As :func:`xtabond`, including the ``_cons`` row the level equation
        identifies.

    Notes
    -----
    System GMM stacks the level equation alongside the first-differenced
    one and instruments it with lagged differences. It is the right default
    when the dependent variable is persistent — the case in which the
    lagged levels that difference GMM relies on are weak instruments and
    the estimate collapses toward (or past) unity.

    The extra moments buy that power at the price of an extra assumption:
    the deviation of each unit's initial condition from its long-run mean
    must be uncorrelated with the fixed effect. Test it — the level
    instruments have their own difference-in-Hansen statistic.

    Defaults reproduce Stata's own ``xtdpdsys``: the strictly exogenous
    regressors instrument the differenced equation only
    (``iv_equation='diff'``) and the one-step weight uses ``h=2``. That is
    ``xtabond2 ..., gmm(L.y) iv(x, eq(diff)) h(2)``; pass
    ``iv_equation='both', h=3`` for ``xtabond2``'s own defaults, which
    ``sp.xtabond(method='system')`` keeps. Validated against Stata 18's
    ``xtdpdsys`` (one-step robust and classical, two-step Windmeijer) and
    against ``xtabond2`` under both conventions on ``abdata``; see
    ``tests/reference_parity/test_dynpanel_abdata_parity.py``.

    .. versionchanged:: 1.28.0
       ``xtdpdsys`` used ``xtabond2``'s defaults (exogenous regressors in
       both equations, ``h(3)``), so it did not reproduce the Stata command
       it is named after: on ``abdata`` the lagged-dependent coefficient was
       0.686 where ``xtdpdsys`` reports 0.542. The old estimate is
       ``sp.xtdpdsys(..., iv_equation='both', h=3)``.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.xtdpdsys(df, y='n', x=['w', 'k'], id='id',      # doctest: +SKIP
    ...                   time='year', twostep=True, collapse=True)

    References
    ----------
    Blundell, R. and Bond, S. (1998). Initial conditions and moment
    restrictions in dynamic panel data models. *Journal of Econometrics*.
    [@blundell1998initial]
    Roodman, D. (2009). How to do xtabond2. *Stata Journal*.
    [@roodman2009xtabond]
    """
    kwargs.setdefault("iv_equation", "diff")
    kwargs.setdefault("h", 2)
    kwargs.setdefault("time_dummy_rule", "xtdpd")
    return xtabond(
        data=data,
        y=y,
        x=x,
        id=id,
        time=time,
        lags=lags,
        gmm_lags=gmm_lags,
        method="system",
        twostep=twostep,
        robust=robust,
        alpha=alpha,
        **kwargs,
    )


# Citations
CausalResult._CITATIONS["arellano_bond"] = (
    "@article{arellano1991some,\n"
    "  title={Some Tests of Specification for Panel Data: Monte Carlo "
    "Evidence and an Application to Employment Equations},\n"
    "  author={Arellano, Manuel and Bond, Stephen},\n"
    "  journal={Review of Economic Studies},\n"
    "  volume={58},\n"
    "  number={2},\n"
    "  pages={277--297},\n"
    "  year={1991},\n"
    "  publisher={Oxford University Press}\n"
    "}"
)
