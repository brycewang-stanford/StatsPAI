"""
Data Generating Processes (DGPs) for causal inference.

Ready-made simulation functions for teaching, testing, and Monte Carlo studies.
Every major causal inference design has a corresponding DGP.

Usage:
    >>> import statspai as sp
    >>> df = sp.dgp_did(n_units=100, n_periods=10, effect=0.5, seed=42)
    >>> df.attrs['true_effect']
    0.5
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

# ---------------------------------------------------------------------------
# Difference-in-Differences
# ---------------------------------------------------------------------------


def dgp_did(
    n_units: int = 100,
    n_periods: int = 10,
    effect: float = 0.5,
    staggered: bool = False,
    n_groups: int = 4,
    heterogeneous: bool = False,
    seed: int | None = None,
    ddd: bool = False,
    ddd_confound: float = 1.0,
    anticipation: int = 0,
    trend_violation: float = 0.0,
) -> pd.DataFrame:
    """Generate Difference-in-Differences panel data.

    Parameters
    ----------
    n_units : int
        Number of cross-sectional units.
    n_periods : int
        Number of time periods.
    effect : float
        Average treatment effect on the treated.
    staggered : bool
        If True, treatment adoption is staggered across groups.
    n_groups : int
        Number of treatment-timing groups (used when ``staggered=True``).
    heterogeneous : bool
        If True, the treatment effect varies by unit.
    seed : int or None
        Random seed for reproducibility.
    ddd : bool, default False
        Triple-difference design (non-staggered only). Adds a binary
        ``subgroup`` column (drawn per unit); the treatment effect applies
        only to ``subgroup == 1`` units of the treated group, and every
        treated-group unit (both subgroups) also receives a post-period
        shock of size ``ddd_confound``. Plain DiD on the eligible subgroup
        is then biased by ``ddd_confound``; DDD recovers ``effect``. The
        draws for all other columns are identical to ``ddd=False``.
    ddd_confound : float, default 1.0
        Treated-group x post shock shared by both subgroups (``ddd=True``).
    anticipation : int, default 0
        Number of periods before adoption in which eventually-treated units
        already receive their treatment effect. With ``anticipation=k`` the
        outcome of a unit first treated at ``g`` carries the effect from
        period ``g - k`` on, while ``treated`` and ``first_treat`` still
        record adoption at ``g``. The no-anticipation assumption then fails
        by construction. Not available with ``ddd=True``.
    trend_violation : float, default 0.0
        Slope of a linear time trend added to eventually-treated units only
        (``trend_violation * time``). Any non-zero value violates parallel
        trends by construction; the bias of a 2x2 comparison grows with the
        distance between the pre and post periods.

    Returns
    -------
    pd.DataFrame
        Columns: ``unit``, ``time``, ``y``, ``treated``, ``first_treat``, ``group``
        (plus ``subgroup`` when ``ddd=True``; ``treated`` is then the
        effective treatment ``group * post * subgroup``).
        ``df.attrs['true_effect']`` stores the average treatment effect.
        When ``anticipation`` or ``trend_violation`` is non-zero,
        ``df.attrs['violations']`` records both values. Neither option
        consumes random draws, so the frame differs from the one with the
        defaults only by the deterministic shift each option describes.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_did(n_units=50, n_periods=8, effect=1.0, seed=0)
    >>> df.shape
    (400, 6)
    >>> df.attrs['true_effect']
    1.0

    A panel in which parallel trends fails by a known amount:

    >>> bad = sp.dgp_did(n_units=50, n_periods=8, seed=0, trend_violation=0.2)
    >>> bad.attrs['violations']
    {'anticipation': 0, 'trend_violation': 0.2}
    """
    if isinstance(anticipation, bool) or int(anticipation) != anticipation:
        raise ValueError(f"anticipation must be an integer, got {anticipation!r}")
    anticipation = int(anticipation)
    if anticipation < 0:
        raise ValueError(f"anticipation must be >= 0, got {anticipation}")
    if anticipation and ddd:
        raise ValueError("dgp_did(anticipation=...) is not available with ddd=True")
    trend_violation = float(trend_violation)
    if not np.isfinite(trend_violation):
        raise ValueError("trend_violation must be finite")

    rng = np.random.default_rng(seed)

    unit_fe = rng.normal(0, 1, size=n_units)
    time_fe = rng.normal(0, 0.5, size=n_periods)

    # Assign groups and first-treat times
    group = np.zeros(n_units, dtype=int)
    first_treat = np.full(n_units, np.inf)

    if staggered:
        # Group 0 = never-treated (~20% of units); groups 1..n_groups = treated
        group[:] = rng.integers(0, n_groups + 1, size=n_units)
        treat_times = np.linspace(
            int(n_periods * 0.4), n_periods - 1, n_groups, dtype=int
        )
        for g in range(n_groups):
            first_treat[group == g + 1] = treat_times[g]
        # group 0 stays never-treated (first_treat = inf)
    else:
        # Classic 2x2: half treated at mid-point
        treated_mask = rng.choice(n_units, size=n_units // 2, replace=False)
        group[treated_mask] = 1
        first_treat[treated_mask] = n_periods // 2

    # Unit-level heterogeneous effects
    if heterogeneous:
        unit_effects = effect + rng.normal(0, 0.3, size=n_units)
    else:
        unit_effects = np.full(n_units, effect)

    rows = []
    for i in range(n_units):
        for t in range(n_periods):
            d = 1.0 if t >= first_treat[i] else 0.0
            y = unit_fe[i] + time_fe[t] + unit_effects[i] * d + rng.normal(0, 0.5)
            rows.append(
                (
                    i,
                    t,
                    y,
                    d,
                    first_treat[i] if first_treat[i] < np.inf else np.nan,
                    group[i],
                )
            )

    df = pd.DataFrame(
        rows, columns=["unit", "time", "y", "treated", "first_treat", "group"]
    )
    df["unit"] = df["unit"].astype(int)
    df["time"] = df["time"].astype(int)
    df["group"] = df["group"].astype(int)
    if ddd:
        if staggered:
            raise ValueError("dgp_did(ddd=True) requires staggered=False")
        sub = rng.integers(0, 2, size=n_units)
        s_row = sub[df["unit"].to_numpy()]
        post_g = df["treated"].to_numpy()  # = group * post before the DDD edit
        eff = unit_effects[df["unit"].to_numpy()]
        # remove the effect from ineligible units, add the shared shock
        df["y"] = df["y"] - eff * post_g * (1 - s_row) + ddd_confound * post_g
        df["treated"] = post_g * s_row
        df["subgroup"] = s_row.astype(int)
    if anticipation or trend_violation:
        # Deterministic shifts applied after every random draw, so the
        # defaults reproduce the historical frame exactly.
        u_row = df["unit"].to_numpy()
        t_row = df["time"].to_numpy()
        ft_row = first_treat[u_row]
        ever = np.isfinite(ft_row)
        shift = np.zeros(len(df))
        if anticipation:
            early = ever & (t_row >= ft_row - anticipation) & (t_row < ft_row)
            shift += unit_effects[u_row] * early
        if trend_violation:
            shift += trend_violation * t_row * ever
        df["y"] = df["y"] + shift
        df.attrs["violations"] = {
            "anticipation": anticipation,
            "trend_violation": trend_violation,
        }
    df.attrs["true_effect"] = effect
    return df


# ---------------------------------------------------------------------------
# Regression Discontinuity
# ---------------------------------------------------------------------------


_FUZZY_RD_JUMP = 0.6
# Standard deviation of the outcome shock in ``dgp_rd``.
_RD_NOISE_SD = 0.3


def dgp_rd(
    n: int = 1000,
    effect: float = 0.3,
    cutoff: float = 0.0,
    fuzzy: bool = False,
    bandwidth_relevant: float = 0.5,
    seed: int | None = None,
    manipulation: float = 0.0,
    continuity_violation: float = 0.0,
) -> pd.DataFrame:
    """Generate Regression Discontinuity data (sharp or fuzzy).

    Parameters
    ----------
    n : int
        Sample size.
    effect : float
        Treatment effect at the cutoff. The effect is constant, so in the
        fuzzy design it is also the complier effect.
    cutoff : float
        RD cutoff value. The running variable is centred on it.
    fuzzy : bool
        If True, generate a fuzzy RD design: the probability of treatment
        is ``0.2 + 0.1 (x - cutoff) / s`` below the cutoff and 0.6 higher
        above it, where ``s`` is the half-width of the support.
    bandwidth_relevant : float
        Spread of the running variable, which is uniform on
        ``cutoff +/- 2 * bandwidth_relevant`` (``+/- 1`` at the default).
    seed : int or None
        Random seed.
    manipulation : float, default 0.0
        Width of a sorting window just below the cutoff, as a share of the
        half-width of the support (between 0 and 1). Units whose centred
        score lies in ``[-manipulation, 0)`` and whose outcome shock is
        positive report the mirrored score just above the cutoff and are
        treated. The density of ``x`` then jumps at the cutoff, and units
        just above have better shocks than units just below. For a local
        estimator whose bandwidth stays inside the window, the jump in the
        conditional mean of ``y`` overstates ``effect`` by
        ``(4/3) * 0.3 * sqrt(2 / pi)`` (about 0.319) in expectation, for any
        window width. Sharp design only.
    continuity_violation : float, default 0.0
        Jump in the untreated outcome at the cutoff (another policy that
        switches on at the same threshold). ``continuity_violation`` is
        added to ``y`` for every unit at or above the cutoff, so the sharp
        RD estimand moves by exactly this amount and the fuzzy one by this
        amount divided by the first-stage jump of 0.6.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``x``, ``treatment``. ``attrs['true_effect']`` is
        ``effect``; the fuzzy design also records
        ``attrs['first_stage_jump'] = 0.6``. When ``manipulation`` or
        ``continuity_violation`` is non-zero, ``attrs['violations']``
        records both values. Neither option consumes random draws, so the
        frame differs from the one with the defaults only in the rows and
        by the amounts described above.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rd(n=500, effect=0.5, seed=0)
    >>> bool('treatment' in df.columns)
    True
    >>> df.attrs['true_effect']
    0.5

    Sorting around the cutoff that a density test should notice:

    >>> bad = sp.dgp_rd(n=500, seed=0, manipulation=0.2)
    >>> bad.attrs['violations']
    {'manipulation': 0.2, 'continuity_violation': 0.0}
    """
    manipulation = float(manipulation)
    if not (np.isfinite(manipulation) and 0.0 <= manipulation <= 1.0):
        raise ValueError(f"manipulation must lie in [0, 1], got {manipulation!r}")
    if manipulation and fuzzy:
        raise ValueError("dgp_rd(manipulation=...) is not available with fuzzy=True")
    continuity_violation = float(continuity_violation)
    if not np.isfinite(continuity_violation):
        raise ValueError("continuity_violation must be finite")

    rng = np.random.default_rng(seed)

    if bandwidth_relevant <= 0:
        raise MethodIncompatibility("bandwidth_relevant must be positive.")
    # Centred, unit-support score: uniform on (-1, 1). At the defaults
    # (cutoff 0, bandwidth_relevant 0.5) x equals it draw for draw.
    half_width = 2.0 * bandwidth_relevant
    xc = rng.uniform(-1, 1, size=n)
    x = cutoff + half_width * xc
    above = xc >= 0

    if fuzzy:
        # A fuzzy design needs a jump in the probability of treatment at
        # the cutoff; a probability that is smooth through it identifies
        # nothing.
        prob = 0.2 + 0.1 * xc + _FUZZY_RD_JUMP * above
        treatment = rng.binomial(1, prob).astype(float)
    else:
        treatment = above.astype(float)

    # Smooth control function of the centred score
    eps = rng.normal(0, _RD_NOISE_SD, size=n)
    if manipulation:
        # Deterministic, after every random draw: units just below the
        # cutoff with a favourable shock sort to the mirrored score above it.
        movers = (xc >= -manipulation) & (xc < 0) & (eps > 0)
        xc = np.where(movers, -xc, xc)
        x = cutoff + half_width * xc
        above = xc >= 0
        treatment = above.astype(float)
    f_x = 0.5 * xc + 0.3 * xc**2
    y = f_x + effect * treatment + eps
    if continuity_violation:
        y = y + continuity_violation * above

    df = pd.DataFrame({"y": y, "x": x, "treatment": treatment})
    df.attrs["true_effect"] = effect
    if fuzzy:
        df.attrs["first_stage_jump"] = _FUZZY_RD_JUMP
    if manipulation or continuity_violation:
        df.attrs["violations"] = {
            "manipulation": manipulation,
            "continuity_violation": continuity_violation,
        }
    return df


def dgp_rd_kink(
    n: int = 2000,
    kink: float = 0.8,
    cutoff: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate Regression Kink Design data (Card et al. 2015).

    The treatment function has a kink (change in slope) at the cutoff.
    The true kink effect on the outcome equals ``kink``.

    DGP: T = X + kink_T * max(X, 0), Y = 0.4*T + noise
    True RKD = 0.4 * kink_T / kink_T = kink (simplified)

    Parameters
    ----------
    n : int
        Sample size.
    kink : float
        True kink in slope at cutoff.
    cutoff : float
        Kink point location.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``x``, ``treatment``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rd_kink(n=2000, kink=0.8, seed=42)
    >>> df.attrs['true_kink']
    0.8
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    x_c = x - cutoff
    # Slope changes by `kink` at cutoff
    y = 0.5 * x_c + kink * np.maximum(x_c, 0) + rng.normal(0, 0.5, n)
    treatment = np.maximum(x_c, 0)  # treatment intensity

    df = pd.DataFrame({"y": y, "x": x, "treatment": treatment})
    df.attrs["true_kink"] = kink
    return df


def dgp_rd_multi(
    n: int = 3000,
    cutoffs: list | None = None,
    effects: list | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate multi-cutoff RD data.

    Parameters
    ----------
    n : int
        Sample size.
    cutoffs : list of float
        Cutoff values. Default [0.0, 1.0].
    effects : list of float
        Treatment effects at each cutoff. Default [2.0, 3.0].
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``x``, ``z`` (covariate).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rd_multi(n=3000, seed=42)
    >>> df.attrs['true_effects']
    {0.0: 2.0, 1.0: 3.0}
    """
    if cutoffs is None:
        cutoffs = [0.0, 1.0]
    if effects is None:
        effects = [2.0, 3.0]

    rng = np.random.default_rng(seed)
    x = rng.uniform(cutoffs[0] - 2, cutoffs[-1] + 2, n)
    z = rng.normal(0, 1, n)

    y = 0.5 * x + 0.2 * z + rng.normal(0, 0.5, n)
    for c, tau in zip(cutoffs, effects):
        y += tau * (x >= c)

    df = pd.DataFrame({"y": y, "x": x, "z": z})
    df.attrs["true_effects"] = dict(zip(cutoffs, effects))
    df.attrs["cutoffs"] = cutoffs
    return df


def dgp_rd_hte(
    n: int = 3000,
    ate: float = 2.0,
    hte_coef: float = 1.5,
    cutoff: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate RD data with heterogeneous treatment effects.

    CATE(z) = ate + hte_coef * z, where z ~ N(0,1).
    So ATE = ate and the slope of heterogeneity = hte_coef.

    Parameters
    ----------
    n : int
        Sample size.
    ate : float
        Average treatment effect at cutoff.
    hte_coef : float
        Slope of heterogeneity w.r.t. covariate z.
    cutoff : float
        RD cutoff.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``x``, ``z``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rd_hte(n=3000, ate=2.0, hte_coef=1.5, seed=42)
    >>> df.attrs['true_ate']
    2.0
    >>> df.attrs['true_hte_coef']
    1.5
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    z = rng.normal(0, 1, n)
    tau = ate + hte_coef * z
    d = (x >= cutoff).astype(float)
    y = 0.5 * x + tau * d + rng.normal(0, 0.5, n)

    df = pd.DataFrame({"y": y, "x": x, "z": z})
    df.attrs["true_ate"] = ate
    df.attrs["true_hte_coef"] = hte_coef
    df.attrs["true_cate_fn"] = lambda z_val: ate + hte_coef * z_val
    return df


def dgp_rd_2d(
    n: int = 2000,
    effect: float = 2.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate 2D boundary RD data.

    Treatment is assigned when x1 >= 0 (vertical boundary).
    True effect = ``effect``.

    Parameters
    ----------
    n : int
        Sample size.
    effect : float
        Treatment effect at boundary.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``x1``, ``x2``, ``d`` (treatment).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rd_2d(n=2000, effect=2.0, seed=42)
    >>> df.attrs['true_effect']
    2.0
    """
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1, 1, n)
    x2 = rng.uniform(-1, 1, n)
    d = (x1 >= 0).astype(float)
    y = 0.3 * x1 + 0.2 * x2 + effect * d + rng.normal(0, 0.5, n)

    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "d": d})
    df.attrs["true_effect"] = effect
    return df


def dgp_rdit(
    n_periods: int = 200,
    effect: float = 2.0,
    cutoff_period: int = 100,
    seasonality: bool = True,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate Regression Discontinuity in Time data (Hausman-Rapson 2018).

    Parameters
    ----------
    n_periods : int
        Number of time periods.
    effect : float
        Treatment effect at the policy change date: a permanent level
        shift of this size.
    cutoff_period : int
        Period of the policy change.
    seasonality : bool
        Include monthly seasonality.

    Notes
    -----
    ``y = 0.01 t + effect * 1[t >= cutoff_period] + season + e`` with
    AR(1) errors, ``e_t = 0.3 e_{t-1} + nu_t`` and ``nu_t ~ N(0, 0.5^2)``.
    The autocorrelation is in the errors only, so the level shift is
    ``effect`` at every horizon.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``time``, ``date``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rdit(n_periods=200, effect=2.0, seed=42)
    >>> df.attrs['true_effect']
    2.0
    """
    rng = np.random.default_rng(seed)

    t = np.arange(n_periods)
    dates = pd.date_range("2010-01-01", periods=n_periods, freq="MS")

    # AR(1) errors. The recursion runs on the errors alone: applied to
    # the outcome it also feeds the level shift back into itself, and the
    # shift grows from ``effect`` to ``effect / (1 - 0.3)``.
    e = rng.normal(0, 0.5, n_periods)
    for i in range(1, n_periods):
        e[i] += 0.3 * e[i - 1]

    # Trend + treatment + noise
    y = 0.01 * t + effect * (t >= cutoff_period) + e

    # Seasonality
    if seasonality:
        month = np.asarray(dates.month)
        y += 0.5 * np.sin(2 * np.pi * month / 12)

    df = pd.DataFrame({"y": y, "time": t, "date": dates})
    df.attrs["true_effect"] = effect
    df.attrs["cutoff_period"] = cutoff_period
    df.attrs["cutoff_date"] = str(dates[cutoff_period])
    return df


# ---------------------------------------------------------------------------
# Instrumental Variables
# ---------------------------------------------------------------------------


def dgp_iv(
    n: int = 500,
    effect: float = 0.5,
    first_stage: float = 0.4,
    n_instruments: int = 1,
    seed: int | None = None,
    exclusion_violation: float = 0.0,
) -> pd.DataFrame:
    """Generate Instrumental Variables data with endogeneity.

    Parameters
    ----------
    n : int
        Sample size.
    effect : float
        True causal effect of treatment on outcome.
    first_stage : float
        Strength of the instrument in the first stage.
    n_instruments : int
        Number of instruments.
    seed : int or None
        Random seed.
    exclusion_violation : float, default 0.0
        Direct effect of each instrument on the outcome
        (``exclusion_violation * z`` is added to ``y`` for every instrument).
        Any non-zero value violates the exclusion restriction by
        construction. With one instrument and no covariates the IV estimand
        moves by ``exclusion_violation * Var(z) / Cov(z, treatment)``.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``treatment``, ``instrument`` (or ``instrument_1``, ...),
        ``x1``, ``x2``. ``df.attrs['true_effect']`` stores ``effect``; when
        ``exclusion_violation`` is non-zero, ``df.attrs['violations']``
        records it. The option consumes no random draws.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_iv(n=300, effect=0.5, seed=0)
    >>> df.attrs['true_effect']
    0.5
    >>> bool('instrument' in df.columns)
    True
    """
    rng = np.random.default_rng(seed)

    u = rng.normal(0, 1, size=n)  # unobserved confounder
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)

    # Instruments
    z = rng.normal(0, 1, size=(n, n_instruments))
    z_effect = z @ rng.uniform(0.8, 1.2, size=n_instruments) * first_stage

    eps_d = rng.normal(0, 0.5, size=n)
    treatment = z_effect + 0.5 * u + 0.2 * x1 + eps_d

    eps_y = rng.normal(0, 0.5, size=n)
    y = effect * treatment + 0.5 * u + 0.3 * x1 + 0.2 * x2 + eps_y
    exclusion_violation = float(exclusion_violation)
    if not np.isfinite(exclusion_violation):
        raise ValueError("exclusion_violation must be finite")
    if exclusion_violation:
        y = y + exclusion_violation * z.sum(axis=1)

    data = {"y": y, "treatment": treatment, "x1": x1, "x2": x2}
    if n_instruments == 1:
        data["instrument"] = z[:, 0]
    else:
        for j in range(n_instruments):
            data[f"instrument_{j + 1}"] = z[:, j]

    df = pd.DataFrame(data)
    df.attrs["true_effect"] = effect
    if exclusion_violation:
        df.attrs["violations"] = {"exclusion_violation": exclusion_violation}
    return df


# ---------------------------------------------------------------------------
# Randomised Controlled Trial
# ---------------------------------------------------------------------------


def dgp_rct(
    n: int = 500,
    effect: float = 0.3,
    p_treat: float = 0.5,
    heterogeneous: bool = False,
    n_covariates: int = 3,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate Randomised Controlled Trial data.

    Parameters
    ----------
    n : int
        Sample size.
    effect : float
        Average treatment effect.
    p_treat : float
        Probability of assignment to treatment.
    heterogeneous : bool
        If True, the treatment effect varies with the first covariate.
    n_covariates : int
        Number of pre-treatment covariates.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``treatment``, ``x1``, ``x2``, ...

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_rct(n=200, effect=1.0, seed=0)
    >>> df.attrs['true_effect']
    1.0
    >>> bool(0.0 <= df['treatment'].mean() <= 1.0)  # randomized assignment
    True
    """
    rng = np.random.default_rng(seed)

    X = rng.normal(0, 1, size=(n, n_covariates))
    beta = rng.normal(0, 0.5, size=n_covariates)
    treatment = rng.binomial(1, p_treat, size=n).astype(float)

    if heterogeneous:
        tau = effect * (1 + 0.5 * X[:, 0])
    else:
        tau = np.full(n, effect)

    y = X @ beta + tau * treatment + rng.normal(0, 1, size=n)

    data = {"y": y, "treatment": treatment}
    for j in range(n_covariates):
        data[f"x{j + 1}"] = X[:, j]

    df = pd.DataFrame(data)
    df.attrs["true_effect"] = effect
    return df


# ---------------------------------------------------------------------------
# Panel Data
# ---------------------------------------------------------------------------


def dgp_panel(
    n_units: int = 100,
    n_periods: int = 20,
    fe_sd: float = 1.0,
    te_sd: float = 0.5,
    ar1_coef: float = 0.5,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate panel data with unit/time fixed effects and AR(1) covariate.

    Parameters
    ----------
    n_units : int
        Number of units.
    n_periods : int
        Number of time periods.
    fe_sd : float
        Standard deviation of unit fixed effects.
    te_sd : float
        Standard deviation of time fixed effects.
    ar1_coef : float
        AR(1) coefficient for the covariate process.
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``unit``, ``time``, ``y``, ``x``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_panel(n_units=20, n_periods=5, seed=0)
    >>> df.shape
    (100, 4)
    >>> df.attrs['true_effect']
    1.0
    """
    rng = np.random.default_rng(seed)

    alpha = rng.normal(0, fe_sd, size=n_units)
    lam = rng.normal(0, te_sd, size=n_periods)
    beta = 1.0

    # AR(1) covariate per unit
    X = np.zeros((n_units, n_periods))
    X[:, 0] = rng.normal(0, 1, size=n_units)
    for t in range(1, n_periods):
        X[:, t] = ar1_coef * X[:, t - 1] + rng.normal(0, 1, size=n_units)

    eps = rng.normal(0, 1, size=(n_units, n_periods))
    Y = alpha[:, None] + lam[None, :] + beta * X + eps

    unit = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(n_periods), n_units)

    df = pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "y": Y.ravel(),
            "x": X.ravel(),
        }
    )
    df.attrs["true_effect"] = beta
    return df


# ---------------------------------------------------------------------------
# Observational / Matching Data
# ---------------------------------------------------------------------------


def dgp_observational(
    n: int = 1000,
    effect: float = 0.5,
    confounding: float = 0.3,
    seed: int | None = None,
    overlap_violation: float | None = None,
    hidden_confounding: float | None = None,
) -> pd.DataFrame:
    """Generate observational data with selection on observables.

    Parameters
    ----------
    n : int
        Sample size.
    effect : float
        True treatment effect.
    confounding : float
        Strength of confounding (higher = more selection bias).
    seed : int or None
        Random seed.
    overlap_violation : float or None, default None
        Threshold on ``x1`` above which every unit is treated. Those units
        get ``treatment = 1``, their outcome gains ``effect`` if they were
        drawn as controls, and ``propensity_score`` is set to 1. There are
        then no comparable controls for ``x1 > overlap_violation``, so
        positivity fails by construction for the ATE and the ATT alike.
        ``None`` leaves overlap intact.
    hidden_confounding : float or None, default None
        Adds ``hidden_confounding * (treatment - propensity_score)`` to the
        outcome. Treatment is drawn as ``1{V < e(X)}`` for a uniform ``V``
        drawn before it, so ``U = treatment - e(X)`` is a pre-treatment
        variable (a function of ``V`` and the covariates) that is left out
        of the frame and moves both treatment and outcome: selection on
        unobservables. Because ``E[U | D=1, X] - E[U | D=0, X] = 1`` at
        every ``X``, any estimator that adjusts for ``x1`` and ``x2`` is off
        by ``hidden_confounding`` in expectation, for the ATE and the ATT.
        Applied with the drawn treatment, before ``overlap_violation``.
        ``None`` keeps selection on observables.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``treatment``, ``x1``, ``x2``, ``propensity_score``.
        ``attrs['true_effect']`` stores ``effect``.
        ``attrs['violations']`` records ``overlap_violation`` and
        ``hidden_confounding`` when set. Neither consumes random draws.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_observational(n=500, effect=1.0, seed=0)
    >>> df.attrs['true_effect']
    1.0
    >>> bool('propensity_score' in df.columns)
    True
    """
    if overlap_violation is not None:
        if isinstance(overlap_violation, bool):
            raise ValueError("overlap_violation must be a number or None")
        overlap_violation = float(overlap_violation)
        if not np.isfinite(overlap_violation):
            raise ValueError("overlap_violation must be finite")
    if hidden_confounding is not None:
        if isinstance(hidden_confounding, bool):
            raise ValueError("hidden_confounding must be a number or None")
        hidden_confounding = float(hidden_confounding)
        if not np.isfinite(hidden_confounding):
            raise ValueError("hidden_confounding must be finite")

    rng = np.random.default_rng(seed)

    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)

    logit = confounding * x1 + 0.2 * x2
    propensity = 1.0 / (1.0 + np.exp(-logit))
    treatment = rng.binomial(1, propensity).astype(float)

    y = effect * treatment + 0.5 * x1 + 0.3 * x2 + rng.normal(0, 1, size=n)
    if hidden_confounding is not None:
        # Deterministic, after every random draw: U = D - e(X) is the
        # unobserved part of selection.
        y = y + hidden_confounding * (treatment - propensity)
    if overlap_violation is not None:
        # Deterministic, after every random draw.
        forced = x1 > overlap_violation
        y = y + effect * (forced & (treatment == 0))
        treatment = np.where(forced, 1.0, treatment)
        propensity = np.where(forced, 1.0, propensity)

    df = pd.DataFrame(
        {
            "y": y,
            "treatment": treatment,
            "x1": x1,
            "x2": x2,
            "propensity_score": propensity,
        }
    )
    df.attrs["true_effect"] = effect
    violations = {
        k: v
        for k, v in (
            ("overlap_violation", overlap_violation),
            ("hidden_confounding", hidden_confounding),
        )
        if v is not None
    }
    if violations:
        df.attrs["violations"] = violations
    return df


# ---------------------------------------------------------------------------
# Cluster-Randomised Controlled Trial
# ---------------------------------------------------------------------------


def dgp_cluster_rct(
    n_clusters: int = 50,
    cluster_size: int = 20,
    effect: float = 0.3,
    icc: float = 0.1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate cluster-randomised trial data.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    cluster_size : int
        Number of individuals per cluster.
    effect : float
        Treatment effect.
    icc : float
        Intra-cluster correlation coefficient (0-1).
    seed : int or None
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: ``y``, ``treatment``, ``cluster_id``, ``unit_id``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_cluster_rct(n_clusters=10, cluster_size=5, effect=0.5, seed=0)
    >>> df.shape
    (50, 4)
    >>> df.attrs['true_effect']
    0.5
    """
    rng = np.random.default_rng(seed)

    total_var = 1.0
    sigma_b2 = icc * total_var
    sigma_w2 = (1 - icc) * total_var

    sigma_b = np.sqrt(sigma_b2)
    sigma_w = np.sqrt(sigma_w2)

    treatment_cluster = rng.binomial(1, 0.5, size=n_clusters).astype(float)

    rows = []
    for g in range(n_clusters):
        u_g = rng.normal(0, sigma_b)
        for j in range(cluster_size):
            eps = rng.normal(0, sigma_w)
            y = effect * treatment_cluster[g] + u_g + eps
            rows.append((y, treatment_cluster[g], g, j))

    df = pd.DataFrame(rows, columns=["y", "treatment", "cluster_id", "unit_id"])
    df["cluster_id"] = df["cluster_id"].astype(int)
    df["unit_id"] = df["unit_id"].astype(int)
    df.attrs["true_effect"] = effect
    return df


# ---------------------------------------------------------------------------
# Bunching
# ---------------------------------------------------------------------------


def dgp_bunching(
    n: int = 10000,
    kink_point: float = 50000.0,
    elasticity: float = 0.3,
    seed: int | None = None,
    t0: float = 0.0,
    t1: float = 0.2,
) -> pd.DataFrame:
    """Generate earnings that bunch at a kink in the marginal tax schedule.

    Counterfactual earnings ``z*`` are those under the flat rate ``t0``. At the
    kink the marginal rate rises to ``t1``; with iso-elastic earnings
    ``z = z* ((1 - t) / (1 - t0))^elasticity``:

    * ``z* <= kink_point`` -- unaffected;
    * ``z* >= kink_point * ((1 - t0) / (1 - t1))^elasticity`` -- earn
      ``z* ((1 - t1) / (1 - t0))^elasticity``;
    * in between -- locate exactly at ``kink_point`` (the bunchers).

    Parameters
    ----------
    n : int
        Sample size.
    kink_point : float
        Location of the kink (e.g., tax threshold).
    elasticity : float
        Earnings elasticity with respect to the net-of-tax rate.
    seed : int or None
        Random seed.
    t0, t1 : float
        Marginal tax rate below and above the kink (``t0 < t1 < 1``).

    Returns
    -------
    pd.DataFrame
        Columns: ``income``, ``counterfactual_income``. ``df.attrs`` holds
        ``true_effect`` (the elasticity), ``dt`` (``t1 - t0``, the argument
        :func:`sp.bunching` takes), ``bunching_upper`` (the top of the
        counterfactual interval that bunches) and ``n_bunchers``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_bunching(n=5000, kink_point=50000, elasticity=0.2, seed=0)
    >>> df.attrs['true_effect'], df.attrs['dt']
    (0.2, 0.2)
    >>> bool((df['income'] <= df['counterfactual_income'] + 1e-9).all())
    True
    >>> bool((df['income'] == 50000).sum() == df.attrs['n_bunchers'] > 0)
    True
    """
    if not 0 <= t0 < t1 < 1:
        raise MethodIncompatibility(f"need 0 <= t0 < t1 < 1, got t0={t0}, t1={t1}")
    if elasticity < 0:
        raise MethodIncompatibility(
            f"elasticity must be non-negative, got {elasticity}"
        )
    rng = np.random.default_rng(seed)

    # Counterfactual (flat-tax) earnings: log-normal centred near the kink.
    log_mean = np.log(kink_point) - 0.5 * 0.3**2
    z_star = rng.lognormal(mean=log_mean, sigma=0.3, size=n)

    response = ((1 - t1) / (1 - t0)) ** elasticity
    upper = kink_point / response
    income = z_star.copy()
    bunch = (z_star > kink_point) & (z_star < upper)
    income[bunch] = kink_point
    above = z_star >= upper
    income[above] = z_star[above] * response

    df = pd.DataFrame(
        {
            "income": income,
            "counterfactual_income": z_star,
        }
    )
    df.attrs["true_effect"] = elasticity
    df.attrs["dt"] = round(t1 - t0, 12)
    df.attrs["bunching_upper"] = float(upper)
    df.attrs["n_bunchers"] = int(bunch.sum())
    return df


# ---------------------------------------------------------------------------
# Synthetic Control
# ---------------------------------------------------------------------------


def dgp_synth(
    n_units: int = 20,
    n_periods: int = 30,
    treated_unit: int = 0,
    treatment_time: int = 20,
    effect: float = 0.5,
    seed: int | None = None,
    anticipation: int = 0,
    spillover: float = 0.0,
    level_shift: float = 0.0,
) -> pd.DataFrame:
    """Generate synthetic control data with a factor model.

    Parameters
    ----------
    n_units : int
        Number of units (including the treated unit).
    n_periods : int
        Number of time periods.
    treated_unit : int
        Index of the treated unit.
    treatment_time : int
        Period when treatment begins.
    effect : float
        Treatment effect (additive, constant post-treatment).
    seed : int or None
        Random seed.
    anticipation : int, default 0
        Number of periods before ``treatment_time`` in which the treated
        unit already receives ``effect``. ``treated`` still switches on at
        ``treatment_time``, so the pre-period fit absorbs part of the
        effect and no-anticipation fails by construction.
    spillover : float, default 0.0
        Shift added to every donor's outcome from ``treatment_time`` on.
        The donors are then affected by the treatment (no interference
        fails). The pre-period data are unchanged, so any synthetic control
        whose weights are fitted on pre-period outcomes and sum to one keeps
        the same weights, and its post-period gap moves by exactly
        ``-spillover``.
    level_shift : float, default 0.0
        Constant added to the treated unit's outcome in every period. A
        large shift puts the treated unit outside the range of the donors,
        which a convex combination without an intercept cannot reproduce;
        estimators that demean (difference-in-differences, synthetic DiD)
        are unaffected.

    Returns
    -------
    pd.DataFrame
        Columns: ``unit``, ``time``, ``y``, ``treated``.
        ``attrs['true_effect']`` stores ``effect``. When any of
        ``anticipation``, ``spillover`` or ``level_shift`` is non-zero,
        ``attrs['violations']`` records all three. None of them consumes
        random draws, so the frame differs from the one with the defaults
        only by the stated shifts.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_synth(
    ...     n_units=10, n_periods=30, treatment_time=20, effect=1.0, seed=0
    ... )
    >>> df.loc[(df['unit'] == 0) & (df['time'] >= 20), 'treated'].unique()
    array([1.])
    """
    if isinstance(anticipation, bool) or int(anticipation) != anticipation:
        raise ValueError(f"anticipation must be an integer, got {anticipation!r}")
    anticipation = int(anticipation)
    if anticipation < 0:
        raise ValueError(f"anticipation must be >= 0, got {anticipation}")
    spillover = float(spillover)
    level_shift = float(level_shift)
    if not (np.isfinite(spillover) and np.isfinite(level_shift)):
        raise ValueError("spillover and level_shift must be finite")

    rng = np.random.default_rng(seed)

    # Factor model: Y_it = mu_i + lambda_t * f_i + effect * D_it + eps
    mu = rng.normal(0, 1, size=n_units)
    f = rng.normal(0, 1, size=n_units)  # unit factor loadings
    lam = np.cumsum(rng.normal(0, 0.1, size=n_periods))  # common factor (trend)

    rows = []
    for i in range(n_units):
        for t in range(n_periods):
            d = 1.0 if (i == treated_unit and t >= treatment_time) else 0.0
            y = mu[i] + lam[t] * f[i] + effect * d + rng.normal(0, 0.3)
            rows.append((i, t, y, d))

    df = pd.DataFrame(rows, columns=["unit", "time", "y", "treated"])
    df["unit"] = df["unit"].astype(int)
    df["time"] = df["time"].astype(int)
    if anticipation or spillover or level_shift:
        # Deterministic shifts applied after every random draw, so the
        # defaults reproduce the historical frame exactly.
        is_tr = (df["unit"] == treated_unit).to_numpy()
        t_row = df["time"].to_numpy()
        early = (t_row >= treatment_time - anticipation) & (t_row < treatment_time)
        shift = effect * (is_tr & early)
        shift = shift + spillover * (~is_tr & (t_row >= treatment_time))
        shift = shift + level_shift * is_tr
        df["y"] = df["y"] + shift
        df.attrs["violations"] = {
            "anticipation": anticipation,
            "spillover": spillover,
            "level_shift": level_shift,
        }
    df.attrs["true_effect"] = effect
    return df


# ---------------------------------------------------------------------------
# Shift-Share / Bartik
# ---------------------------------------------------------------------------


def dgp_bartik(
    n_regions: int = 50,
    n_industries: int = 10,
    effect: float = 1.0,
    seed: int | None = None,
    endogenous: bool = False,
) -> dict:
    """Generate shift-share (Bartik) instrument data.

    Parameters
    ----------
    n_regions : int
        Number of regions.
    n_industries : int
        Number of industries.
    effect : float
        True effect of the Bartik instrument on the outcome.
    seed : int or None
        Random seed.
    endogenous : bool, default False
        If True, generate a structural shift-share IV instead of the reduced
        form: an endogenous regressor ``x = bartik + v`` and
        ``y = effect * x + e`` with ``corr(v, e) = 0.6``, so OLS of ``y`` on
        ``x`` is biased and ``sp.bartik(data, y='y', endog='x',
        shares=out['shares'], shocks=out['shocks'])`` recovers ``effect``.
        The default (reduced-form) draws are unchanged.

    Returns
    -------
    dict
        ``'data'``: DataFrame with ``y``, ``bartik``, ``region`` (plus ``x``
        when ``endogenous=True``);
        ``'shares'``: (n_regions, n_industries) array;
        ``'shocks'``: (n_industries,) array.

    Examples
    --------
    >>> import statspai as sp
    >>> result = sp.dgp_bartik(n_regions=20, n_industries=5, seed=0)
    >>> result['data'].shape
    (20, 3)
    >>> result['shares'].shape
    (20, 5)
    """
    rng = np.random.default_rng(seed)

    # Industry shares per region (Dirichlet -> rows sum to 1)
    shares = rng.dirichlet(np.ones(n_industries), size=n_regions)

    # National industry-level shocks
    shocks = rng.normal(0, 1, size=n_industries)

    # Bartik instrument
    bartik = shares @ shocks

    if endogenous:
        # Scale the instrument so the first stage is strong at moderate n.
        z = (bartik - bartik.mean()) / bartik.std()
        # corr(v, e) = 0.6. The factor is written out, because the one that
        # ``multivariate_normal`` finds by SVD is unique only up to sign, and
        # a seed should give the same data on every platform.
        common, spread = rng.standard_normal((n_regions, 2)).T * np.sqrt([[0.8], [0.2]])
        v, e = -common - spread, spread - common
        x = z + v
        y = effect * x + e
        data = pd.DataFrame(
            {"y": y, "x": x, "bartik": bartik, "region": np.arange(n_regions)}
        )
        data.attrs["true_effect"] = effect
        return {"data": data, "shares": shares, "shocks": shocks}

    y = effect * bartik + rng.normal(0, 1, size=n_regions)

    data = pd.DataFrame(
        {
            "y": y,
            "bartik": bartik,
            "region": np.arange(n_regions),
        }
    )
    data.attrs["true_effect"] = effect

    return {"data": data, "shares": shares, "shocks": shocks}
