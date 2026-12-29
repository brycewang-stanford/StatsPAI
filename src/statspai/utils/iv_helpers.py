"""
Instrumental-variable helper utilities.

Small building blocks that plug around IV estimators which don't
accept vector-valued instruments. The canonical use case is using
:func:`sp.dml` with ``model='pliv'`` on a problem with multiple
excluded instruments: StatsPAI's PLIV reduced-form r(X) is scalar,
so we project the Z block onto its OLS first-stage fitted value and
pass that scalar index as the ``instrument`` argument.
"""

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq


def scalar_iv_projection(
    data: pd.DataFrame,
    treat: str,
    instruments: List[str],
    covariates: Optional[List[str]] = None,
    new_col: Optional[str] = None,
    return_column: bool = False,
) -> Union[pd.DataFrame, pd.Series]:
    """
    Project a vector of instruments onto a scalar first-stage index.

    Fits the first-stage OLS regression::

        treat ~ intercept + Z1 + Z2 + ... + X1 + X2 + ...

    and returns the in-sample fitted values. This scalar "first-stage
    index" can then be passed as a single-instrument input to
    estimators that don't accept vector-valued Z (e.g. StatsPAI's
    PLIV / IIVM implementations).

    Parameters
    ----------
    data : pd.DataFrame
    treat : str
        Endogenous treatment variable name.
    instruments : list of str
        Excluded-instrument column names. Must have length ≥ 1.
    covariates : list of str, optional
        Exogenous controls to include in the first stage.
    new_col : str, optional
        Name of the column for the scalar index. Defaults to
        ``f'{treat}_iv_hat'``.
    return_column : bool, default False
        If True, return just the fitted pandas Series. If False,
        return a copy of ``data`` with the new column appended.

    Returns
    -------
    pd.DataFrame or pd.Series
        By default, ``data`` with the fitted-value column appended.
        With ``return_column=True``, returns the fitted-value Series.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> age = rng.normal(40, 8, n)
    >>> parent_edu = rng.integers(8, 16, n).astype(float)
    >>> z1, z2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    >>> schooling = 12 + 0.8 * z1 + 0.5 * z2 + 0.1 * (age - 40) + rng.normal(0, 1, n)
    >>> earnings = 5000 + 800 * schooling + 50 * age + rng.normal(0, 2000, n)
    >>> df = pd.DataFrame({
    ...     'earnings': earnings, 'schooling': schooling,
    ...     'quarter_of_birth': z1, 'distance_to_college': z2,
    ...     'age': age, 'parent_edu': parent_edu,
    ... })
    >>> # PLIV with two excluded instruments — project onto a scalar index first
    >>> df_aug = sp.scalar_iv_projection(
    ...     df, treat='schooling',
    ...     instruments=['quarter_of_birth', 'distance_to_college'],
    ...     covariates=['age', 'parent_edu'],
    ... )
    >>> 'schooling_iv_hat' in df_aug.columns
    True
    >>> result = sp.dml(df_aug, y='earnings', treat='schooling',
    ...                 covariates=['age', 'parent_edu'],
    ...                 model='pliv',
    ...                 instrument='schooling_iv_hat')

    Notes
    -----
    Projecting instruments onto a scalar index loses power relative to
    a full multi-instrument 2SLS when the instruments are heterogeneous,
    but the bias of the causal estimate remains valid under the same
    exogeneity conditions. A proper multi-instrument DML (vector r(X)
    and a Cragg-Donald-style first-stage test) is on the roadmap.
    """
    if not instruments:
        raise ValueError("instruments must be a non-empty list of column names")
    covariates = list(covariates or [])
    required = [treat] + list(instruments) + covariates
    check_columns(
        data,
        {"treat": treat, "instruments": list(instruments), "covariates": covariates},
        function="sp.scalar_iv_projection",
    )

    df = data[required].dropna()
    if len(df) < len(required) + 5:
        raise ValueError(
            f"Too few complete rows ({len(df)}) for first-stage OLS "
            f"on {len(required)} variables."
        )

    Y = df[treat].values.astype(float)
    Z = df[list(instruments)].values.astype(float)
    X = df[covariates].values.astype(float) if covariates else np.zeros((len(df), 0))
    design = np.column_stack([np.ones(len(df)), Z, X])

    beta, *_ = _lstsq(design, Y, rcond=None)
    fitted_in_sample = design @ beta

    # Build the fitted series aligned to the ORIGINAL data index.
    # Rows dropped by dropna() get NaN so the caller can detect them.
    fitted = pd.Series(np.nan, index=data.index, dtype=float)
    fitted.loc[df.index] = fitted_in_sample

    col_name = new_col or f"{treat}_iv_hat"
    if return_column:
        fitted.name = col_name
        return fitted

    out = data.copy()
    out[col_name] = fitted
    return out
