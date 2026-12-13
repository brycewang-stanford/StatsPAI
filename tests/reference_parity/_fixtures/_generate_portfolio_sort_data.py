"""Synthetic stock panel behind the portfolio-sort parity tests.

60 months of 80 to 121 stocks. ``signal`` and ``size`` are continuous,
``price`` is coarse (many ties), ``mkt`` and ``smb`` are factors. No value is
missing, because the references disagree on what a missing return does.

    python tests/reference_parity/_fixtures/_generate_portfolio_sort_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261213)
parts = []
shock = 0.0
for month in range(1, 61):
    n = int(rng.integers(80, 122))
    ids = np.sort(rng.choice(np.arange(1, 161), size=n, replace=False))
    shock = 0.4 * shock + rng.normal(0, 1.0)
    mkt, smb = rng.normal(0.6, 4.0), rng.normal(0.2, 2.5)
    size = np.exp(rng.normal(5.0, 1.6, n))
    signal = rng.normal(0, 1, n) + 0.25 * np.log(size)
    price = np.round(np.exp(rng.normal(1.5, 0.6, n)), 0) + 1
    beta = rng.normal(1.0, 0.2, n)
    ret = (0.3 + 0.3 * shock) * signal + beta * mkt + 0.4 * smb + rng.normal(0, 6.0, n)
    parts.append(
        pd.DataFrame(
            {
                "id": ids,
                "month": month,
                "exchcd": rng.choice([1, 2, 3], size=n, p=[0.4, 0.1, 0.5]),
                "signal": np.round(signal, 8),
                "size": np.round(size, 6),
                "price": price.astype(int),
                "ret": np.round(ret, 8),
                "mkt": round(mkt, 8),
                "smb": round(smb, 8),
            }
        )
    )
out = Path(__file__).with_name("portfolio_sort_data.csv")
pd.concat(parts).to_csv(out, index=False, float_format="%.10g")
