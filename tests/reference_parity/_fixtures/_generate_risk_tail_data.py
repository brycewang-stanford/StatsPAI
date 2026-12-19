"""One return series with fat tails and volatility clusters (seed fixed).

GARCH(1, 1) with Student t(5) shocks, 900 periods, rounded to 1e-6 so that R
and Python parse the same doubles. Read by ``_generate_risk_tail_R.R`` and by
``test_risk_tail_parity.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rs = np.random.RandomState(20261220)
    n = 900
    z = rs.standard_t(5, size=n) * np.sqrt(3.0 / 5.0)
    r = np.empty(n)
    s2 = 1e-4
    for t in range(n):
        r[t] = 0.0004 + np.sqrt(s2) * z[t]
        s2 = 4e-6 + 0.12 * (r[t] - 0.0004) ** 2 + 0.84 * s2
    pd.DataFrame({"r": np.round(r, 6)}).to_csv(
        HERE / "risk_tail_returns.csv", index=False
    )


if __name__ == "__main__":
    main()
