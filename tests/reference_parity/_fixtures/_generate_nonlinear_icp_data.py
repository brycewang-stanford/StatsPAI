"""Data for tests/reference_parity/test_nonlinear_icp_r_parity.py.

``nonlinear_icp_data.csv``: four designs of 600 rows (``case``, ``env``,
``x1``, ``x2``, ``x3``, ``y``). ``x1`` and ``x3`` are the parents of ``y``
and shift with the environment, ``x2`` is a child of ``y``. Cases 0 and 1
are linear in ``x1``, cases 2 and 3 add ``sin(2 x1)``; cases 0 and 2 have
two environments, cases 1 and 3 three. Case 4 (two environments) has an
``x1`` with four values and an effect that is not monotone in it.

    python tests/reference_parity/_fixtures/_generate_nonlinear_icp_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    parts = []
    for case, (nonlinear, k) in enumerate(
        [(False, 2), (False, 3), (True, 2), (True, 3)]
    ):
        rng = np.random.default_rng(100 + case)
        n = 600
        env = np.repeat(np.arange(k), n // k)
        x1 = 1.5 * env + rng.normal(size=n)
        x3 = rng.normal(size=n) + 0.5 * env
        signal = np.sin(2 * x1) + 0.5 * x1 if nonlinear else 1.2 * x1
        y = signal + 0.8 * x3 + 0.4 * rng.normal(size=n)
        x2 = y + rng.normal(size=n)
        parts.append(
            pd.DataFrame(
                {"case": case, "env": env, "x1": x1, "x2": x2, "x3": x3, "y": y}
            )
        )
    rng = np.random.default_rng(104)
    n = 600
    env = np.repeat([0, 1], n // 2)
    x1 = np.minimum(rng.poisson(0.8 + 0.8 * env), 3)
    x3 = rng.normal(size=n) + 0.5 * env
    y = np.array([0.0, 2.0, -1.0, 0.5])[x1] + x3**2 + 0.4 * rng.normal(size=n)
    x2 = y + rng.normal(size=n)
    parts.append(
        pd.DataFrame({"case": 4, "env": env, "x1": x1, "x2": x2, "x3": x3, "y": y})
    )
    pd.concat(parts).round(6).to_csv(HERE / "nonlinear_icp_data.csv", index=False)


if __name__ == "__main__":
    main()
