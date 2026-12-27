"""Data of ``_generate_opt27_spatial.R`` and ``_generate_opt27_mgwr.py``.

90 clustered points with an asymmetric four-nearest-neighbour matrix, one
endogenous regressor, a skewed error variance.

python tests/reference_parity/_fixtures/_generate_opt27_spatial_data.py
"""

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(2714)
    n = 90
    u, v = rng.beta(0.7, 1.4, n) * 100, rng.uniform(0, 60, n)
    x1, x2, z = rng.normal(size=n), rng.gamma(2, 1, n), rng.normal(size=n)
    e = rng.normal(size=n) * (0.5 + 0.3 * x2)
    D = np.hypot(u[:, None] - u, v[:, None] - v)
    np.fill_diagonal(D, np.inf)
    W = np.zeros((n, n))
    np.put_along_axis(W, np.argsort(D, axis=1)[:, :4], 0.25, axis=1)
    d1 = 0.8 * z + 0.3 * x1 + 0.6 * e + rng.normal(size=n)
    mean = 1 + 0.7 * x1 - 0.4 * x2 + u / 50 * x1
    y = np.linalg.solve(
        np.eye(n) - 0.35 * W, mean + np.linalg.solve(np.eye(n) - 0.4 * W, e)
    )
    w = 0.6 * d1 + mean + e
    cols = dict(u=u, v=v, x1=x1, x2=x2, z=z, d1=d1, y=y, yiv=w)
    pd.DataFrame(cols).round(10).to_csv(
        HERE / "opt27_spatial.csv", index=False, float_format="%.17g"
    )
    np.savetxt(HERE / "opt27_spatial_W.csv", W, delimiter=",", fmt="%g")


if __name__ == "__main__":
    main()
