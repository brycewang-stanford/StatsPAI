"""Data for ``test_cate_tools_R_parity.py`` (written once, read by both sides).

``cate_tools_data.csv``, n = 600:

* ``x1``, ``x2``: covariates; ``d``: confounded binary treatment;
  ``y``, ``y2``: two evaluation points of a functional outcome.
* ``tau``: a continuous per-unit effect (no ties), about a fifth negative.
* ``g``: a three-level group label.
* ``c1``, ``c2``: three well-separated Gaussian clusters, and ``yc`` an
  outcome whose treatment effect differs by cluster.

    python tests/reference_parity/_fixtures/_generate_cate_tools_data.py
    Rscript tests/reference_parity/_fixtures/_generate_cate_tools_R.R
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "cate_tools_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 600
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    ps = 1 / (1 + np.exp(-(0.6 * x1 - 0.4 * x2)))
    d = (rng.uniform(size=n) < ps).astype(int)
    tau = 0.8 + 0.9 * x1 + 0.3 * rng.normal(size=n)
    y = 1.0 + 0.5 * x1 + x2 + (1.0 + 0.5 * x1) * d + rng.normal(size=n)
    y2 = y + 0.4 * d * x2 + 0.5 * rng.normal(size=n)
    g = rng.integers(0, 3, size=n)
    centre = np.array([[-6.0, 0.0], [0.0, 6.0], [6.0, -1.0]])[rng.integers(0, 3, n)]
    c = centre + rng.normal(scale=0.7, size=(n, 2))
    yc = 2.0 + (1.0 + 0.25 * centre[:, 0]) * d + rng.normal(size=n)
    df = pd.DataFrame(
        dict(y=y, y2=y2, d=d, x1=x1, x2=x2, tau=tau, g=g, c1=c[:, 0], c2=c[:, 1], yc=yc)
    )
    df.to_csv(OUT, index=False, float_format="%.17g")
    print(f"wrote {OUT.name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
