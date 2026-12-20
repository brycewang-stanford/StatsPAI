"""Write the three data files of ``test_dec20b_proximal_bridges_parity.py``.

Run once (2026-12-20); the CSV files are committed and read by both sides.

* ``dec20b_proximal_pdr.csv``: two unmeasured confounders, two proxies of each
  kind, two covariates, logistic treatment, heteroskedastic outcome.
* ``dec20b_proximal_fortified.csv``: the design of Yu, Shi and Tchetgen
  Tchetgen (2025), section 4 (``z1`` valid, ``z2`` not), plus a third proxy
  that is not valid either.
* ``dec20b_proximal_bidirectional.csv``: the design of Min, Zhang and Luo
  (2025), section 4.1, with a second covariate. The feedback system is
  written in its equilibrium form.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def _write(name: str, cols: dict) -> None:
    pd.DataFrame(cols).to_csv(HERE / name, index=False, float_format="%.17g")


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 1500
    u1, u2, x1, x2 = rng.normal(size=(4, n))
    p = 1 / (1 + np.exp(-(0.2 + 0.8 * u1 - 0.6 * u2 + 0.4 * x1)))
    d = (rng.random(n) < p).astype(int)
    z1 = u1 + 0.3 * d + 0.2 * x2 + 0.5 * rng.normal(size=n)
    z2 = u2 + 0.3 * x1 + 0.5 * rng.normal(size=n)
    w1 = u1 + 0.3 * x1 + 0.5 * rng.normal(size=n)
    w2 = 0.3 * u1 + u2 + 0.5 * rng.normal(size=n)
    y = 1 + 2 * d + 1.5 * u1 - u2 + 0.5 * x1 + 0.3 * x2 + 0.4 * d * u1
    y = y + (0.5 + 0.5 * np.abs(x1)) * rng.normal(size=n)
    _write(
        "dec20b_proximal_pdr.csv",
        dict(y=y, d=d, z1=z1, z2=z2, w1=w1, w2=w2, x1=x1, x2=x2),
    )

    n = 2500
    chol = np.linalg.cholesky(np.full((3, 3), 0.5) + 0.5 * np.eye(3))
    x, z2, u = chol @ rng.normal(size=(3, n))
    d = (rng.random(n) < 1 / (1 + np.exp(-2 * (u - 0.5 * x)))).astype(int)
    z1 = 2 * (2 * d - 1) * (u - 0.5 * x) + 0.5 * rng.normal(size=n)
    z3 = 0.5 * u + 0.3 * d * u + rng.normal(size=n)
    w = -1 - x - 0.5 * u + 0.25 * z2 + 0.1 * z3 + 0.5 * rng.normal(size=n)
    y = 1 + x + 0.25 * u + 2 * d - 0.25 * z2 + 0.2 * z3 + 0.25 * rng.normal(size=n)
    _write(
        "dec20b_proximal_fortified.csv", dict(y=y, d=d, z1=z1, z2=z2, z3=z3, w=w, x=x)
    )

    n = 800
    v1, v2 = rng.normal(size=(2, n))
    flip = rng.choice([-1.0, 1.0], size=(3, n))
    u = np.exp(v1) + 0.8 * v1 * v2 + flip[0]
    z = 1 + u - 0.5 * v1 + rng.normal(size=n)
    w = 1 - u + 0.5 * v1 + rng.normal(size=n)
    a = 1 + v1 + 0.3 * v2 + z + 0.5 * u + flip[1]
    g = -1 - v1 + 2 * w - 0.5 * u + flip[2]
    _write(
        "dec20b_proximal_bidirectional.csv",
        dict(d=(a - 0.5 * g) / 1.25, y=(g + 0.5 * a) / 1.25, z=z, w=w, v1=v1, v2=v2),
    )


if __name__ == "__main__":
    main()
