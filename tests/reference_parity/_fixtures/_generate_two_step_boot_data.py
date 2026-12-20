"""Data and recorded resamples for ``test_two_step_bootstrap_replay_parity``.

``two_step_boot_data.csv``: 40 clusters of 4 to 8 rows; an endogenous
regressor ``d`` with instrument ``z``, a selection indicator ``s`` and an
outcome ``y`` (observed for every row; the selection model uses ``s == 1``).

``two_step_boot_draws.json``: the rows (and the ``idcluster`` ids) of every
resample that ``sp.two_step_bootstrap`` makes, recorded by the first step,
which receives the resampled frame.

    python tests/reference_parity/_fixtures/_generate_two_step_boot_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
N_BOOT = 80
CASES = {
    "rows": dict(seed=21),
    "cluster": dict(seed=22, cluster="g"),
    "idcluster": dict(seed=23, cluster="g", idcluster="cid"),
}


def make_data() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    g = np.repeat(np.arange(1, 41), rng.integers(4, 9, size=40))
    n = len(g)
    a = rng.normal(size=41)[g]
    x, z, u = rng.normal(size=(3, n))
    d = 0.8 * z + 0.3 * x + 0.5 * u + 0.4 * a + rng.normal(size=n)
    s = (0.4 + 0.9 * z + 0.3 * x + 0.6 * u + 0.8 * rng.normal(size=n) > 0).astype(int)
    y = 1.0 + 0.5 * d - 0.4 * x + u + 0.5 * a
    cols = dict(row=np.arange(1, n + 1), g=g, x=x, z=z, d=d, s=s, y=y)
    return pd.DataFrame(cols).round(6)


def main() -> None:
    path = HERE / "two_step_boot_data.csv"
    make_data().to_csv(path, index=False, lineterminator="\n")
    data = pd.read_csv(path)
    out = {}
    for name, kw in CASES.items():
        rows, ids = [], []

        def record(frame: pd.DataFrame) -> pd.DataFrame:
            rows.append(frame["row"].tolist())
            if "cid" in frame:
                ids.append(frame["cid"].tolist())
            return frame

        sp.two_step_bootstrap(
            record, lambda f: f[["y"]].mean(), data, n_boot=N_BOOT, **kw
        )
        # the first call is the point estimate on the data itself
        out[name] = {**kw, "n_boot": N_BOOT, "rows": rows[1:], "cid": ids[1:]}
    (HERE / "two_step_boot_draws.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
