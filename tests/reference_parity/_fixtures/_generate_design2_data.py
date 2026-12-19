"""Data for the design2 parity fixtures (2026-12-20).

* ``design2_panel.csv``: an unbalanced panel (60 units, 3 to 8 periods)
  with a unit effect, for ``sp.xttest0`` and ``sp.nlcom``. A balanced
  subset is the rows with ``bal == 1`` (the first three periods).
* ``design2_poll.csv`` / ``design2_cells.csv``: a survey sample that
  over-represents some party-by-age cells and the population table of
  the cells within four regions, for ``sp.poststratify``.

    python tests/reference_parity/_fixtures/_generate_design2_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    rows = []
    for i in range(60):
        u = 0.6 * rng.normal()
        periods = int(rng.integers(3, 9))
        for t in range(periods):
            x1 = rng.normal() + 0.4 * u
            x2 = rng.normal()
            y = 1.0 + 0.8 * x1 - 0.5 * x2 + u + rng.normal()
            d = int(0.3 + 0.9 * x1 - 0.6 * x2 + rng.logistic() > 0)
            rows.append(dict(id=i + 1, t=t + 1, y=y, x1=x1, x2=x2, d=d, bal=int(t < 3)))
    return pd.DataFrame(rows)


def poll():
    rng = np.random.default_rng(20261221)
    n = 900
    pid = rng.choice(["dem", "ind", "rep"], n, p=[0.25, 0.2, 0.55])
    age = rng.choice(["a18", "a35", "a60"], n, p=[0.2, 0.3, 0.5])
    base = {"dem": -1.2, "ind": 0.0, "rep": 1.1}
    shift = {"a18": -0.4, "a35": 0.0, "a60": 0.5}
    eta = np.array([base[p] + shift[a] for p, a in zip(pid, age)])
    vote = (rng.logistic(size=n) < eta).astype(int)
    score = 50 + 10 * eta + rng.normal(scale=8, size=n)
    sample = pd.DataFrame({"vote": vote, "score": score, "pid": pid, "age": age})
    cells = []
    for region in ("east", "north", "south", "west"):
        for p in ("dem", "ind", "rep"):
            for a in ("a18", "a35", "a60"):
                cells.append(
                    dict(region=region, pid=p, age=a, N=int(rng.integers(200, 5000)))
                )
    return sample, pd.DataFrame(cells)


def main() -> None:
    panel().to_csv(HERE / "design2_panel.csv", index=False, float_format="%.17g")
    sample, cells = poll()
    sample.to_csv(HERE / "design2_poll.csv", index=False, float_format="%.17g")
    cells.to_csv(HERE / "design2_cells.csv", index=False)
    print("wrote design2_panel.csv, design2_poll.csv, design2_cells.csv")


if __name__ == "__main__":
    main()
