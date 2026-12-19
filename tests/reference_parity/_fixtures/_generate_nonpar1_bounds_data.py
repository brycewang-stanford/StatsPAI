"""Synthetic data of the bounds and diversity fixtures. Run once; R, Stata
and the tests read the same bytes.

* ``nonpar1_iv.csv`` (500 rows): linear model with an endogenous ``x``, two
  imperfect instruments (``zneg`` negatively and ``zpos`` positively
  correlated with ``x``, both correlated with the error) and two exogenous
  controls. For ``sp.iv_bounds`` against Stata ``imperfectiv``.
* ``nonpar1_bp_cells.csv``: cell counts of (z, d, y) for eight binary IV
  designs, including the Vitamin A table of Balke and Pearl (1997) as
  printed in the help page of R ``bpbounds``. For ``sp.balke_pearl``.
* ``nonpar1_binary.csv`` (600 rows): binary outcome and treatment with two
  covariates. For the plain-means Manski bounds of ``sp.ml_bounds`` against
  Stata ``tebounds``.
* ``nonpar1_species.csv``: site-by-species abundances in long form (zero
  counts, a one-species site, a site with one individual). For
  ``sp.diversity_index`` against R ``vegan``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(2026122001)

# ---- imperfect instruments --------------------------------------------
n = 500
w1 = rng.normal(size=n)
w2 = (rng.uniform(size=n) < 0.4).astype(int)
v = rng.normal(size=n)
e = rng.normal(size=n)
zneg = rng.normal(size=n) + 0.3 * w1
zpos = rng.normal(size=n) - 0.2 * w2
u = 0.25 * zneg + 0.2 * zpos + 0.8 * v + 0.5 * e
x = -0.9 * zneg + 0.7 * zpos + v + 0.4 * w1 + 0.3 * w2
y = 1.0 * x + 0.5 * w1 - 0.7 * w2 + u
pd.DataFrame(
    {
        "y": np.round(y, 6),
        "x": np.round(x, 6),
        "zneg": np.round(zneg, 6),
        "zpos": np.round(zpos, 6),
        "w1": np.round(w1, 6),
        "w2": w2,
    }
).to_csv(HERE / "nonpar1_iv.csv", index=False)

# ---- binary IV cell counts --------------------------------------------
cells = []


def add(case, counts):
    """counts[(z, d, y)] -> rows."""
    for (z, d, yv), c in sorted(counts.items()):
        cells.append({"case": case, "z": z, "d": d, "y": yv, "n": int(c)})


# Vitamin A (Balke and Pearl 1997, Table 1; counts as in bpbounds' help)
add(
    "vitamin_a",
    {
        (0, 0, 0): 74,
        (0, 0, 1): 11514,
        (0, 1, 0): 0,
        (0, 1, 1): 0,
        (1, 0, 0): 34,
        (1, 0, 1): 2385,
        (1, 1, 0): 12,
        (1, 1, 1): 9663,
    },
)


def simulate(case, size, p_z, take, y_prob):
    """Types: take[z] = P(D = 1 | Z = z) by a latent u; y depends on d, u."""
    u_ = rng.uniform(size=size)
    z = (rng.uniform(size=size) < p_z).astype(int)
    d = (u_ < np.where(z == 1, take[1], take[0])).astype(int)
    py = y_prob[0] + y_prob[1] * d + y_prob[2] * u_
    yv = (rng.uniform(size=size) < py).astype(int)
    counts = {(a, b, c): 0 for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    for a, b, c in zip(z, d, yv):
        counts[(a, b, c)] += 1
    add(case, counts)


simulate("strong", 2000, 0.5, (0.15, 0.85), (0.2, 0.3, 0.3))
simulate("weak", 1500, 0.4, (0.40, 0.55), (0.1, 0.2, 0.6))
simulate("negative_first_stage", 1800, 0.5, (0.80, 0.25), (0.3, 0.25, 0.2))
simulate("small", 120, 0.5, (0.30, 0.70), (0.5, -0.3, 0.3))
simulate("unbalanced", 3000, 0.1, (0.05, 0.60), (0.05, 0.6, 0.2))
simulate("no_effect", 1000, 0.5, (0.20, 0.90), (0.4, 0.0, 0.2))
simulate("harmful", 1000, 0.6, (0.10, 0.75), (0.7, -0.5, 0.2))
pd.DataFrame(cells).to_csv(HERE / "nonpar1_bp_cells.csv", index=False)

# ---- binary outcome and treatment ---------------------------------------
n = 600
x1 = rng.normal(size=n)
x2 = rng.integers(0, 3, size=n)
d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.6 * x1 - 0.3)))).astype(int)
yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.5 * d + 0.4 * x1 - 0.2 * x2)))).astype(
    int
)
pd.DataFrame({"yb": yb, "d": d, "x1": np.round(x1, 6), "x2": x2}).to_csv(
    HERE / "nonpar1_binary.csv", index=False
)

# ---- species abundances --------------------------------------------------
rows = []
species = [f"sp{j:02d}" for j in range(1, 13)]
for s in range(1, 11):
    lam = rng.gamma(0.6, 8.0, size=len(species))
    counts = rng.poisson(lam)
    counts[rng.uniform(size=len(species)) < 0.25] = 0
    if counts.sum() == 0:
        counts[0] = 3
    for name, c in zip(species, counts):
        rows.append({"site": f"s{s:02d}", "species": name, "count": int(c)})
for name, c in zip(species, [17] + [0] * 11):  # one species
    rows.append({"site": "s11", "species": name, "count": c})
for name, c in zip(species, [0, 1] + [0] * 10):  # one individual
    rows.append({"site": "s12", "species": name, "count": c})
for name in species:  # perfectly even
    rows.append({"site": "s13", "species": name, "count": 5})
pd.DataFrame(rows).to_csv(HERE / "nonpar1_species.csv", index=False)
