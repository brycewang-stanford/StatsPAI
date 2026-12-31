"""Data of the second-side comparisons added on 2027-01-01 (``dayone_*.csv``).

    python tests/reference_parity/_fixtures/_generate_dayone_data.py

Read by ``_generate_dayone_{net,ts,causal}.do`` and
``_generate_dayone_formulaiv.R``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent


def save(name, frame):
    frame.to_csv(OUT / f"dayone_{name}.csv", index=False, float_format="%.17g")


# --- a weighted directed network
r = np.random.default_rng(12)
n = 15
A = np.where(r.random((n, n)) < 0.28, r.integers(1, 6, (n, n)), 0)
np.fill_diagonal(A, 0)
save("net_wdir", pd.DataFrame(A, columns=[f"v{k + 1}" for k in range(n)]))

# --- eacf: ARMA(1, 1)
r = np.random.default_rng(5)
e = r.normal(size=260)
y = np.zeros(260)
for t in range(1, 260):
    y[t] = 0.7 * y[t - 1] + e[t] + 0.4 * e[t - 1]
save("eacf", pd.DataFrame({"t": range(200), "y": 3.0 + y[60:]}))

# --- tvar: two regimes on the first lag of y1
r = np.random.default_rng(31)
z = np.zeros((260, 2))
for t in range(2, 260):
    if z[t - 1, 0] <= 0.2:
        m = [0.3, 0.1] + np.array([[0.5, 0.1], [0.2, 0.3]]) @ z[t - 1]
    else:
        m = [-0.2, 0.4] + np.array([[0.1, -0.2], [0.0, 0.6]]) @ z[t - 1]
    z[t] = m + 0.8 * r.normal(size=2)
save("tvar", pd.DataFrame({"t": range(260), "y1": z[:, 0], "y2": z[:, 1]}))

# --- gvar: four units, two variables
r = np.random.default_rng(8)
N, T = 4, 160
M = 0.45 * np.eye(2 * N) + 0.06 * r.random((2 * N, 2 * N))
x = np.zeros((T, 2 * N))
for t in range(1, T):
    x[t] = 0.2 + M @ x[t - 1] + r.normal(size=2 * N) @ np.diag(1 + 0.2 * np.arange(8))
save(
    "gvar",
    pd.DataFrame(
        [
            (u + 1, t + 1, x[t, 2 * u], x[t, 2 * u + 1])
            for u in range(N)
            for t in range(T)
        ],
        columns=["unit", "t", "y", "p"],
    ),
)

# --- silverman_test: a two-component mixture
r = np.random.default_rng(77)
save("modes", pd.DataFrame({"x": np.r_[r.normal(0, 1, 90), r.normal(3.2, 0.9, 60)]}))

# --- midas: monthly x, quarterly y
r = np.random.default_rng(44)
q = 90
xm = np.zeros(3 * q)
for t in range(1, 3 * q):
    xm[t] = 0.6 * xm[t - 1] + r.normal()
yq = np.zeros(q)
for t in range(2, q):
    k = 3 * (t - 1) + 2
    yq[t] = 0.5 + 0.4 * yq[t - 1] + 0.5 * xm[k] + 0.2 * xm[k - 1] + 0.5 * r.normal()
save("midas_m", pd.DataFrame({"m": range(3 * q), "x": xm}))
save("midas_q", pd.DataFrame({"q": range(q), "y": yq}))

# --- discos: 8 units, 7 periods, unequal cells
r = np.random.default_rng(31)
loc = dict(zip(range(1, 9), [2.5, 1.0, 2.0, 3.0, 4.0, 2.2, 2.9, 1.6]))
sc = dict(zip(range(1, 9), [1.1, 0.8, 1.0, 1.3, 0.9, 1.2, 0.7, 1.05]))
save(
    "disco",
    pd.DataFrame(
        [
            (u, t, r.normal(loc[u] + 0.2 * t + 0.8 * (u == 1 and t >= 5), sc[u]))
            for u in loc
            for t in range(1, 8)
            for _ in range(40 + 3 * u)
        ],
        columns=["id", "time", "y"],
    ),
)

# --- cgs_continuous_did
r = np.random.default_rng(6)
N = 400
d = np.where(r.random(N) < 0.35, 0, r.uniform(0.1, 1, N))
u = r.normal(size=N)
save(
    "cont",
    pd.DataFrame(
        [
            (
                k + 1,
                t,
                d[k],
                2 * (d[k] > 0),
                u[k]
                + 0.3 * t
                + (t == 2) * (1.2 * d[k] - 0.5 * d[k] ** 2)
                + 0.5 * r.normal(),
            )
            for k in range(N)
            for t in (1, 2)
        ],
        columns=["id", "t", "d", "g", "y"],
    ),
)

# --- dyadic_regression: one row per pair, and both directions
r = np.random.default_rng(9)
n = 14
a = r.normal(size=n)
for name, keep in (("und", lambda i, j: i < j), ("dir", lambda i, j: i != j)):
    rows = []
    for i in range(n):
        for j in range(n):
            if keep(i, j):
                x1, x2 = r.normal() + 0.5 * a[i], r.normal()
                rows.append(
                    (
                        i + 1,
                        j + 1,
                        x1,
                        x2,
                        0.6 * x1 - 0.2 * x2 + a[i] + a[j] + r.normal(),
                    )
                )
    save(f"dyad_{name}", pd.DataFrame(rows, columns=["i", "j", "x1", "x2", "y"]))

# --- bunching: individual earnings, kink at 50
r = np.random.default_rng(3)
z = np.r_[r.normal(52, 9, 9000), r.uniform(48.5, 51.5, 700)]
save("bunch", pd.DataFrame({"z": z[(z > 30.5) & (z < 69.5)]}))

# --- conformal_regression
r = np.random.default_rng(17)
N = 160
x1, x2 = r.normal(size=N), r.uniform(size=N)
save(
    "conf",
    pd.DataFrame({"x1": x1, "x2": x2, "y": 1 + x1 - 2 * x2 + r.standard_t(4, size=N)}),
)

# --- recentered_iv: 60 counterfactual draws of the shocks
r = np.random.default_rng(7)
N, S = 200, 60
ex = r.uniform(0, 2, N)
F = r.binomial(1, 0.5, (N, S)) * ex[:, None]
zz = r.binomial(1, 0.5, N) * ex
w = r.normal(size=N)
x = zz + 0.5 * ex + r.normal(size=N)
y = 1.5 * x + 2 * ex + 0.3 * w + r.normal(size=N)
f = pd.DataFrame(F, columns=[f"f{s + 1}" for s in range(S)])
save("fiv", pd.concat([pd.DataFrame({"y": y, "x": x, "z": zz, "w": w}), f], axis=1))

# --- scinference: one treated unit that is a mixture of two donors, 30 periods
# before the treatment, 6 after it, an effect of one
rng = np.random.default_rng(20270101)
factor = np.cumsum(rng.normal(size=(36, 2)), axis=0)
donors = factor @ rng.uniform(0, 1, size=(2, 8)) + rng.normal(0, 0.5, (36, 8))
y = 0.6 * donors[:, 0] + 0.4 * donors[:, 3] + rng.normal(0, 0.5, 36)
y[30:] += 1.0
wide = pd.DataFrame(donors, columns=[f"d{j}" for j in range(1, 9)])
wide.insert(0, "y", y)
wide.round(6).to_csv(OUT / "dayone_scinf.csv", index_label="t")

# --- fairlieR: two groups of the same size, so that nothing is drawn
r = np.random.default_rng(1999)
N = 300
g = np.repeat([0, 1], N // 2)
x1, x2 = r.normal(0.4 * g, 1), r.normal(-0.3 * g, 1)
x3 = r.uniform(size=N) + 0.2 * g
eta = -0.2 + 0.7 * x1 - 0.5 * x2 + 0.6 * x3 + 0.3 * g
yb = (r.uniform(size=N) < 1 / (1 + np.exp(-eta))).astype(int)
save("fairlie", pd.DataFrame({"y": yb, "g": g, "x1": x1, "x2": x2, "x3": x3}))
