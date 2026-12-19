"""Write the two data files of tests/reference_parity/test_ivdiag_stata_parity.py.

``ivdiag_syn.csv``: 200 time-ordered rows with AR(1), heteroskedastic errors,
two endogenous regressors, four instruments (``z4`` enters ``y`` directly, so
it is invalid) and a 40-group id. The draw is the one that
``tests/test_book_dec05r2_ivdiag.py`` has used since 2026-12-05.

``ivdiag_lutkepohl.csv``: income and investment of Stata's ``webuse
lutkepohl`` (West German quarterly data, 1960q1-1982q4), as integers. The
first two investment values are left empty: they are outside every
estimation sample that uses two lags of income.

Run once: ``python _generate_ivdiag_data.py``. Stata and Python read the
same bytes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

INCOME = [451, 465] + [
    485, 493, 509, 520, 521, 540, 548, 558, 574, 583, 591, 599, 610, 627,
    642, 653, 660, 694, 709, 734, 751, 763, 766, 779, 808, 785, 794, 799,
    799, 812, 837, 853, 876, 897, 922, 949, 979, 988, 1025, 1063, 1104,
    1131, 1137, 1178, 1211, 1256, 1290, 1314, 1346, 1385, 1416, 1436, 1462,
    1493, 1516, 1557, 1613, 1642, 1690, 1759, 1756, 1780, 1807, 1831, 1873,
    1897, 1910, 1943, 1976, 2018, 2040, 2070, 2121, 2132, 2199, 2253, 2276,
    2318, 2369, 2423, 2457, 2470, 2521, 2545, 2580, 2620, 2639, 2618, 2628,
    2651,
]  # fmt: skip
INVESTMENT = [
    185, 192, 211, 202, 207, 214, 231, 229, 234, 237, 206, 250, 259, 263,
    264, 280, 282, 292, 286, 302, 304, 307, 317, 314, 306, 304, 292, 275,
    273, 301, 280, 289, 303, 322, 315, 339, 364, 371, 375, 432, 453, 460,
    475, 496, 494, 498, 526, 519, 516, 531, 573, 551, 538, 532, 558, 524,
    525, 519, 526, 510, 519, 538, 549, 570, 559, 584, 611, 597, 603, 619,
    635, 658, 675, 700, 692, 759, 782, 816, 844, 830, 853, 852, 833, 860,
    870, 830, 801, 824, 831, 830,
]  # fmt: skip


def synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 200
    z = rng.normal(size=(n, 4))
    x1 = rng.normal(size=n)
    x2 = rng.uniform(size=n)
    e = np.zeros(n)
    eps = rng.normal(size=n) * (0.5 + np.abs(z[:, 0]))
    for t in range(n):
        e[t] = (0.4 * e[t - 1] if t else 0) + eps[t]
    v = 0.5 * e + rng.normal(size=n)
    w = rng.normal(size=n)
    d1 = 0.8 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * z[:, 2] + 0.2 * z[:, 3] + 0.3 * x1 + v
    d2 = 0.3 * z[:, 0] - 0.6 * z[:, 1] + 0.5 * z[:, 3] + 0.4 * z[:, 2] + w + 0.3 * e
    y = 1 + 1.5 * d1 - 0.7 * d2 + 0.5 * x1 - 0.3 * x2 + e + 0.3 * z[:, 3]
    return pd.DataFrame(
        dict(
            t=np.arange(1, n + 1),
            y=y,
            d1=d1,
            d2=d2,
            x1=x1,
            x2=x2,
            z1=z[:, 0],
            z2=z[:, 1],
            z3=z[:, 2],
            z4=z[:, 3],
            g=np.repeat(np.arange(40), 5),
        )
    ).round(8)


def lutkepohl() -> pd.DataFrame:
    inv = [""] * 2 + [str(v) for v in INVESTMENT]
    return pd.DataFrame(
        {"t": np.arange(1, len(INCOME) + 1), "investment": inv, "income": INCOME}
    )


if __name__ == "__main__":
    synthetic().to_csv(HERE / "ivdiag_syn.csv", index=False, lineterminator="\n")
    lutkepohl().to_csv(HERE / "ivdiag_lutkepohl.csv", index=False, lineterminator="\n")
