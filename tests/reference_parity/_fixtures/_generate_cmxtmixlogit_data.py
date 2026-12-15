"""Panel choice data for ``_generate_cmxtmixlogit_stata.do`` (synthetic)."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(5)
    rows = []
    for i in range(90):
        b = rng.normal([1.0, 0.5], [0.8, 0.6])
        for t in range(3):
            price, x = rng.normal(size=3), rng.normal(size=(3, 2))
            u = -0.7 * price + x @ b + rng.gumbel(size=3)
            for j in range(3):
                z = [round(float(v), 4) for v in (price[j], *x[j])]
                rows.append(
                    (i + 1, t + 1, 3 * i + t + 1, j + 1, *z, int(j == u.argmax()))
                )
    names = ["id", "t", "chid", "alt", "price", "qual", "speed", "choice"]
    out = Path(__file__).resolve().parent / "cmxtmixlogit_data.csv"
    pd.DataFrame(rows, columns=names).to_csv(out, index=False)


if __name__ == "__main__":
    main()
