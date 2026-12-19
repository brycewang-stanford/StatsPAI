"""Data for the 2026-12-20 spatial comparisons.

Run once from this directory::

    python _generate_dec20_spatial_data.py

Writes

* ``dec20_spatial_points.csv``: 200 points (six clusters plus background)
  in the square [0, 1000]^2 with a positive weight and an income value;
* ``dec20_spatial_did.csv``: 60 units x 6 periods with coordinates in
  degrees, a staggered 0/1 treatment, a covariate and an outcome with a
  direct effect of 2 and a spillover of 1 from treated neighbours;
* ``dec20_spatial_did_W.csv``: the 60 x 60 binary 5-nearest-neighbour
  matrix of those units (row i lists the neighbours of unit i);
* ``dec20_spatial_lat.gal`` / ``dec20_spatial_knn.gwt``: a 5 x 6 rook
  lattice in GeoDa GAL format and a 3-nearest-neighbour GWT file with
  distances, as GeoDa writes them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main():
    rng = np.random.default_rng(20261220)
    cent = rng.uniform(100, 900, (6, 2))
    blobs = [c + rng.normal(0, 40, (25, 2)) for c in cent]
    xy = np.clip(np.vstack(blobs + [rng.uniform(0, 1000, (50, 2))]), 0, 1000)
    xy = xy.round(3)
    pts = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    pts["w"] = rng.uniform(0.5, 2.0, len(pts)).round(3)
    pts["income"] = (20 + 0.02 * pts["x"] + rng.gamma(2.0, 3.0, len(pts))).round(4)
    pts.to_csv(HERE / "dec20_spatial_points.csv", index=False, float_format="%.17g")

    rng = np.random.default_rng(20261221)
    n, periods = 60, 6
    lon = rng.uniform(-100.0, -97.0, n).round(4)
    lat = rng.uniform(35.0, 38.0, n).round(4)
    coords = np.column_stack([lon, lat])
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    W = np.zeros((n, n), dtype=int)
    for i in range(n):
        W[i, np.argsort(d2[i], kind="stable")[:5]] = 1
    pd.DataFrame(W, columns=[f"w{j + 1}" for j in range(n)]).to_csv(
        HERE / "dec20_spatial_did_W.csv", index=False
    )
    Wr = W / W.sum(axis=1, keepdims=True)
    start = np.where(rng.random(n) < 0.45, rng.integers(3, 6, n), 99)
    alpha = rng.normal(0, 1, n)
    rows = []
    for t in range(1, periods + 1):
        dt = (start <= t).astype(float)
        x = rng.normal(0, 1, n) + 0.3 * alpha
        y = (
            alpha
            + 0.4 * t
            + 2.0 * dt
            + 1.0 * (Wr @ dt)
            + 0.5 * x
            + rng.normal(0, 0.6, n) * (1 + 0.5 * dt)
        )
        for i in range(n):
            rows.append((i + 1, t, y[i], int(dt[i]), x[i], lat[i], lon[i], i % 12))
    cols = ["unit", "time", "y", "d", "x", "lat", "lon", "region"]
    pd.DataFrame(rows, columns=cols).to_csv(
        HERE / "dec20_spatial_did.csv", index=False, float_format="%.17g"
    )

    r, c = 5, 6
    lines = [f"0 {r * c} lattice POLY_ID"]
    for i in range(r):
        for j in range(c):
            nb = [
                ii * c + jj + 1
                for ii, jj in ((i - 1, j), (i, j - 1), (i, j + 1), (i + 1, j))
                if 0 <= ii < r and 0 <= jj < c
            ]
            lines += [f"{i * c + j + 1} {len(nb)}", " ".join(map(str, nb))]
    (HERE / "dec20_spatial_lat.gal").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    p = xy[:25]
    dist = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    lines = ["0 25 points ID"]
    for i in range(25):
        for j in np.argsort(dist[i], kind="stable")[:3]:
            lines.append(f"{i + 1} {j + 1} {dist[i, j]:.10f}")
    (HERE / "dec20_spatial_knn.gwt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
