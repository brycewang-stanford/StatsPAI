"""Data for tests/reference_parity/test_kitagawa_parity.py.

Three samples with a binary instrument, a binary treatment and an outcome
on the integers 1..40, so that the grid of R ``ivcheck::iv_kitagawa`` (every
distinct outcome when there are at most 50) and ``sp.kitagawa_test(n_grid=40)``
(40 equally spaced points from the smallest to the largest outcome) are the
same 40 points:

* ``valid``: a valid instrument;
* ``exclusion``: the instrument shifts the outcome directly;
* ``interior``: the treated outcomes of the low-take-up arm sit in a narrow
  band in the middle of the distribution, a violation no half-line
  ``(-inf, y]`` shows.

Run from the repository root:
    python tests/reference_parity/_fixtures/_generate_kitagawa_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _outcome(latent: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(20.5 + 6.0 * latent), 1, 40).astype(int)


def main() -> None:
    rng = np.random.default_rng(20261220)
    frames = []
    n = 900
    for sample in ("valid", "exclusion", "interior"):
        z = rng.integers(0, 2, n)
        v = rng.normal(size=n)
        if sample == "interior":
            d = (rng.uniform(size=n) < np.where(z == 1, 0.8, 0.2)).astype(int)
            latent = rng.normal(size=n)
            band = (z == 0) & (d == 1)
            latent[band] = rng.uniform(-0.08, 0.08, size=band.sum())
        else:
            d = ((0.2 + 0.5 * z + 0.3 * v) > 0.5).astype(int)
            latent = 0.5 * d + 0.4 * v + rng.normal(size=n)
            if sample == "exclusion":
                latent = latent + 2.0 * z
        y = _outcome(latent)
        y[:2] = (1, 40)  # both ends of the support are observed
        frames.append(pd.DataFrame({"sample": sample, "y": y, "d": d, "z": z}))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(Path(__file__).parent / "kitagawa_data.csv", index=False)


if __name__ == "__main__":
    main()
