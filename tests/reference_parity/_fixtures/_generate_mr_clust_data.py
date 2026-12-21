"""Summary statistics for ``sp.mr_clust`` against R ``mrclust``.

``mr_clust_data.csv``: 60 variants in three well-separated groups of 20
with causal ratios 0, 0.5 and -0.4.

``mr_clust_paper.csv``: the design of Foley et al. (2021, Section 4.1,
Scenario 3, N = 1000): 90 variants, clusters of 10, 20 and 40 at 0.4,
-0.4 and 0.8, ten 'junk' variants with ratios drawn from N(0, 1) and ten
null variants; beta_x ~ N(mu_j, 1 / (N maf (1 - maf))), mu_j ~ N(0, 1),
maf ~ U(0.05, 0.5), beta_y ~ N(theta_j beta_x, same variance).

``mr_clust_many.csv``: twelve groups of five variants at ratios -1.1,
-0.9, ..., 1.1 with small standard errors, so that the BIC keeps falling
past ten substantive clusters and mrclust's search has to go on.

    python tests/reference_parity/_fixtures/_generate_mr_clust_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
OUT = HERE / "mr_clust_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 60
    bx = rng.uniform(0.08, 0.3, n)
    bxse = rng.uniform(0.005, 0.01, n)
    byse = rng.uniform(0.004, 0.008, n)
    ratio = np.repeat([0.0, 0.5, -0.4], 20)
    by = ratio * bx + rng.normal(0.0, byse)
    pd.DataFrame({"bx": bx, "by": by, "bxse": bxse, "byse": byse}).to_csv(
        OUT, index=False, float_format="%.17g"
    )


def paper_scenario3() -> None:
    rng = np.random.default_rng(20261222)
    n_gwas = 1000
    theta = np.concatenate(
        [
            np.full(10, 0.4),
            np.full(20, -0.4),
            np.full(40, 0.8),
            rng.normal(0.0, 1.0, 10),  # junk
            np.zeros(10),  # null
        ]
    )
    j = theta.size
    maf = rng.uniform(0.05, 0.5, j)
    se = 1.0 / np.sqrt(n_gwas * maf * (1 - maf))
    mu = rng.normal(0.0, 1.0, j)
    bx = rng.normal(mu, se)
    by = rng.normal(theta * bx, se)
    pd.DataFrame({"bx": bx, "by": by, "bxse": se, "byse": se}).to_csv(
        HERE / "mr_clust_paper.csv", index=False, float_format="%.17g"
    )


def many_clusters() -> None:
    rng = np.random.default_rng(20261223)
    ratio = np.repeat(np.linspace(-1.1, 1.1, 12), 5)
    n = ratio.size
    bx = rng.uniform(0.2, 0.4, n)
    bxse = np.full(n, 0.01)
    byse = rng.uniform(0.002, 0.004, n)
    by = ratio * bx + rng.normal(0.0, byse)
    pd.DataFrame({"bx": bx, "by": by, "bxse": bxse, "byse": byse}).to_csv(
        HERE / "mr_clust_many.csv", index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
    paper_scenario3()
    many_clusters()
