"""Data for the deterministic comparisons of the 2026-12-20 parity round
(package bayes2): sp.dirichlet_mle, sp.dirichlet_multinomial, sp.abc
(rejection and local linear adjustment) and sp.loo_predict.

Run once; the CSV files are committed and read as the same bytes by
``_generate_bayes2_closed_R.R`` and by the test.

    python _generate_bayes2_closed_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FMT = "%.17g"


def main():
    rng = np.random.default_rng(20261220)

    # ---- compositions (4 shares) with case weights -----------------------
    x = rng.dirichlet([1.5, 4.0, 0.8, 2.7], size=60)
    comp = pd.DataFrame(x, columns=["s1", "s2", "s3", "s4"])
    comp["w"] = rng.integers(1, 6, size=60).astype(float)
    comp.to_csv(HERE / "bayes2_dirichlet_comp.csv", index=False, float_format=FMT)

    # ---- a table of prior draws and simulated summaries for ABC ----------
    # model: y_1..y_30 ~ N(mu, sigma^2); summaries: mean, log sd, median.
    n_sim = 4000
    mu = rng.normal(0.0, 3.0, size=n_sim)
    sigma = rng.uniform(0.2, 4.0, size=n_sim)
    y = mu[:, None] + sigma[:, None] * rng.normal(size=(n_sim, 30))
    sims = pd.DataFrame(
        {
            "mu": mu,
            "sigma": sigma,
            "s_mean": y.mean(axis=1),
            "s_logsd": np.log(y.std(axis=1, ddof=1)),
            "s_median": np.median(y, axis=1),
        }
    )
    sims.to_csv(HERE / "bayes2_abc_sims.csv", index=False, float_format=FMT)

    # ---- posterior draws of a normal regression: pointwise log likelihood
    # and fitted means, 600 draws by 30 observations (one outlier) ---------
    n, S = 30, 600
    xr = rng.normal(size=n)
    yr = 0.5 + 1.2 * xr + 0.7 * rng.normal(size=n)
    yr[4] += 4.0
    X = np.column_stack([np.ones(n), xr])
    bhat = np.linalg.solve(X.T @ X, X.T @ yr)
    rss = float(((yr - X @ bhat) ** 2).sum())
    s2 = rss / rng.chisquare(n - 2, size=S)
    L = np.linalg.cholesky(np.linalg.inv(X.T @ X))
    b = bhat + np.sqrt(s2)[:, None] * (rng.normal(size=(S, 2)) @ L.T)
    mean = b @ X.T
    ll = -0.5 * np.log(2 * np.pi * s2)[:, None] - 0.5 * (yr - mean) ** 2 / s2[:, None]
    cols = [f"o{i + 1}" for i in range(n)]
    pd.DataFrame(ll, columns=cols).to_csv(
        HERE / "bayes2_loo_loglik.csv", index=False, float_format=FMT
    )
    pd.DataFrame(mean, columns=cols).to_csv(
        HERE / "bayes2_loo_pred.csv", index=False, float_format=FMT
    )


if __name__ == "__main__":
    main()
