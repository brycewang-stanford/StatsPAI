"""``sp.inla`` against R-INLA 25.10.19 on the same data, and against exact
numerical integration where the two programs differ."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
COLS = ["mean", "sd", "lower", "median", "upper"]


def _lattice(i):
    r, c = (i - 1) // 6, (i - 1) % 6
    pairs = ((i - 6, r > 0), (i + 6, r < 5), (i - 1, c > 0), (i + 1, c < 5))
    return [k for k, ok in pairs if ok]


JOBS = {
    "A": dict(
        effects={"g": {"model": "iid", "prior": ("pc", 1, 0.05)}},
        family="poisson",
        exposure="e",
    ),
    "B": dict(
        effects={"g": {"model": "rw2", "prior": ("gamma", 1, 0.01)}},
        family="binomial",
        trials="e",
    ),
    "C": dict(
        effects={"g": {"model": "ar1", "prior": ("pc", 1, 0.05)}},
        family_prior=("gamma", 1, 0.01),
    ),
    "D": dict(
        effects={
            "g": {
                "model": "besag",
                "graph": {i: _lattice(i) for i in range(1, 37)},
                "prior": ("gamma", 1, 0.05),
            },
            "h": {"model": "iid", "column": "g", "prior": ("gamma", 1, 0.05)},
        },
        family="poisson",
        exposure="e",
    ),
    "E": dict(
        effects={"g": {"model": "rw1", "scale": True, "prior": ("pc", 1, 0.05)}},
        family="nbinomial",
        family_prior=("gamma", 1, 0.1),
    ),
}


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "inla_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "inla_data.csv")


def _fit(data, name, **kw):
    d = data[data["model"] == name]
    return sp.inla("y ~ x", d, intercept_prior_var=1000.0, **JOBS[name], **kw)


# The two programs place their integration points and interpolate the
# marginals differently; gaps are stated in posterior standard deviations.
# R-INLA's sds are about 1% smaller; for model A the exact integral is done in
# test_poisson_groups_against_exact_integration and sides with ``sp.inla``.
@pytest.mark.parametrize(
    "name, mean_tol, sd_tol",
    [("A", 0.003, 0.015), ("B", 0.003, 0.015), ("D", 0.005, 0.02), ("E", 0.01, 0.03)],
)
def test_coefficients_match_r_inla_full_laplace(ref, data, name, mean_tol, sd_tol):
    f = _fit(data, name, strategy="laplace")
    r = np.array(ref[name]["laplace"]["fixed"])
    ours = f.table[COLS].to_numpy()
    assert np.abs((ours[:, 0] - r[:, 0]) / r[:, 1]).max() < mean_tol
    assert np.abs(ours[:, 1] / r[:, 1] - 1).max() < sd_tol


@pytest.mark.parametrize("name", ["A", "B", "D", "E"])
def test_random_effects_match_r_inla(ref, data, name):
    f = _fit(data, name)
    for e, r in zip(f.effects.values(), ref[name]["simplified.laplace"]["random"]):
        r = np.array(r)
        gap = np.abs((e[COLS].to_numpy() - r) / r[:, [1]]).max(axis=0)
        # simplified Laplace is itself an expansion, coded differently in the
        # two programs (largest gap 0.065 sd, model A)
        assert gap[0] < 0.08
        assert gap[3] < 0.08


def test_hyperparameters_match_r_inla(ref, data):
    # one variance parameter: both programs integrate it on a fine grid
    for name in ("A", "B"):
        f = _fit(data, name)
        r = np.array(ref[name]["simplified.laplace"]["hyper"])
        keep = [i for i in f.hyper.index if not i.startswith("sd")]
        assert np.abs(f.hyper.loc[keep, COLS].to_numpy() / r - 1).max() < 0.006


def test_marginal_likelihood_matches_r_inla_for_a_proper_prior(ref, data):
    # with an intrinsic effect the constants of the two programs differ, so
    # only the exchangeable model is comparable
    f = _fit(data, "A")
    assert f.log_marginal_likelihood == pytest.approx(
        ref["A"]["simplified.laplace"]["mlik"], abs=0.01
    )
    # on a finer grid, as R-INLA's here (dz = 0.3, diff.logdens = 11)
    f = _fit(data, "A", step=0.3, cutoff=15.0)
    assert f.log_marginal_likelihood == pytest.approx(
        ref["A"]["simplified.laplace"]["mlik"], abs=1e-5
    )


def test_ar1_gaussian_model_against_brute_force_integration(ref, data):
    """R-INLA's log marginal likelihood is 2.4 higher here and its sd of the
    state precision is 0.567. The model is gaussian, so the integral over the
    three parameters can be done exactly: it sides with ``sp.inla``."""
    d = data[data["model"] == "C"]
    y, t = d["y"].to_numpy(), d["g"].to_numpy() - 1
    X = np.column_stack([np.ones(len(d)), d["x"]])
    n, lam = len(y), -np.log(0.05)
    dist = np.abs(t[:, None] - t[None, :])
    base = 1000.0 * X @ X.T
    A = np.linspace(0.2, 3.2, 16)
    B = np.linspace(-2.5, 2.5, 18)
    C = np.linspace(-1.5, 6.5, 19)
    lp = np.empty((len(A), len(B), len(C)))
    b_mean, b_var = np.empty((*lp.shape, 2)), np.empty((*lp.shape, 2))
    for k, c in enumerate(C):
        rho = np.tanh(c / 2) ** dist
        for j, b in enumerate(B):
            # eigenvalues handle the noise variance only without the
            # coefficients' prior, so each cell gets its own factor
            S0 = np.exp(-b) * rho + base
            ev, U = np.linalg.eigh(S0)
            Uy, UX = U.T @ y, U.T @ X
            z = Uy**2
            for i, a in enumerate(A):
                v = ev + np.exp(-a)
                b_mean[i, j, k] = 1000.0 * (Uy / v) @ UX
                b_var[i, j, k] = 1000.0 - 1e6 * (UX**2 / v[:, None]).sum(axis=0)
                lp[i, j, k] = (
                    -0.5 * (z / v).sum()
                    - 0.5 * np.log(v).sum()
                    - 0.5 * n * np.log(2 * np.pi)
                    + np.log(0.01)
                    + a
                    - 0.01 * np.exp(a)
                    + np.log(lam / 2)
                    - b / 2
                    - lam * np.exp(-b / 2)
                    + stats.norm.logpdf(c, 0, 1 / np.sqrt(0.15))
                )
    m = lp.max()
    w = np.exp(lp - m)
    cell = (A[1] - A[0]) * (B[1] - B[0]) * (C[1] - C[0])
    exact = m + np.log(w.sum() * cell)
    w /= w.sum()
    f = _fit(data, "C")
    assert f.log_marginal_likelihood == pytest.approx(exact, abs=0.01)
    prec = w.sum(axis=(1, 2)), w.sum(axis=(0, 2)), w.sum(axis=(0, 1))
    own = f.hyper.loc[[i for i in f.hyper.index if not i.startswith("sd")], COLS]
    for p, g, row in zip(prec, (np.exp(A), np.exp(B), np.tanh(C / 2)), own.to_numpy()):
        mean = p @ g
        assert row[0] == pytest.approx(mean, rel=0.005)
        assert row[1] == pytest.approx(np.sqrt(p @ (g - mean) ** 2), rel=0.02)
    # the coefficients: R-INLA's sd of the constant is 4.4% too small
    mean = np.einsum("ijk,ijkl->l", w, b_mean)
    second = np.einsum("ijk,ijkl->l", w, b_var + b_mean**2)
    sd = np.sqrt(second - mean**2)
    r = np.array(ref["C"]["simplified.laplace"]["fixed"])
    assert r[0, 1] / sd[0] - 1 < -0.04
    assert np.abs(f.std_errors / sd - 1).max() < 0.01
    assert np.abs((f.params - mean) / sd).max() < 0.003
    # what is left is the edge of our grid
    wide = _fit(data, "C", step=0.75, cutoff=15.0)
    assert np.abs(wide.std_errors / sd - 1).max() < 0.003


def test_refined_grid_reaches_the_exact_integral():
    """Gaussian groups with two precisions: everything but their integral is
    closed form. The grid converges to it with the square of its step, so
    two steps extrapolate to the exact numbers; ``cutoff`` removes the edge."""
    rng = np.random.default_rng(4)
    g, x = np.repeat(np.arange(8), 4), rng.normal(size=32)
    y = 1 + 0.5 * x + 0.6 * rng.normal(size=8)[g] + 0.7 * rng.normal(size=32)
    y, x = y.round(6), x.round(6)
    X = np.column_stack([np.ones(32), x])
    A, B = np.linspace(-3, 5, 61), np.linspace(-6, 14, 121)
    lp, m, v = np.empty((61, 121)), np.empty((61, 121, 2)), np.empty((61, 121, 2))
    prior = stats.gamma(1, scale=1 / 0.05)
    for j, b in enumerate(B):
        ev, U = np.linalg.eigh((g[:, None] == g) * np.exp(-b))
        Uy, UX = U.T @ y, U.T @ X
        for i, a in enumerate(A):
            s = ev + np.exp(-a)
            P = UX.T @ (UX / s[:, None]) + np.eye(2) / 1000
            C = np.linalg.inv(P)
            r = UX.T @ (Uy / s)
            m[i, j], v[i, j] = C @ r, np.diag(C)
            lp[i, j] = (
                -0.5 * ((Uy**2 / s).sum() - r @ C @ r)
                - 0.5 * (np.log(s).sum() + np.linalg.slogdet(1000 * P)[1])
                - 16 * np.log(2 * np.pi)
                + prior.logpdf(np.exp(a))
                + a
                + prior.logpdf(np.exp(b))
                + b
            )
    w = np.exp(lp - lp.max())
    log_ml = lp.max() + np.log(w.sum() * (A[1] - A[0]) * (B[1] - B[0]))
    w /= w.sum()
    mean = np.einsum("ij,ijl->l", w, m)
    sd = np.sqrt(np.einsum("ij,ijl->l", w, v + m**2) - mean**2)
    exact = np.r_[
        log_ml, mean, sd, w.sum(axis=1) @ np.exp(A), w.sum(axis=0) @ np.exp(B)
    ]

    def take(step):
        f = sp.inla(
            "y ~ x",
            pd.DataFrame({"y": y, "x": x, "g": g}),
            effects={"g": {"model": "iid", "prior": ("gamma", 1, 0.05)}},
            family_prior=("gamma", 1, 0.05),
            intercept_prior_var=1000.0,
            step=step,
            cutoff=30.0,
        )
        h = f.hyper["mean"][[k for k in f.hyper.index if not k.startswith("sd")]]
        return np.r_[f.log_marginal_likelihood, f.params, f.std_errors, h]

    coarse, fine = take(0.4), take(0.2)
    assert np.abs(fine / exact - 1).max() < 1e-4
    best = (4 * fine - coarse) / 3
    np.testing.assert_allclose(best[:-1], exact[:-1], rtol=1e-6)
    # the long upper tail of the group precision
    assert best[-1] == pytest.approx(exact[-1], rel=2e-5)


def test_poisson_groups_against_exact_integration(ref, data):
    """Model A by Gauss-Hermite quadrature over each group effect and a grid
    over the two coefficients and the precision."""
    d = data[data["model"] == "A"]
    y, x, e = (d[c].to_numpy(dtype=float) for c in ("y", "x", "e"))
    g = d["g"].astype("category").cat.codes.to_numpy()
    Y, T = np.bincount(g, y), float(x @ y)
    const = float((y * np.log(e) - special.gammaln(y + 1)).sum())
    lam = -np.log(0.05)
    z, w = np.polynomial.hermite_e.hermegauss(40)
    lw = np.log(w / w.sum())
    b0 = np.linspace(-0.45, 1.05, 31)
    b1 = np.linspace(-0.09, 0.63, 21)
    lt = np.linspace(-1.5, 6.5, 30)
    lp = np.empty((31, 21, 30))
    for k, t in enumerate(lt):
        s = np.exp(-t / 2)
        eta = b0[:, None] + s * z
        lin = Y[:, None, None] * eta
        mu = np.exp(eta)
        for j, c in enumerate(b1):
            E = np.bincount(g, e * np.exp(c * x))
            ll = lin - E[:, None, None] * mu
            lp[:, j, k] = (
                special.logsumexp(ll + lw, axis=2).sum(axis=0)
                + T * c
                + const
                + np.log(lam / 2)
                - t / 2
                - lam * s
                - 0.5 * (b0**2 + c**2) / 1000
                - np.log(2 * np.pi * 1000)
            )
    m = lp.max()
    w3 = np.exp(lp - m)
    cell = (b0[1] - b0[0]) * (b1[1] - b1[0]) * (lt[1] - lt[0])
    exact = m + np.log(w3.sum() * cell)
    w3 /= w3.sum()
    f = _fit(data, "A", strategy="laplace")
    # the error left is that of the Laplace approximation itself
    assert f.log_marginal_likelihood == pytest.approx(exact, abs=0.06)
    for ax, grid, name in (((1, 2), b0, "Intercept"), ((0, 2), b1, "x")):
        p = w3.sum(axis=ax)
        mean = p @ grid
        sd = np.sqrt(p @ (grid - mean) ** 2)
        assert abs(f.params[name] - mean) < 0.003 * sd
        assert f.std_errors[name] == pytest.approx(sd, rel=0.004)
        # R-INLA's full Laplace sd is further from the exact one
        r = ref["A"]["laplace"]["fixed"][0 if name == "Intercept" else 1]
        assert abs(r[1] - sd) > abs(f.std_errors[name] - sd)
