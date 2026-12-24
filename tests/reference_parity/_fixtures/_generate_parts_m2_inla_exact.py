"""Posterior moments of models A, B, D and E of ``_generate_inla.R`` without
any Laplace approximation, as a referee between R-INLA and ``sp.inla``.

Run in this folder: ``python _generate_parts_m2_inla_exact.py`` (some minutes).

For each point of an evenly spaced grid over the log precisions (and the log
size of the negative binomial) the latent field is integrated by importance
sampling: 2^LOG_N scrambled Sobol points through a multivariate Student t
centred at the mode, weighted by the exact joint density. The weights also
give p(y | theta). Only numpy and scipy are used; the four scramblings give
the Monte Carlo error stored next to each number.
"""

import json

import numpy as np
import pandas as pd
from scipy import special
from scipy.linalg import cholesky, null_space, solve_triangular
from scipy.stats import qmc

LOG_N, SEEDS, NU, DROP = 15, (1, 2, 3, 4), 30.0, 15.0


def walk(m, order):
    d = np.diff(np.eye(m), n=order, axis=0)
    return d.T @ d


def lattice(k=6):
    path = walk(k, 1)
    return np.kron(path, np.eye(k)) + np.kron(np.eye(k), path)


def pc(t, u, a):  # P(sd > u) = a, on the log precision
    lam = -np.log(a) / u
    return np.log(lam / 2) - t / 2 - lam * np.exp(-t / 2)


def gamma(t, a, b):  # a Gamma(a, b) prior, on the log scale
    return a * np.log(b) - special.gammaln(a) + a * t - b * np.exp(t)


rw1 = walk(20, 1)
rw1 *= np.exp(np.log(np.diag(np.linalg.pinv(rw1))).mean())  # scale.model
MODELS = {
    # structure matrices, their ranks, which have a zero sum, prior, grid
    "A": ([np.eye(15)], [15], [], lambda t: pc(t[0], 1, 0.05), [(-2, 16, 0.25)]),
    "B": ([walk(30, 2)], [28], [0], lambda t: gamma(t[0], 1, 0.01), [(-1, 9, 0.25)]),
    "D": (
        [lattice(), np.eye(36)],
        [35, 36],
        [0],
        lambda t: gamma(t[0], 1, 0.05) + gamma(t[1], 1, 0.05),
        [(-3, 7, 0.4), (-3, 7, 0.4)],
    ),
    "E": (
        [rw1],
        [19],
        [0],
        lambda t: gamma(t[0], 1, 0.1) + pc(t[1], 1, 0.05),
        [(-1.5, 6.5, 0.35), (-2.5, 20, 0.45)],
    ),
}


class Model:
    def __init__(self, name, d):
        self.name, (self.R, self.rank, zero, self.prior, grid) = name, MODELS[name]
        self.y, self.e = d["y"].to_numpy(float), d["e"].to_numpy(float)
        Z = np.eye(d["g"].max())[d["g"].to_numpy() - 1]
        self.A = np.column_stack([np.ones(len(d)), d["x"], *[Z] * len(self.R)])
        self.p = p = self.A.shape[1]
        at = 2 + np.r_[0, np.cumsum([len(r) for r in self.R])]
        self.cols = [slice(a, b) for a, b in zip(at[:-1], at[1:])]
        C = np.zeros((len(zero), p))
        for i, k in enumerate(zero):
            C[i, self.cols[k]] = 1.0
        self.B = null_space(C) if zero else np.eye(p)  # x = B z
        self.AB = self.A @ self.B
        axes = [np.arange(*g) for g in grid]
        self.cell = np.prod([a[1] - a[0] for a in axes])
        self.points = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        self.points = self.points.reshape(-1, len(axes))

    def loglik(self, eta, t):
        y, e = self.y, self.e
        if self.name in "AD":
            f = y * (eta + np.log(e)) - e * np.exp(eta) - special.gammaln(y + 1)
        elif self.name == "B":
            f = y * eta - e * np.logaddexp(0, eta) - np.log(e + 1)
            f = f - special.betaln(y + 1, e - y + 1)
        else:
            n = np.exp(t[0])
            f = y * eta + n * t[0] - (y + n) * np.logaddexp(t[0], eta)
            f = f + special.gammaln(y + n) - special.gammaln(n)
            f = f - special.gammaln(y + 1)
        return f.sum(axis=-1)

    def slopes(self, eta, t):
        """First, minus second and third derivative of the log likelihood."""
        y, e = self.y, self.e
        if self.name in "AD":
            mu = e * np.exp(eta)
            return y - mu, mu, -mu
        q = special.expit(eta - t[0]) if self.name == "E" else special.expit(eta)
        a = y + np.exp(t[0]) if self.name == "E" else e
        v = a * q * (1 - q)
        return y - a * q, v, -v * (1 - 2 * q)

    def integrate(self, t, z, chi):
        """log p(y, theta), E(x | theta, y), E(x^2 | theta, y), efficiency."""
        tau = np.exp(t[1:] if self.name == "E" else t)
        Q = np.zeros((self.p, self.p))
        Q[0, 0] = Q[1, 1] = 1e-3
        const = np.log(1e-3) - np.log(2 * np.pi)
        for s, r, c, k in zip(self.cols, self.R, tau, self.rank):
            Q[s, s] = c * r
            ev = np.linalg.eigvalsh(r)[len(r) - k :]
            const += 0.5 * (k * np.log(c) + np.log(ev).sum() - k * np.log(2 * np.pi))
        Q = self.B.T @ Q @ self.B
        m = np.zeros(len(Q))
        m[:] = self.B.T @ np.r_[np.log(self.y.mean() + 0.1), np.zeros(self.p - 1)]
        if self.name in "BD":
            m[:] = 0.0
        val = -np.inf
        for _ in range(200):
            g, w, d3 = self.slopes(self.AB @ m, t)
            H = Q + self.AB.T @ (w[:, None] * self.AB)
            step = np.linalg.solve(H, self.AB.T @ g - Q @ m)
            s = 1.0
            while True:
                new = m + s * step
                f = self.loglik(self.AB @ new, t) - 0.5 * new @ Q @ new
                if f >= val - 1e-9 or s < 1e-6:
                    break
                s /= 2
            m, val = new, f
            if np.abs(step).max() < 1e-9:
                break
        L = cholesky(H, lower=True)
        half = solve_triangular(L, self.AB.T, lower=True)
        skew = half @ (d3 * (half**2).sum(axis=0))
        centre = m + 0.5 * solve_triangular(L.T, skew)
        n = len(m)
        x = solve_triangular(L.T, z[:, :n].T).T * np.sqrt(NU / chi)[:, None] + centre
        quad = ((z[:, :n] ** 2).sum(axis=1)) / chi
        logq = special.gammaln((NU + n) / 2) - special.gammaln(NU / 2)
        logq += np.log(np.diag(L)).sum() - 0.5 * n * np.log(NU * np.pi)
        logq = logq - 0.5 * (NU + n) * np.log1p(quad)
        lw = self.loglik(x @ self.AB.T, t) - 0.5 * ((x @ Q) * x).sum(axis=1) - logq
        top = lw.max()
        w = np.exp(lw - top)
        lz = top + np.log(w.mean()) + const + self.prior(t)
        ess = w.sum() ** 2 / (w @ w) / len(w)
        w /= w.sum()
        field = x @ self.B.T
        return lz, w @ field, w @ field**2, ess


def main():
    data = pd.read_csv("inla_data.csv")
    out = {"log2_draws": LOG_N, "scramblings": len(SEEDS)}
    for name in MODELS:
        mod, runs, worst = Model(name, data[data["model"] == name]), [], 1.0
        keep = mod.points
        for seed in SEEDS:
            u = qmc.Sobol(mod.p + 1, seed=seed).random_base2(LOG_N)
            u = np.clip(u, 1e-15, 1 - 1e-15)
            z, chi = special.ndtri(u[:, 1:]), 2 * special.gammaincinv(NU / 2, u[:, 0])
            if seed == SEEDS[0]:  # leave out points with no mass
                rough = np.array([mod.integrate(t, z[:256], chi[:256])[0] for t in keep])
                keep = keep[rough > rough.max() - DROP]
            got = [mod.integrate(t, z, chi) for t in keep]
            lz = np.array([g[0] for g in got])
            worst = min(worst, min(g[3] for g in got))
            log_ml = special.logsumexp(lz)
            w = np.exp(lz - log_ml)
            mean = w @ np.array([g[1] for g in got])
            sd = np.sqrt(w @ np.array([g[2] for g in got]) - mean**2)
            runs.append(np.r_[mean, sd, log_ml + np.log(mod.cell)])
        runs = np.array(runs)
        est, err, p = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(len(SEEDS)), mod.p
        out[name] = {
            "mean": est[:p].tolist(),
            "sd": est[p:-1].tolist(),
            "log_ml": est[-1],
            "mc_mean": float((err[:p] / est[p:-1]).max()),  # in posterior sds
            "mc_sd": float((err[p:-1] / est[p:-1]).max()),
            "mc_log_ml": err[-1],
            "smallest_efficiency": worst,
            "grid_points": len(keep),
        }
        print(name, {k: v for k, v in out[name].items() if k not in ("mean", "sd")})
    with open("parts_m2_inla_exact.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=0)


if __name__ == "__main__":
    main()
