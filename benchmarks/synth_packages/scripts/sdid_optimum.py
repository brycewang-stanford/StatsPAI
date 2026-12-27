"""The SDID estimate with both weight problems solved to high accuracy (Clarabel, 1e-12), on the Proposition 99 panel.
Regularisation as in the paper: zeta_omega = (N1 T1)^(1/4) sigma, zeta_lambda = 1e-6 sigma, sigma = sd of the first
differences of the control outcomes before treatment. Usage: sdid_optimum.py <data>"""
import os, sys
import cvxpy as cp, numpy as np, pandas as pd
d = pd.read_csv(os.path.join(sys.argv[1], "smoking.csv")); Y = d.pivot(index="state", columns="year", values="cigsale")
C = Y.drop("California").to_numpy(); t = Y.loc["California"].to_numpy(); T0 = 19; N0, T = C.shape; T1 = T - T0
sigma = np.diff(C[:, :T0], axis=1).std(ddof=1)

def weights(A, b, zeta):
    """min |a0 + A w - b|^2 + zeta^2 n |w|^2 on the simplex"""
    w, a0, n = cp.Variable(A.shape[1], nonneg=True), cp.Variable(), A.shape[0]
    p = cp.Problem(cp.Minimize(cp.sum_squares(a0 + A @ w - b) + zeta ** 2 * n * cp.sum_squares(w)), [cp.sum(w) == 1])
    p.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()

def objective(A, b, zeta, w):
    r = A @ w - b; r = r - r.mean(); return (r @ r) / A.shape[0] + zeta ** 2 * (w @ w)

def tau(om, la):
    g = t - om @ C; return g[T0:].mean() - la @ g[:T0]

zo, zl = (1 * T1) ** 0.25 * sigma, 1e-6 * sigma
Ao, bo = C[:, :T0].T, t[:T0]; Al, bl = C[:, :T0], C[:, T0:].mean(axis=1)
om, la = weights(Ao, bo, zo), weights(Al, bl, zl)
print("exact weights: SDID", f"{tau(om, la):.6f}", "| unit objective", f"{objective(Ao, bo, zo, om):.9f}", "| time objective", f"{objective(Al, bl, zl, la):.9f}")
from synthdid import synthdid_estimate                                    # the Python port that equals R to 1e-9 here
e = synthdid_estimate(np.vstack([C, t]), N0, T0); w = e.weights; o2, l2 = np.asarray(w.omega).ravel(), np.asarray(w.lambda_).ravel()
print("R algorithm : SDID", f"{tau(o2, l2):.6f}", "| unit objective", f"{objective(Ao, bo, zo, o2):.9f}", "| time objective", f"{objective(Al, bl, zl, l2):.9f}")
from causaltensor.cauest.SDID import SDIDPanelSolver
Yc = np.vstack([C, t]); Z = np.zeros_like(Yc); Z[-1, T0:] = 1; r = SDIDPanelSolver(Yc, Z).fit()
o3, l3 = np.asarray(r.unit_weights).ravel()[:N0], np.asarray(r.time_weights).ravel()[:T0]
print("causaltensor: SDID", f"{float(r.tau):.6f}", "from its weights", f"{tau(o3, l3):.6f}", "| unit objective", f"{objective(Ao, bo, zo, o3):.9f}", "| time objective", f"{objective(Al, bl, zl, l3):.9f}")

# With one treated unit there are 38 possible placebos. sd over all of them, and what happens if the placebo state is
# left in its own donor pool.
def fit(Cx, tx):
    return tau(weights(Cx[:, :T0].T, tx[:T0], T1 ** 0.25 * np.diff(Cx[:, :T0], axis=1).std(ddof=1)),
               weights(Cx[:, :T0], Cx[:, T0:].mean(axis=1), 1e-6 * np.diff(Cx[:, :T0], axis=1).std(ddof=1)), Cx, tx)

def tau(om, la, Cx=C, tx=t):
    g = tx - om @ Cx; return g[T0:].mean() - la @ g[:T0]

out = np.array([fit(np.delete(C, i, 0), C[i]) for i in range(N0)]); inn = np.array([fit(C, C[i]) for i in range(N0)])
print(f"all 38 placebos, placebo state removed from the donors: sd {out.std():.4f} (n), {out.std(ddof=1):.4f} (n-1)")
print(f"all 38 placebos, placebo state left among the donors  : sd {inn.std():.4f} (n), {inn.std(ddof=1):.4f} (n-1)")
