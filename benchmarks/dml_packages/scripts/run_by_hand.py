"""Every score written out in NumPy from the same out-of-fold predictions. Shows which convention produces which package's number."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
def oof(df, x, target, mk, rows=None):
    X, t, p = df[x].to_numpy(), df[target].to_numpy(), np.zeros(len(df))
    for tr, te in splits(df):
        tr = tr if rows is None else tr[rows[tr]]
        m = mk().fit(X[tr], t[tr]); p[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.predict(X[te])
    return p
for case, (df, y, d, x) in CASES.items():
    Y, D, f, n = df[y].to_numpy(float), df[d].to_numpy(float), df["fold"].to_numpy(), len(df)
    u, v = Y - oof(df, x, y, LIN), D - oof(df, x, d, LIN)
    b = v @ u / (v @ v); se = np.sqrt(np.sum((v * (u - b * v)) ** 2)) / (v @ v)
    out(case, "plr_dml2_hc0", b, se)                                       # DoubleML (Python, R), StatsPAI, EconML with HC0
    out(case, "plr_dml2_n_over_n_minus_1", b, se * np.sqrt(n / (n - 1)))   # EconML default (HC1 with one coefficient)
    W = np.column_stack([v, np.ones(n)]); A = np.linalg.inv(W.T @ W); c = A @ W.T @ u; e = u - W @ c
    V = n / (n - 2) * A @ (W.T * e ** 2) @ W @ A
    out(case, "plr_intercept_hc1", c[0], np.sqrt(V[0, 0]))                 # Stata ddml, R ddml
    out(case, "plr_dml1", np.mean([v[f == k] @ u[f == k] / (v[f == k] @ v[f == k]) for k in range(5)]))   # R DoubleML with dml1
    g0, g1, mr = oof(df, x, y, LIN, D == 0), oof(df, x, y, LIN, D == 1), oof(df, x, d, LOGIT); m = np.clip(mr, 0.01, 0.99)
    psi = g1 - g0 + D * (Y - g1) / m - (1 - D) * (Y - g0) / (1 - m)
    out(case, "ate_divide_by_n", psi.mean(), psi.std() / np.sqrt(n)); out(case, "ate_divide_by_n_minus_1", psi.mean(), psi.std(ddof=1) / np.sqrt(n))
    out(case, "propensity_min_max", mr.min(), mr.max()); out(case, "propensity_clipped_rows", np.sum(mr != m))
    top = D * (Y - g0) - m * (1 - D) * (Y - g0) / (1 - m)
    test_p = np.array([D[f == k].mean() for k in f]); train_p = np.array([D[f != k].mean() for k in f])
    for name, p in (("full_sample", D.mean()), ("test_fold", test_p), ("training_folds", train_p)):
        a, w = top / p, D / p; t = a.sum() / w.sum()
        out(case, f"att_share_{name}", t, np.sqrt(np.mean((a - t * w) ** 2)) / w.mean() / np.sqrt(n))
        out(case, f"att_share_{name}_plain_mean", a.mean(), np.sqrt(np.mean((a - a.mean() * w) ** 2) / n))
