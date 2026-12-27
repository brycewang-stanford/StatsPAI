"""Judge every classic-SC result with one evaluator, from donor weights and the CSV alone. Usage: collect_sc.py <data> <out>
  rmspe      pre-period RMSPE of the donor weights, all pre-treatment years (the outer objective, as a root)
  att        mean post-period gap of the donor weights
  slack      with the V the package reports: weighted predictor distance of its W over the smallest possible one, minus 1.
             Zero means W solves the inner problem for that V. Large means the reported pair (V, W) is not a solution."""
import glob, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import cvxpy as cp
O = sys.argv[2]

def inner(X0, X1, v):
    w = cp.Variable(X0.shape[1], nonneg=True)
    r = cp.multiply(np.sqrt(v), X1 - X0 @ w)
    cp.Problem(cp.Minimize(cp.norm(r, 2)), [cp.sum(w) == 1]).solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    x = np.clip(w.value, 0, None); x /= x.sum()
    return x

rows = {}
for f in ["r_synth", "statspai", "diffdiff", "mlsynth", "pysyncon", "scm", "other_sc", "causalpy", "sparsesc"]:
    p = os.path.join(O, f + ".txt")
    for l in (open(p, encoding="utf-8") if os.path.exists(p) else []):
        if l.startswith("JSON "):
            d = json.loads(l[5:]); rows.setdefault(d["spec"], []).append(d)
for name, s in SPECS.items():
    df = load(s); Y = wide(df, s); pre = R(s["first"], s["t0"] - 1); post = R(s["t0"], int(Y.index.max())); don = [u for u in Y if u != s["treated"]]
    print(f"\n### {name}\n\n| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |\n|---|---|---|---|---|---|")
    X = predictors(df, s) if s["pred"] else None
    for d in rows.get(name, []):
        lab = f"{d['package']}, {d['call']}"
        if "error" in d or "not_offered" in d:
            print(f"| {lab} | {d.get('error') or d['not_offered']} | | | | |"); continue
        w = np.array([d["w"].get(u, 0.0) for u in don]); g = Y[s["treated"]] - Y[don] @ w
        slack = ""
        if X is not None and d.get("v") and len(d["v"]) == len(X):
            v = np.array(d["v"], float); v = v / v.sum(); Z = X.div(X.std(axis=1), axis=0); X0, X1 = Z[don].to_numpy(), Z[s["treated"]].to_numpy()
            dist = lambda q: float(np.sum(v * (X1 - X0 @ q) ** 2)); a, b = dist(w), dist(inner(X0, X1, v))
            slack = f"{max(a / b - 1, 0):.1e}" if b > 1e-14 else f"distance {a:.1e}, smallest {b:.1e}"
        top = sorted(((x, u) for u, x in zip(don, w) if x >= 0.01), reverse=True)
        print(f"| {lab} | {g.loc[post].mean():.5f} | {d['att']:.5f} | {np.sqrt((g.loc[pre] ** 2).mean()):.6f} | {slack} | " + ", ".join(f"{u} {x:.3f}" for x, u in top[:8]) + (" ..." if len(top) > 8 else "") + " |")
    if X is not None:                                 # V as each package reports it, rescaled to sum to one
        print("\nV, rescaled to sum to one\n\n| Package, call | " + " | ".join(X.index) + " |\n|---|" + "---|" * len(X))
        for d in rows.get(name, []):
            if d.get("v") and len(d["v"]) == len(X):
                v = np.array(d["v"], float); print(f"| {d['package']}, {d['call']} | " + " | ".join(f"{x:.2g}" for x in v / v.sum()) + " |")
