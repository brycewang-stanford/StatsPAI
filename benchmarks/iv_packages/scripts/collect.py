"""Read out/*.txt, print each number next to its R reference and the largest relative gap per package."""
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
def read(name):
    d = {}
    for line in (out / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"RESULT (\S+) (\S+) (\S+)\s*$", line)
        if m:
            d[m[1], m[2]] = float(m[3])
    return d
R = read("r")
pk = {"StatsPAI": "statspai", "linearmodels": "linearmodels", "pyfixest": "pyfixest", "hdfe-stream": "hdfe_stream", "statsmodels": "statsmodels",
      "ivmodels": "ivmodels", "spreg": "spreg", "crabbymetrics": "crabbymetrics"}
P = {k: read(v) for k, v in pk.items()}
for c in ("just", "over"):
    P["ivmodels"][c, "se_iid"] = P["ivmodels"].get((c, "se_iid_from_wald")); P["ivmodels"][c, "liml_se_iid"] = P["ivmodels"].get((c, "liml_se_iid_from_wald"))
ref = [("just", "b"), ("just", "se_iid"), ("just", "se_hc1"), ("just", "F_iid"), ("just", "F_hc1"), ("just", "Feff"), ("just", "wu"),
       ("over", "b"), ("over", "se_iid"), ("over", "se_hc0"), ("over", "se_hc1"), ("over", "liml_b"), ("over", "liml_se_iid"), ("over", "F_iid"), ("over", "F_hc1"),
       ("over", "Feff"), ("over", "wu"), ("over", "sargan"), ("over", "ar_ci.1"), ("over", "ar_ci.2"),
       ("adh_w", "b"), ("adh_w", "se_cl"), ("adh_w", "F_cl"), ("adh_w", "Feff"), ("adh_u", "b"), ("adh_u", "se_cl"), ("adh_u", "F_cl"), ("adh_u", "Feff")]
alias = {"F_hc1": "ivwald_hc1_fixest", "Feff": "Feff_ivDiag"}
def rv(c, k):
    if c.startswith("adh") and k == "Feff": return R[c, "Feff_cl_ivDiag"]
    return R[c, k] if (c, k) in R else R[c, alias[k]]
print("| case | quantity | R | " + " | ".join(P) + " |"); print("|---" * (len(P) + 3) + "|")
gap = {p: {} for p in P}
for c, k in ref:
    r, cells = rv(c, k), []
    for p in P:
        v = P[p].get((c, k))
        cells.append("" if v is None else f"{v:.6g}")
        if v is not None: gap[p][c, k] = abs(v / r - 1)
    print(f"| {c} | {k} | {r:.6g} | " + " | ".join(cells) + " |")
print("\nLargest relative gap to R, and every cell with a gap above 1e-6:\n")
for p in P:
    ok = {k: g for k, g in gap[p].items() if g <= 1e-6}; bad = {k: g for k, g in gap[p].items() if g > 1e-6}
    print(f"- {p}: {len(ok)} of {len(gap[p])} cells within 1e-6 (largest {max(ok.values()):.1e})" + "".join(f"; {c} {k} off by {g:.1%}" for (c, k), g in bad.items()))
S = read("statspai")
print("\nHansen J (robust), no R reference in this run; Stata 18 `ivregress gmm, wmatrix(robust)` + `estat overid` gives 2.65321124 in the repository")
for p in ("StatsPAI", "linearmodels", "hdfe-stream"): print(f"- {p}: {P[p]['over', 'hansenJ']:.8f}")
