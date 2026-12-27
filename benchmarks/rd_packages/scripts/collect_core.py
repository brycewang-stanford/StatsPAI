"""Largest relative gap of each package against R rdrobust, by specification. Usage: collect_core.py <out dir>"""
import glob, json, os, re, sys
O = sys.argv[1]
KEYS = ["h", "b", "conv", "se_conv", "rob", "se_rob", "ci"]

def rfile(name):
    ref = {}
    for l in open(os.path.join(O, name), encoding="utf-8"):
        if l.startswith("RESULT"):
            _, spec, rest = l.split(None, 2)
            kv = dict(re.findall(r"(\w+)=(\S+)", rest)); ref[spec] = {k: [float(a) for a in kv[k].split(",")] for k in KEYS}
    return ref

new, old = rfile("r_new.txt"), rfile("r_400.txt")
rows = {}
for f in ["rdrobust", "statspai", "diffdiff", "rdrobust_rust", "stataflow"]:
    for l in open(os.path.join(O, f + ".txt"), encoding="utf-8"):
        if l.startswith("JSON "):
            d = json.loads(l[5:]); rows.setdefault(d["package"], {})[d["spec"]] = d
lst = lambda v: v if isinstance(v, list) else [v]
def gap(d, r, keys):
    return max(abs(a - b) / abs(b) for k in keys for a, b in zip(lst(d[k]), r[k]))
pkgs = list(rows)
for title, ref in (("R rdrobust 4.1.4", new), ("R rdrobust 4.0.0", old)):
    for lab, keys in (("bandwidths h and b", ["h", "b"]), ("estimates, SEs and robust CI", KEYS[2:])):
        print(f"\nLargest relative gap to {title}: {lab}\n")
        print("| Specification | " + " | ".join(pkgs) + " |"); print("|---" * (len(pkgs) + 1) + "|")
        for s in ref:
            print(f"| {s} | " + " | ".join(
                "not offered" if "not_offered" in rows[p][s] else "error" if "error" in rows[p][s]
                else f"{gap(rows[p][s], ref[s], keys):.1e}" for p in pkgs) + " |")
print("\nValues (h, b, conventional (SE), robust bias-corrected (SE), robust 95% CI)\n")
print("| Specification | Source | h | b | conventional (SE) | bias-corrected (robust SE) | robust 95% CI |"); print("|---|---|---|---|---|---|---|")
fmt = lambda s, n, r: print(f"| {s} | {n} | {r['h'][0]:.4f} | {r['b'][0]:.4f} | {lst(r['conv'])[0]:.5f} ({lst(r['se_conv'])[0]:.5f}) | {lst(r['rob'])[0]:.5f} ({lst(r['se_rob'])[0]:.5f}) | [{r['ci'][0]:.5f}, {r['ci'][1]:.5f}] |")
for s in new:
    fmt(s, "R 4.1.4", new[s]); fmt(s, "R 4.0.0", old[s])
    for p in pkgs:
        if "conv" in rows[p][s]: fmt(s, p, rows[p][s])
print("\nNot offered or stopped\n")
for p in pkgs:
    for s, d in rows[p].items():
        if "not_offered" in d or "error" in d: print(f"- {p}, {s}. {d.get('not_offered') or d['error']}")
print("\nDensity test on Senate x (n = 1,390)\n")
for f in sorted(glob.glob(os.path.join(O, "*"))):
    if f.endswith(".txt"):
        for l in open(f, encoding="utf-8"):
            if l.startswith("DENSITY"): print("-", os.path.basename(f), l.strip()[8:])
