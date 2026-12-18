import json, os, re, sys
D = sys.argv[1]; O = os.path.join(D, "out")
rows, extras = [], {}
for p in ["statspai", "diffdiff", "csdid", "differences", "moderndid", "diffstream", "pyfixest"]:
    line = [l for l in open(os.path.join(O, p + ".log"), encoding="utf-8") if l.startswith("JSON ")][-1]
    d = json.loads(line[5:]); extras[d["package"]] = d.get("extra")
    rows.append(d)
ref = {}
for l in open(os.path.join(O, "r_did.txt"), encoding="utf-8"):
    m = re.match(r"RESULT (\w+) att=(\S+) se=(\S+) median_s=(\S+)", l)
    if m: ref[m[1]] = (float(m[2]), float(m[3]), float(m[4]))
print("| Package | Version | castle ATT | castle SE | mpdta ATT | mpdta SE | max abs diff vs R did (ATT, SE) | castle cold (ms) | castle median of 3 (ms) |")
print("|---|---|---|---|---|---|---|---|---|")
print(f"| R did (reference) | 2.5.1 | {ref['castle'][0]:.4f} | {ref['castle'][1]:.4f} | {ref['mpdta'][0]:.4f} | {ref['mpdta'][1]:.4f} | 0 | n/a | {ref['castle'][2]*1000:.1f} |")
for d in rows:
    r = d["results"]; c, m = r["castle"], r["mpdta"]
    if "error" in c:
        print(f"| {d['package']} | {d['version']} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"); continue
    diff = max(abs(r[k][a] - ref[k][i]) for k in ("castle", "mpdta") for i, a in ((0, "att"), (1, "se")))
    print(f"| {d['package']} | {d['version']} | {c['att']:.4f} | {c['se']:.4f} | {m['att']:.4f} | {m['se']:.4f} | {diff:.1e} | {c['cold_s']*1000:.1f} | {c['median_s']*1000:.1f} |")
print()
print("Raw extras:")
print(json.dumps(extras, indent=1, default=str)[:6000])
