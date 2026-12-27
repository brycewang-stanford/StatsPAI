"""First and last release, licence and Python requirement from PyPI. Usage: release_facts.py > out/pypi.txt"""
import datetime, json, urllib.request
NAMES = ["doubleml", "econml", "causalml", "dowhy", "statspai", "causalis", "paneldml", "moderndid", "doubleml-pipeline",
         "xcausal", "dynamicDML", "calibrated-dml", "insurance-causal", "logistic-dml", "double-debias", "ddml", "pyfixest"]
print("Fetched from pypi.org on", datetime.date.today())
print("name | version | first release | last release | licence | Python | summary")
for n in NAMES:
    try: j = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{n}/json", timeout=30))
    except Exception as e: print(n, "|", type(e).__name__); continue
    i = j["info"]; r = sorted(f[0]["upload_time"][:10] for f in j["releases"].values() if f)
    lic = i.get("license_expression") or next((c.split(" :: ")[-1] for c in i["classifiers"] if c.startswith("License ::")), "") or (i.get("license") or "not stated").splitlines()[0][:40]
    print(" | ".join(str(v) for v in (n, i["version"], r[0], r[-1], lic, i["requires_python"], (i["summary"] or "")[:100])))
