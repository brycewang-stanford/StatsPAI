"""First release, latest release and licence of each package, from the PyPI and GitHub public APIs."""
import datetime, json, re, urllib.request
get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=30))
print("fetched", datetime.date.today())
for n in ["StatsPAI", "pysyncon", "scpi_pkg", "mlsynth", "diff-diff", "CausalPy", "SyntheticControlMethods", "augsynth-py", "synthdid", "synthdid-py",
          "azcausal", "sdid", "causaltensor", "synthetic-control", "syncontrol", "treebased-synthetic-controls", "geolift"]:
    d = get(f"https://pypi.org/pypi/{n}/json"); i = d["info"]
    r = sorted((min(f["upload_time"] for f in v)[:10], k) for k, v in d["releases"].items() if v)
    pre = [x for x in r if re.search(r"[a-z]", x[1])]; r = [x for x in r if x not in pre] or r
    lic = i.get("license_expression") or " / ".join(c.split("::")[-1].strip() for c in i["classifiers"] if c.startswith("License")) or (i.get("license") or "none stated")[:40]
    print(f"PyPI   {i['name']} | first {r[0][1]} on {r[0][0]} | latest {r[-1][1]} on {r[-1][0]} | {len(r)} releases | licence {lic}{' | newer pre-release ' + pre[-1][1] + ' on ' + pre[-1][0] if pre and pre[-1][0] > r[-1][0] else ''}".replace("\n", " "))
for n in ["microsoft/SparseSC", "MasaAsami/pysynthdid", "OscarEngelbrektson/SyntheticControlMethods", "jgreathouse9/mlsynth", "d2cml-ai/synthdid.py"]:
    d = get(f"https://api.github.com/repos/{n}")
    print(f"GitHub {n} | created {d['created_at'][:10]} | last push {d['pushed_at'][:10]} | licence {(d['license'] or {}).get('spdx_id')} | archived {d['archived']}")
