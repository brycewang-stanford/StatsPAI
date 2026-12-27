import json,urllib.request as u,time
names=["statspai","pyfixest","fereg","hdfe-stream","fasthdfe","linearmodels","statsmodels","pyhdfe","duckreg","pyreghdfe"]
print("# PyPI metadata,", time.strftime("%Y-%m-%d"))
for n in names:
    d=json.load(u.urlopen(f"https://pypi.org/pypi/{n}/json")); i=d["info"]
    lic=i.get("license_expression") or (i.get("license") or "").split("\n")[0][:40]
    first=min(f["upload_time"][:10] for r in d["releases"].values() for f in r)
    last=max(f["upload_time"][:10] for r in d["releases"].values() for f in r)
    print(f"{n}|{i['version']}|latest upload {last}|first {first}|{len(d['releases'])} releases|{lic}|python {i['requires_python']}|{i['summary'][:100]}")
