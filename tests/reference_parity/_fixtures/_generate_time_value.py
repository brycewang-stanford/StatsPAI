"""Reference values for the finance functions (sp.irr, sp.npv, sp.pmt ...).

numpy-financial 1.0.0:
    uv run --no-project --with numpy-financial==1.0.0 python \\
        _generate_time_value.py
Writes time_value_npf.json (synthetic cash flows and annuities).
"""

import json

import numpy as np
import numpy_financial as f

r = np.random.default_rng(0)
out = {"version": f.__version__, "irr": [], "mirr": [], "npv": [], "ann": []}
for i in range(40):
    n = int(r.integers(2, 25))
    v = np.round(r.normal(30, 20, n + 1), 2)
    v[0] = -round(float(r.uniform(50, 400)), 2)
    if i % 4 == 0:
        v[-1] = -abs(v[-1])
    x = float(f.irr(v))
    out["irr"].append([v.tolist(), None if np.isnan(x) else x])
    out["mirr"].append(float(f.mirr(v, 0.07, 0.11)))
    out["npv"].append(float(f.npv(0.06, v)))
for i in range(30):
    rate = round(float(r.uniform(0.0005, 0.1)), 6)
    n = int(r.integers(2, 200))
    pv = round(float(r.uniform(100, 9000)), 2)
    fv = round(float(r.uniform(-500, 500)), 2)
    w = int(i % 2)
    per = int(r.integers(1, n + 1))
    p = float(f.pmt(rate, n, pv, fv, w))
    out["ann"].append(
        dict(
            rate=rate,
            n=n,
            pv=pv,
            fv=fv,
            when=w,
            per=per,
            pmt=p,
            fv_=float(f.fv(rate, n, p * 0.9, pv, w)),
            pv_=float(f.pv(rate, n, p, fv, w)),
            nper=float(f.nper(rate, p, pv, fv, w)),
            rate_=float(f.rate(n, p, pv, fv, w, tol=1e-12)),
            ipmt=float(f.ipmt(rate, per, n, pv, fv, w)),
            ppmt=float(f.ppmt(rate, per, n, pv, fv, w)),
        )
    )
json.dump(out, open("time_value_npf.json", "w"))
