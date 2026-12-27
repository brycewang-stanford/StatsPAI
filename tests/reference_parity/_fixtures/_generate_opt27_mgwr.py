"""Reference numbers for test_opt27_mgwr_parity.py from PySAL ``mgwr`` 2.2.1.

``mgwr`` is the authors' program for multiscale GWR (R's GWmodel stops the
back-fitting on another rule).  It is not a dependency of StatsPAI: run this
with an interpreter that has it.  Data and scaling as in
``_generate_r2_spatial_mgwr.py``, with two regressors to keep the runs short.
Writes ``opt27_mgwr.json`` next to this file.
"""

import json
import pathlib
import sys
import warnings

import mgwr
import numpy as np
import pandas as pd
from mgwr.gwr import MGWR
from mgwr.sel_bw import Sel_BW

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent

d = pd.read_csv(HERE / "r2_spatial_georgia.csv")
coords = d[["X", "Y"]].to_numpy(float)
y = d[["PctBach"]].to_numpy(float)
X = d[["PctFB", "PctBlack"]].to_numpy(float)
y = (y - y.mean()) / y.std()
X = (X - X.mean(axis=0)) / X.std(axis=0)

FIXED = {"kernel": "gaussian", "fixed": True}
ADAPT = {"kernel": "bisquare", "fixed": False}
CONFIGS = {
    "aic": (ADAPT, {"criterion": "AIC"}),
    "aic_fixed": (FIXED, {"criterion": "AIC"}),
    "init": (ADAPT, {"init_multi": 60}),
    "init_fixed": (FIXED, {"init_multi": 90000.0}),
    "max": (ADAPT, {"multi_bw_max": [100]}),
    "max_each": (ADAPT, {"multi_bw_min": [40, 30, 50], "multi_bw_max": [90, 120, 110]}),
    "same_times": (ADAPT, {"bws_same_times": 1, "init_multi": 60}),
    "search_loose": (FIXED, {"tol": 3.0e4}),
    "search_short": (FIXED, {"max_iter": 6}),
}

out = {"versions": {"python": sys.version.split()[0], "mgwr": mgwr.__version__}}
for name, (kw, skw) in CONFIGS.items():
    sel = Sel_BW(coords, y, X, multi=True, constant=True, n_jobs=1, **kw)
    sel.search(**skw)
    res = MGWR(coords, y, X, sel, constant=True, n_jobs=1, **kw).fit()
    out[name] = {
        "bws": [float(b) for b in sel.bw[0]],
        "bw_init": float(sel.bw_init),
        "sweeps": len(np.ravel(sel.bw[2])),
        "params": res.params.tolist(),
        "bse": res.bse.tolist(),
        "aicc": float(res.aicc),
        "aic": float(res.aic),
        "bic": float(res.bic),
    }
    print(name, out[name]["bws"], out[name]["sweeps"], res.aic, flush=True)
(HERE / "opt27_mgwr.json").write_text(json.dumps(out, default=float), encoding="utf-8")
