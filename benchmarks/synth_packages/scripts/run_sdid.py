"""Synthetic difference-in-differences on the Proposition 99 panel. Usage: run_sdid.py <data> <package>"""
import json, os, sys, time, traceback, warnings
import numpy as np, pandas as pd
from importlib.metadata import version
warnings.simplefilter("ignore")
D, pkg = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(D, "smoking.csv"))[["state", "year", "cigsale", "treated"]]
Y = df.pivot(index="state", columns="year", values="cigsale"); Y = Y.loc[[s for s in Y.index if s != "California"] + ["California"]]
Z = pd.DataFrame(0.0, Y.index, Y.columns); Z.loc["California", 1989:] = 1.0; seeds = range(1, 6)

def show(name, point, se=None, note=""):
    print("SDID", pkg, version(pkg), "|", name, "|", "point " + ", ".join(f"{k} {float(v):.10f}" for k, v in point.items()),
          "| placebo SE", None if se is None else [round(float(x), 4) for x in se], "|", note, flush=True)

if pkg == "statspai":
    import statspai as sp
    k = dict(outcome="cigsale", unit="state", time="year", treated_unit="California", treatment_time=1989)
    f = lambda **a: sp.sdid(df, **k, **a)
    show("sp.sdid", {m: f(method=m, se_method="noinference").estimate for m in ("sdid", "sc", "did")}, [f(seed=i, n_reps=200).se for i in seeds])
elif pkg == "synthdid-py":
    import synthdid as s
    P = s.panel_matrices(df, unit="state", time="year", outcome="cigsale", treatment="treated"); a = (P.Y, P.N0, P.T0)
    e = s.synthdid_estimate(*a)
    show("synthdid_estimate", dict(sdid=e, sc=s.sc_estimate(*a), did=s.did_estimate(*a)), [e.se(method="placebo", replications=200, random_state=i) for i in seeds])
elif pkg == "synthdid":
    from synthdid.synthdid import Synthdid
    def se(i):
        np.random.seed(i); return Synthdid(df, "state", "year", "treated", "cigsale").fit().vcov(method="placebo", n_reps=200).se
    show("Synthdid().fit()", dict(sdid=np.ravel(Synthdid(df, "state", "year", "treated", "cigsale").fit().att)[0]), [np.ravel(se(i))[0] for i in seeds])
elif pkg == "azcausal":
    from azcausal.core.error import Placebo
    from azcausal.core.panel import CausalPanel
    from azcausal.estimators.panel.did import DID
    from azcausal.estimators.panel.sdid import SDID
    from azcausal.util import to_panels
    p = CausalPanel(to_panels(df, "year", "state", ["cigsale", "treated"])).setup(outcome="cigsale", time="year", unit="state", intervention="treated")
    r = SDID().fit(p); out = []
    for i in seeds:
        np.random.seed(i); q = SDID().fit(p); SDID().error(q, Placebo(n_samples=200, seed=i)); out.append(q.effect.se)
    show("SDID", dict(sdid=r.effect.value, did=DID().fit(p).effect.value), out)
elif pkg == "sdid":
    from sdid import SyntheticDiffInDiff
    d = df.assign(ever=(df.state == "California").astype(int), post=(df.year >= 1989).astype(int))
    m = SyntheticDiffInDiff(d, "cigsale", "year", "state", "ever", "post"); point = m.fit()
    show("SyntheticDiffInDiff", dict(sdid=point), [m.estimate_se(n_bootstrap=200, seed=i) for i in seeds])
elif pkg == "diff-diff":
    import diff_diff as dd
    d = df.assign(ever=(df.state == "California").astype(int)); post = list(range(1989, 2001))
    f = lambda i: dd.SyntheticDiD(variance_method="placebo", n_bootstrap=200, seed=i).fit(d, outcome="cigsale", treatment="ever", unit="state", time="year", post_periods=post)
    r = [f(i) for i in seeds]; show("SyntheticDiD", dict(sdid=r[0].att), [x.se for x in r])
elif pkg == "causaltensor":
    from causaltensor.cauest.SDID import SDIDPanelSolver
    show("SDIDPanelSolver", dict(sdid=SDIDPanelSolver(Y.to_numpy(float), Z.to_numpy()).fit().tau), None, "no standard error in the result")
elif pkg == "mlsynth":
    from mlsynth import SDID
    r = SDID(dict(df=df, outcome="cigsale", treat="treated", unitid="state", time="year", display_graphs=False)).fit()
    inf = getattr(r, "inference", None)
    show("SDID", dict(sdid=r.effects.att), [getattr(inf, "standard_error", np.nan)] if inf is not None and getattr(inf, "standard_error", None) is not None else None, str(getattr(inf, "method", "")))
