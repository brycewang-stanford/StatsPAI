"""Time one package on one task, in its own process.

Usage: python -I time_one.py PACKAGE TASK DATADIR [REPEATS]
Tasks: castle, jobs, big, akm, akmhard, big_pois. One untimed warm-up on the jobs data, then REPEATS
timed calls. Data are already in memory (hdfe-stream reads its Parquet file, by design).
"""
import resource
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.simplefilter("ignore")
import logging  # noqa: E402

logging.disable(logging.WARNING)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

pkg, task, datadir = sys.argv[1:4]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
D = Path(datadir)
SPEC = {
    "castle": ("l_homicide", ["post"], ["sid", "year"], "sid"),
    "jobs": ("y", ["x1", "x2"], ["worker", "firm", "year"], "firm"),
    "big": ("y", ["x1", "x2"], ["firm", "year"], "firm"),
    "akm": ("y", ["x1", "x2"], ["worker", "firm", "year"], "firm"),
    "akmhard": ("y", ["x1", "x2"], ["worker", "firm", "year"], "firm"),
    "big_pois": ("cnt", ["x1", "x2"], ["firm", "year"], "firm"),
}


def frame(t):
    if t in ("castle", "jobs"):
        return pd.read_csv(D / f"{t}.csv")
    p = pl.read_parquet(D / f"{t.split('_')[0]}.parquet")
    return pd.DataFrame({c: p[c].to_numpy() for c in p.columns})


def runner(t):
    y, xs, fes, cl = SPEC[t]
    pois = t.endswith("pois")
    fml = f"{y} ~ {' + '.join(xs)} | {' + '.join(fes)}"
    v = {"CRV1": cl}
    x = xs[0]
    if pkg == "hdfe_stream":
        from hdfe_stream import feols_stream, fepois_stream

        name = t.split("_")[0]
        src = str(D / f"{name}.parquet")
        if t in ("castle", "jobs"):
            src = pl.read_csv(D / f"{t}.csv")
        wd = tempfile.mkdtemp()

        def go():
            r = (fepois_stream if pois else feols_stream)(fml, src, workdir=wd, vcov=v, verbose=False)
            tab = r.tidy()
            i = list(tab["Coefficient"]).index(x)
            return tab["Estimate"][i], tab["Std. Error"][i], r.n_obs

        return go
    df = frame(t)
    if pkg in ("statspai", "statspai_pf"):
        import statspai as sp

        kw = {"backend": "pyfixest"} if pkg.endswith("pf") else {}

        def go():
            r = (sp.fepois if pois else sp.feols)(fml, data=df, vcov=v, **kw)
            return r.params[x], r.std_errors[x], r.nobs
    elif pkg in ("pyfixest", "pyfixest_map"):
        import pyfixest as pf
        from pyfixest.demeaners import MapDemeaner

        kw = {"demeaner": MapDemeaner(backend="rust")} if pkg.endswith("map") else {}

        def go():
            r = (pf.fepois if pois else pf.feols)(fml, data=df, vcov=v, **kw)
            return r.coef()[x], r.se()[x], r.sample_info.n_obs
    elif pkg == "fereg":
        import fereg

        def go():
            r = (fereg.fepois if pois else fereg.feols)(fml, data=df, vcov=v, nthreads=2)
            return r.coef()[x], r.se()[x], r._N
    elif pkg == "fasthdfe":
        from fasthdfe import ppmlhdfe, reghdfe

        def go():
            r = (ppmlhdfe if pois else reghdfe)(y=[y], x=list(xs), fixedeffects=list(fes), data=df,
                                                setype="cluster", clustvars=[cl], nt=2,
                                                print_stata_style_summary=False)
            return np.ravel(r.params)[0], np.ravel(r.bse)[0], r.nobs
    elif pkg == "PanelOLS":
        from linearmodels.panel import PanelOLS

        d = df.set_index([fes[0], "year"], drop=False)

        def go():
            r = PanelOLS(d[y], d[xs], entity_effects=True, time_effects=True).fit(
                cov_type="clustered", clusters=d[[cl]])
            return r.params[x], r.std_errors[x], r.nobs
    elif pkg.startswith("AbsorbingLS"):
        from linearmodels.iv import AbsorbingLS

        meth = "lsmr" if pkg.endswith("lsmr") else "auto"

        def go():
            r = AbsorbingLS(df[y], df[xs], absorb=df[fes].astype("category")).fit(
                cov_type="clustered", clusters=df[cl], debiased=True, use_cache=False, method=meth)
            return r.params[x], r.std_errors[x], r.nobs
    elif pkg == "statsmodels":
        import statsmodels.formula.api as smf

        dum = " + ".join(f"C({f})" for f in fes)

        def go():
            r = smf.ols(f"{y} ~ {' + '.join(xs)} + {dum}", df).fit(
                cov_type="cluster", cov_kwds={"groups": df[cl]})
            return r.params[x], r.bse[x], r.nobs
    return go


runner("castle" if pkg == "PanelOLS" or pkg == "statsmodels" else "jobs")()  # warm-up
go = runner(task)
times = []
for _ in range(reps):
    t0 = time.perf_counter()
    b, s, n = go()
    times.append(time.perf_counter() - t0)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
print(f"TIME|{task}|{pkg}|{np.median(times):.4f}|{min(times):.4f}|{max(times):.4f}|{reps}"
      f"|{float(b):.12g}|{float(s):.12g}|{int(n)}|{rss:.2f}", flush=True)
