import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
# scpi_pkg, augsynth-py and causaltensor: classic simplex weights
from importlib.metadata import version

def scpi(df, s):
    if s["pred"]:
        return None
    from scpi_pkg.scdata import scdata
    from scpi_pkg.scest import scest
    df = df.copy(); df[s["time"]] = df[s["time"]].astype("int64"); last = int(df[s["time"]].max())
    d = scdata(df=df, id_var=s["unit"], time_var=s["time"], outcome_var=s["y"], period_pre=np.arange(s["first"], s["t0"]),
               period_post=np.arange(s["t0"], last + 1), unit_tr=s["treated"],
               unit_co=[u for u in df[s["unit"]].unique() if u != s["treated"]], verbose=False)
    r = scest(d, w_constr={"name": "simplex"}); w = r.w.iloc[:, 0]
    names = [i[-1] if isinstance(i, tuple) else i for i in w.index]
    gap = (r.Y_post.to_numpy(float) - r.Y_post_fit.to_numpy(float)).ravel(); pre = (r.Y_pre.to_numpy(float) - r.Y_pre_fit.to_numpy(float)).ravel()
    return dict(att=gap.mean(), w=dict(zip(names, w)), gaps=dict(zip(R(s["first"], last), np.r_[pre, gap])))

def aug(fixedeff):
    def f(df, s):
        return None if s["pred"] else aug_fit(df, s, fixedeff)
    return f

def aug_fit(df, s, fixedeff):
    import polars as pl
    from augsynth_py import Synth
    d = pl.DataFrame({c: df[c].to_list() for c in (s["unit"], s["time"], s["y"])})
    m = Synth(fixedeff=fixedeff).fit(d, unit=s["unit"], time=s["time"], outcome=s["y"], treated=s["treated"], treatment_time=s["t0"])
    return dict(att=m.att_, w=m.weights_, gaps=dict(zip(m.periods_, m.gap_)))

def ct(df, s):
    from causaltensor.cauest.OLSSyntheticControl import OLSSCPanelSolver
    Y = wide(df, s).T; Z = wide(df, s, "treated").T
    X = predictors(df, s).T.loc[Y.index].to_numpy() if s["pred"] else None
    r = OLSSCPanelSolver(Y.to_numpy(float), Z.to_numpy(float), X=X).fit()
    return dict(att=r.tau, w=dict(zip(Y.index[r.control_units], r.beta[0])), v=r.V[0] if s["pred"] else None,
                gaps=dict(zip(Y.columns, (Y.to_numpy() - r.baseline)[r.treatment_units[0]])))

run("scpi_pkg", version("scpi_pkg"), {"simplex": scpi})
run("augsynth-py", version("augsynth-py"), {"Synth(fixedeff=False)": aug(False), "Synth() default, unit intercept": aug(True)})
run("causaltensor", version("causaltensor"), {"OLSSCPanelSolver": ct})
