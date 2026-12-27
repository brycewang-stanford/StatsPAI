"""The specifications every package is asked to run.

id: (data, outcome, regressors, fixed effects, weights, vcov, IV pair, family)
The reported coefficient is the first regressor, or the endogenous one for IV.
"""

CASES = {
    "castle_1way_iid": ("castle", "l_homicide", ["post"], ["sid"], None, "iid", None, "ols"),
    "castle_2way_iid": ("castle", "l_homicide", ["post"], ["sid", "year"], None, "iid", None, "ols"),
    "castle_2way_hc1": ("castle", "l_homicide", ["post"], ["sid", "year"], None, "hc1", None, "ols"),
    "castle_2way_cl": ("castle", "l_homicide", ["post"], ["sid", "year"], None, ["sid"], None, "ols"),
    "castle_2way_cl2": ("castle", "l_homicide", ["post"], ["sid", "year"], None, ["sid", "year"], None, "ols"),
    "castle_wt_cl": ("castle", "l_homicide", ["post"], ["sid", "year"], "popwt", ["sid"], None, "ols"),
    "castle_regyear_cl": ("castle", "l_homicide", ["post"], ["sid", "region^year"], None, ["sid"], None, "ols"),
    "castle_regyear_iid": ("castle", "l_homicide", ["post"], ["sid", "region^year"], None, "iid", None, "ols"),
    "castle_pois_cl": ("castle", "homicide", ["post"], ["sid", "year"], None, ["sid"], None, "poisson"),
    "jobs_3way_iid": ("jobs", "y", ["x1", "x2"], ["worker", "firm", "year"], None, "iid", None, "ols"),
    "jobs_3way_hc1": ("jobs", "y", ["x1", "x2"], ["worker", "firm", "year"], None, "hc1", None, "ols"),
    "jobs_3way_cl": ("jobs", "y", ["x1", "x2"], ["worker", "firm", "year"], None, ["firm"], None, "ols"),
    "jobs_3way_cl2": ("jobs", "y", ["x1", "x2"], ["worker", "firm", "year"], None, ["worker", "firm"], None, "ols"),
    "jobs_3way_wt_cl": ("jobs", "y", ["x1", "x2"], ["worker", "firm", "year"], "w", ["firm"], None, "ols"),
    "jobs_iv_hc1": ("jobs", "y", ["x1", "x2"], ["worker", "year"], None, "hc1", ("d", "z"), "ols"),
    "jobs_iv_cl": ("jobs", "y", ["x1", "x2"], ["worker", "year"], None, ["firm"], ("d", "z"), "ols"),
    "jobs_pois_iid": ("jobs", "count", ["x1", "x2"], ["worker", "year"], None, "iid", None, "poisson"),
    "jobs_pois_hc1": ("jobs", "count", ["x1", "x2"], ["worker", "year"], None, "hc1", None, "poisson"),
    "jobs_pois_cl": ("jobs", "count", ["x1", "x2"], ["worker", "year"], None, ["firm"], None, "poisson"),
    "jobs_single_iid": ("jobs_single", "y", ["x1", "x2"], ["worker", "year"], None, "iid", None, "ols"),
    "jobs_single_cl": ("jobs_single", "y", ["x1", "x2"], ["worker", "year"], None, ["worker"], None, "ols"),
}


def report(pkg, case, coef, se, n, note=""):
    n = "" if n is None else int(n)
    print(f"RESULT|{pkg}|{case}|{float(coef):.15g}|{float(se):.15g}|{n}|{note}", flush=True)


def skip(pkg, case, why):
    print(f"SKIP|{pkg}|{case}|{why}", flush=True)


def formula(case, iv_style="r", inter="^"):
    """Formula text in fixest syntax; iv_style='pf' is the bracket form of pyfixest 0.70."""
    _, y, xs, fes, _, _, iv, _ = CASES[case]
    fe = " + ".join(f.replace("^", inter) for f in fes)
    rhs = " + ".join(xs)
    if iv is None:
        return f"{y} ~ {rhs} | {fe}"
    if iv_style == "pf":
        return f"{y} ~ {rhs} + [{iv[0]} ~ {iv[1]}] | {fe}"
    return f"{y} ~ {rhs} | {fe} | {iv[0]} ~ {iv[1]}"


def target(case):
    c = CASES[case]
    return c[6][0] if c[6] else c[2][0]


def load(datadir):
    import pandas as pd

    return {n: pd.read_csv(f"{datadir}/{n}.csv") for n in ("castle", "jobs", "jobs_single")}


def run_all(pkg, datadir, fit):
    """fit(case, data, spec) returns (coef, se, n) or raises NotImplementedError(reason)."""
    data = load(datadir)
    for case, spec in CASES.items():
        try:
            coef, se, n = fit(case, data[spec[0]], spec)
        except NotImplementedError as exc:
            skip(pkg, case, exc)
        except Exception as exc:  # recorded, not hidden: the text goes to the log
            skip(pkg, case, f"ERROR {type(exc).__name__}: {str(exc)[:300]}")
        else:
            report(pkg, case, coef, se, n)
