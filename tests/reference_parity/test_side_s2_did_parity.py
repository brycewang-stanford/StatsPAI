"""Difference-in-differences functions against the program they lacked.

Stata (``_fixtures/_generate_side_s2_did_Stata.do``): ``honestdid``,
``staggered``, ``csdid``, ``sdid``, ``qreg``, and ``test`` / ``nF()`` on the
moments of ``fect``. R (``_fixtures/_generate_side_s2_did_R.R``): ``fixest``,
``etwfe``, ``Rfuzzydid``, ``eventstudyr``.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.results import CausalResult

FIX = Path(__file__).parent / "_fixtures"


def _load(name):
    s = pd.read_csv(FIX / name, index_col="key", skipinitialspace=True, na_values=["."])
    return s["value"].astype(float)


S = _load("side_s2_did_Stata.csv")
R = _load("side_s2_did_R.csv")


def mat(key, S=S):
    sub = S[[k for k in S.index if k.startswith(f"{key}[")]]
    ij = np.array([k[len(key) + 1 : -1].split(";") for k in sub.index], int) - 1
    out = np.empty(ij.max(axis=0) + 1)
    out[tuple(ij.T)] = sub.to_numpy()
    return out


def named(src, key):
    """``{name: value}`` for the entries ``key.name``."""
    n = len(key) + 1
    return {k[n:]: v for k, v in src.items() if k.startswith(key + ".")}


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def event_study(times, b, V, n_units=0):
    detail = pd.DataFrame({"relative_time": times, "att": b, "se": np.sqrt(np.diag(V))})
    return CausalResult(
        method="event study (moments from Stata)",
        estimand="ATT",
        estimate=float(b[-1]),
        se=1.0,
        pvalue=0.5,
        ci=(0.0, 1.0),
        alpha=0.05,
        n_obs=1000,
        detail=detail,
        model_info={
            "vcov": V,
            "aggregation": "dynamic",
            "base_period": "universal",
            "n_units": n_units,
        },
    )


# ------------------------------------------------------- honest_did_from_result
@pytest.mark.parametrize("target", ["e0", "avg"])
@pytest.mark.parametrize("method", ["Conditional", "C-LF", "FLCI"])
def test_honest_did_from_result(target, method):
    res = event_study([*range(-5, -1), *range(4)], mat("hd.b").ravel(), mat("hd.V"))
    kw = {"e": 0} if target == "e0" else {"l_vec": "average"}
    ref = mat(f"hd.{target}.{method.replace('-', '')}")[1:]  # row 1: no restriction
    if method == "FLCI":
        kw.update(method="smoothness")
    else:
        kw.update(
            method="relative_magnitude",
            honestdid_method=method,
            grid_lb=-0.5,
            grid_ub=1.0,
            grid_points=1001,
        )
    out = sp.honest_did_from_result(res, m_grid=list(ref[:, 0]), **kw)
    ours = out[["ci_lower", "ci_upper"]]
    if method == "Conditional":
        close(ours, ref[:, 1:], 1e-9)
    elif method == "C-LF":
        # the least favourable critical value is simulated on both sides;
        # the ends move by one step (0.0015) of the grid
        close(ours, ref[:, 1:], 0, 1.01 * 0.0015)
    else:
        # the reference minimises the half-length over the standard deviation
        # numerically; ours is solved to rounding
        close(ours, ref[:, 1:], 0, 1e-5)


# ---------------------------------------------------------------- staggered_cs
@pytest.mark.parametrize("estimand", ["simple", "cohort", "calendar"])
def test_staggered_cs(estimand):
    r = quiet(
        sp.staggered_cs,
        pd.read_csv(FIX / "staggered_rollout_panel.csv"),
        y="y",
        i="unit",
        t="time",
        g="first_treat",
        estimand=estimand,
    )
    b, se_adj, se_ney = mat(f"st.{estimand}")[0, :3]
    close([r.estimate, r.model_info["se_adjusted"]], [b, se_adj])
    close(r.model_info["se_neyman"], se_ney)


# --------------------------------------------------------- influence_functions
def test_influence_functions():
    csv = Path(sp.__file__).parent / "datasets" / "data" / "castle_2013.csv"
    d = pd.read_csv(csv)
    d["gvar"] = d["effyear"].fillna(0)
    cs = quiet(
        sp.callaway_santanna,
        d,
        y="l_homicide",
        g="gvar",
        t="year",
        i="sid",
        control_group="nevertreated",
        base_period="universal",
    )
    rif = sp.influence_functions(cs)
    ours, ref = {}, {}
    for (g, t), x in rif.groupby(["group", "time"]):
        base = int(g) - 1
        lo, hi = sorted((base, int(t)))
        for u, v in zip(x["unit"], x["influence"]):
            ours[f"{int(g)}_{lo}_{hi}", int(u)] = v
    for k, v in S.items():
        m = re.fullmatch(r"if\.(\d+_\d+_\d+)\[(\d+)\]", k)
        if m:
            ref[m[1], int(m[2])] = v
    assert set(ours) == set(ref) and len(ref) == 50 * 50
    a, b = (np.array([x[k] for k in sorted(ref)]) for x in (ours, ref))
    close(a, b, 0, 1e-9)
    # csdid_stats on the saved file against the aggregation of our file
    for agg, key, pre in (
        ("simple", None, None),
        ("group", "group", "G"),
        ("calendar", "time", "T"),
        ("dynamic", "relative_time", None),
    ):
        got = sp.aggte_from_influence(rif, type=agg)
        st = "event" if agg == "dynamic" else agg
        ref = named(S, f"ifa.{st}")
        head = {
            "simple": "ATT",
            "group": "GAverage",
            "calendar": "CAverage",
            "dynamic": "Post_avg",
        }[agg]
        se = got.se
        if agg == "group":
            # csdid_stats treats the cohort shares of GAverage as known;
            # did::aggte (and we by default) add their influence.
            se = sp.aggte_from_influence(rif, type=agg, share_variance=False).se
            assert got.se > se
        close([got.estimate, se], [ref[f"{head}.b"], ref[f"{head}.se"]])
        if key is None:
            continue
        det = got.detail.set_index(key)
        for k in det.index:
            n = f"{pre}{int(k)}" if pre else f"T{'mp'[k >= 0]}{abs(int(k))}"
            close(det.loc[k, ["att", "se"]], [ref[f"{n}.b"], ref[f"{n}.se"]], 1e-9)


# --------------------------------------------------------------- spillover_did
@pytest.mark.parametrize("design", ["single", "stag"])
def test_spillover_did(design):
    r = quiet(
        sp.spillover_did,
        pd.read_csv(FIX / f"did_synth_misc_spill_{design}.csv"),
        y="y",
        unit="id",
        time="t",
        cohort="g",
        coords=["cx", "cy"],
        ring_edges=[0.0, 2.0, 4.0],
    )
    ours = [r.direct, r.direct_se, *r.rings[["estimate", "se"]].to_numpy().ravel()]
    ref = [S[f"sp.{design}.{k}.{s}"] for k in range(3) for s in ("b", "se")]
    close(ours, ref)


# ------------------------------------------------------- pretrends_equivalence
def test_pretrends_equivalence():
    b, V = mat("pe.b7").ravel(), np.cov(mat("pe.D").T)
    # seven pre-periods and a placeholder post row; the first one is dropped
    W = np.eye(8)
    W[:7, :7] = V
    res = event_study(range(-7, 1), np.append(b, 0.4), W, int(S["pe.n"]))
    r = sp.pretrends_equivalence(res)
    close([r.f_stat, r.f_pvalue], [S["pe.F"], S["pe.p"]])
    close(r.f_equivalence_pvalue, S["pe.equiv"])


def test_the_f_stata_fect_prints_does_not_invert_the_covariance():
    """``fect`` prints ``c * b'Vb`` where the Wald statistic is ``c * b'V^-1 b``.

    ``V`` is the covariance of the bootstrap draws and ``b`` their mean, not the
    estimates. Both terms are rebuilt here from the draws of the same run.
    """
    ref = _load("fect_printed_F_Stata.csv")
    draws, n = mat("D", ref), ref["N"]
    b, V, m = draws.mean(axis=0), np.cov(draws.T), draws.shape[1]
    scale = n * (n - m) / ((n - 1) * m)
    close(scale * b @ V @ b, ref["F"], rtol=1e-12)
    # The statistic itself, from the estimates of that run.
    est = mat("b7", ref).ravel()
    W = np.eye(m + 1)
    W[:m, :m] = V
    r = sp.pretrends_equivalence(
        event_study(range(-m, 1), np.append(est, 0.4), W, int(n))
    )
    kept = slice(1, None)
    wald = est[kept] @ np.linalg.solve(V[kept, kept], est[kept]) / (m - 1)
    close(r.f_stat, wald * (n - (m - 1)) / (n - 1))
    assert abs(r.f_stat / ref["F"] - 1) > 1e-3


# ------------------------------------------------------------------------ qdid
def test_qdid():
    d = pd.read_csv(FIX / "qte_lalonde_panel.csv")
    d = d[d["year"].isin([1975, 1978])].assign(post=lambda x: x["year"] == 1978)
    d["post"] = d["post"].astype(int)
    q = [23, 37, 41, 53, 67, 71, 83, 91]
    kw = dict(y="re", group="treat", time="post", n_boot=2)
    kw["quantiles"] = [i / 100 for i in q]
    r = sp.qdid(d, quantile_type=7, **kw)
    close(r.effects, [S[f"qd.{i}"] for i in q])
    # what cic, did prints under [qdid] shifts the treated distribution by the
    # controls' mean change: method="mdid"
    r = sp.qdid(d, method="mdid", quantile_type=1, **kw)
    close(r.effects, [S[f"qd.cic.{i}"] for i in q])


# ------------------------------------------------------ did_estimate, sc_estimate
@pytest.mark.parametrize("method", ["did", "sc"])
@pytest.mark.parametrize("data", ["p99", "pan"])
def test_did_and_sc_estimate(method, data):
    if data == "p99":
        path = Path(__file__).resolve().parents[1] / "r_parity" / "data"
        d, unit, y = pd.read_csv(path / "12_sdid.csv"), "state", "cigsale"
    else:
        d, unit, y = pd.read_csv(FIX / "did_synth_sdid_panel.csv"), "unit", "y"
    fn = {"did": sp.did_estimate, "sc": sp.sc_estimate}[method]
    on = d[d["treated"] == 1]
    kw = {} if data == "p99" else {"se_method": "jackknife"}
    treated = sorted(on[unit].unique())
    r = quiet(
        fn,
        d,
        y,
        unit=unit,
        time="year",
        treat_unit=treated if len(treated) > 1 else treated[0],
        treat_time=int(on["year"].min()),
        **kw,
    )
    close(r.estimate, S[f"sd.{data}.{method}"], 1e-6)
    if data == "pan":
        close(r.se, S[f"sd.pan.{method}.jack"], 1e-6)


# ------------------------------------------------------------------ didregress
@pytest.mark.parametrize("sample", ["two_group", "staggered"])
@pytest.mark.parametrize("cov", ["none", "x"])
@pytest.mark.parametrize("dof", ["full", "nonnested"])
def test_didregress(sample, cov, dof):
    d = pd.read_csv(FIX / "didregress_mpdta.csv")
    if sample == "two_group":
        d = d[d["first_treat"].isin([0, 2006])]
    kw = {} if cov == "none" else {"covariates": ["x"]}
    if dof == "nonnested":
        kw["id"] = "countyreal"  # xtdidregress
    r = quiet(sp.didregress, d, "lemp", "d", group="countyreal", time="year", **kw)
    ref = named(R, f"dr.{sample}.{cov}.{dof}")
    close(
        [r.estimate, r.se, r.pvalue, *r.ci],
        [ref[k] for k in ("b", "se", "p", "lo", "hi")],
        1e-8,
    )


# ----------------------------------------------------------------------- jwdid
@pytest.mark.parametrize("cgroup", ["notyet", "never"])
def test_jwdid(cgroup):
    d = pd.read_csv(FIX / "etwfe_poisson_jwdid_hettype.csv")
    args = dict(ivar="id", tvar="year", gvar="g", method="ppmlhdfe")
    r = quiet(sp.jwdid, d, "y", never=cgroup == "never", **args)
    agg = r.model_info["aggregations"]
    cols = {"group": "cohort", "calendar": "period", "event": "relative_time"}
    for scale in ("response", "link"):
        for kind in ("simple", "group", "calendar", "event"):
            k = f"jw.{cgroup}.{kind}.{scale}"
            ref = pd.Series(named(R, f"{k}.b"))
            if ref.empty:
                assert (cgroup, kind) == ("never", "event")
                continue
            if kind == "simple":
                t = pd.DataFrame([agg[scale]["simple"]], index=["all"])
            else:
                t = agg[scale][kind]
                t = t.set_index(t[cols[kind]].astype(int).astype(str))
            close(t.loc[ref.index, "att"], ref, 1e-7)
            if scale == "link":
                se = pd.Series(named(R, f"{k}.se"))
                close(t.loc[se.index, "se"], se, 1e-6)
    if cgroup == "notyet":
        p = quiet(sp.jwdid, d, "y", response_se="profile", **args)
        close([p.estimate, p.se], [R["jw.dummies.b"], R["jw.dummies.se"]], 1e-8)


# ------------------------------------------------------------------- fuzzy_did
_X1 = {"covariates": ["x1"], "estimators": ("did", "tc")}
FUZZY = {
    "2x2_base": {},
    "2x2_numerator": {"numerator": True},
    "2x2_x1": _X1,
    "2x2_x1_x2": {**_X1, "covariates": ["x1", "C(x2)"]},
    "2x2_x1_ols_logit": {**_X1, "modelx": ("ols", "logit")},
    "2x2_x1_ols_probit": {**_X1, "modelx": ("ols", "probit")},
    "2x2_yb_x1_logit_logit": {**_X1, "modelx": ("logit", "logit")},
    "ordered_base": {},
    "ordered_newcateg_1_3": {"newcateg": [1, 3]},
    "ordered_x1": _X1,
    "multi_base": {"group_change_next": "gf"},
    "multi_newcateg_0_2": {"group_change_next": "gf", "newcateg": [0, 2]},
}


@pytest.mark.parametrize("key", FUZZY)
def test_fuzzy_did(key):
    design = key.split("_")[0]
    d = pd.read_csv(FIX / f"fuzzydid_{design}.csv")
    y = "yb" if "yb" in key else "y"
    g = "gt" if design == "multi" else "g"
    r = quiet(sp.fuzzy_did, d, y, g, "t", "d", se_method="none", **FUZZY[key])
    got = dict(zip(r.detail["estimator"], r.detail["estimate"]))
    ref = named(R, f"fz.{key}")
    assert set(got) == set(ref)
    if design != "multi":
        # glm() stops at 1e-8 on the deviance: 3e-7 on the probit row
        close([got[k] for k in ref], list(ref.values()), 1e-6)
        return
    # Rfuzzydid weights a comparison of periods by its switchers in both
    # periods and by the estimator's own denominator; Stata's fuzzydid (and
    # our default) by those of the later period and the DiD of the treatment.
    b = quiet(
        sp.fuzzy_did,
        d,
        y,
        g,
        "t",
        "d",
        se_method="none",
        pooling="Rfuzzydid",
        cic_quantile="stata",  # ceil(u n) in floating point there too
        **FUZZY[key],
    )
    both = dict(zip(b.detail["estimator"], b.detail["estimate"]))
    close([both[k] for k in ref], list(ref.values()), 1e-9)
    assert abs(both["W_DID"] / got["W_DID"] - 1) > 1e-4
    with pytest.raises(Exception, match="pooling"):
        sp.fuzzy_did(d, y, g, "t", "d", pooling="R", **FUZZY[key])


# -------------------------------------------------------------- xtevent_smpath
@pytest.mark.parametrize("key, k", [("cont2", 2), ("cont3", 3), ("bin4", 4)])
def test_xtevent_smpath(key, k):
    name = "continuous" if key.startswith("cont") else "binary"
    r = sp.xtevent(
        pd.read_csv(FIX / f"xtevent_{name}.csv"),
        y="y",
        policy="z",
        panel="id",
        time="t",
        window=k,
        covariates=["x"] if name == "continuous" else None,
        cluster="id",
    )
    out = sp.xtevent_smpath(r).set_index("relative_time")
    b = named(R, f"sm.{key}.b")
    close(out.loc[[int(i) for i in b], "att"], list(b.values()), 1e-9, 1e-12)
    path = named(R, f"sm.{key}.path")
    ours = sp.xtevent_smpath(r)
    if ours.attrs["order"] == 1:
        close(
            out.loc[[int(i) for i in path], "smpath"], list(path.values()), 1e-9, 1e-12
        )
        return
    # eventstudyr minimises numerically from degree 2 on: its path is within
    # 0.5% of the scale and its leading coefficient is never below ours,
    # which is the exact minimum over the same region.
    p = pd.Series({int(i): v for i, v in path.items()}).sort_index()
    close(out.loc[p.index, "smpath"], p, 0, 5e-3 * np.abs(p).max())
    lead = np.polyfit(p.index, p, ours.attrs["order"])[0]
    ratio = abs(lead / ours.attrs["coefficients"][-1])
    assert 1.0 < ratio < 1.001
    assert ours.attrs["wald"] <= ours.attrs["critical"] * (1 + 1e-9)
