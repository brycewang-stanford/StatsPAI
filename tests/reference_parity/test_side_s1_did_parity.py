"""Difference-in-differences functions compared with Stata, next to their R tests.

Fixture ``side_s1_did_Stata.json`` from ``_generate_side_s1_did.do`` (Stata 18):

* ``sp.sensitivity_rr`` against ``honestdid`` 1.3.0;
* ``sp.staggered_sa`` against ``staggered, sa``;
* ``sp.cohort_anchored_event_study``, ``sp.harvest_did`` and
  ``sp.cluster_staggered_rollout`` against ``csdid, long2``;
* ``sp.aggte_from_influence`` against ``csdid, saverif()`` + ``csdid_stats``,
  from our influence functions and from Stata's file;
* ``sp.continuous_did(method="twfe")`` against ``reghdfe``;
* ``sp.did_balance`` against ``stddiff`` and ``summarize [aweight]``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._side_s1_util import FIX, close, load

S = load("side_s1_did_Stata.json")
_ROOT = Path(__file__).resolve().parents[2]


def _named(key, names):
    """``{column name: r(table) column}`` for a csdid aggregation."""
    return dict(zip(S[names].split(), np.array(S[key], float).T))


def _event(name):
    return (1 if name[1] == "p" else -1) * int(name[2:])


# --- sensitivity_rr --------------------------------------------------------

_INP = json.loads((FIX / "sensitivity_rr_inputs.json").read_text(encoding="utf-8"))
_CASES = ["es80", "es80_e0", "corr33", "corr42"]


def _honest(case, delta, method):
    i = _INP[case]
    ref = np.array(S[f"honest_{case}_{delta}_{method.replace('-', '')}"], float)[1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.sensitivity_rr(
            i["betahat"],
            sigma=i["sigma"],
            num_pre_periods=i["npre"],
            Mbar=list(ref[:, 0]),
            method={"rm": "relative_magnitude", "sd": "smoothness"}[delta],
            honestdid_method=method,
            l_vec=i["l_vec"],
        )
    skip = set(out.table.attrs.get("grid_extended_at") or [])
    keep = np.array([m not in skip for m in ref[:, 0]])
    lo, hi = np.array(out.ci_lower), np.array(out.ci_upper)
    # Where the set reaches the end of honestdid's grid, ours goes on.
    assert np.all(lo[~keep] <= ref[~keep, 1] + 1e-12)
    assert np.all(hi[~keep] >= ref[~keep, 2] - 1e-12)
    return lo[keep], hi[keep], ref[keep]


@pytest.mark.parametrize("delta", ["rm", "sd"])
@pytest.mark.parametrize("case", _CASES)
def test_sensitivity_rr_conditional_matches_honestdid(case, delta):
    """No simulation on either side: the same points of the same grid.

    For ``delta(rm)`` honestdid's own default grid is another one, so it is
    given R's (20 standard errors on each side); with its default the bounds
    are off by up to a grid step, checked below.
    """
    lo, hi, ref = _honest(case, delta, "Conditional")
    assert len(ref) >= 4
    close(lo, ref[:, 1], rtol=1e-8)
    close(hi, ref[:, 2], rtol=1e-8)
    if delta == "rm":
        own = np.array(S[f"honest_{case}_rm_default"], float)[1 : len(ref) + 1]
        step = 2 * S[f"honest_{case}_r"] / 999
        assert np.max(np.abs(own[:, 1] - lo)) <= step
        assert np.max(np.abs(own[:, 2] - hi)) <= step


@pytest.mark.parametrize("case", _CASES)
def test_sensitivity_rr_flci_matches_honestdid(case):
    """The fixed-length interval: length to 1e-8. The centre is an argmin whose
    objective is flat, so a 1e-9 difference in the length leaves about its
    square root in the centre: to 1e-4 of the length (seen 4e-5)."""
    lo, hi, ref = _honest(case, "sd", "FLCI")
    length = ref[:, 2] - ref[:, 1]
    close(hi - lo, length, rtol=1e-8)
    shift = np.abs((lo + hi) - (ref[:, 1] + ref[:, 2])) / 2
    assert np.max(shift / length) < 1e-4


@pytest.mark.parametrize("case", _CASES)
def test_sensitivity_rr_least_favourable_screen(case):
    """``C-LF`` simulates its first critical value on both sides (1,000 draws
    in Stata): within three grid steps, a screen and not parity."""
    lo, hi, ref = _honest(case, "rm", "C-LF")
    step = 2 * S[f"honest_{case}_r"] / 999
    assert np.max(np.abs(lo - ref[:, 1])) <= 3.001 * step
    assert np.max(np.abs(hi - ref[:, 2])) <= 3.001 * step


# --- staggered_sa ----------------------------------------------------------


@pytest.mark.parametrize("name", ["mpdta", "rollout"])
def test_staggered_sa_matches_staggered(name):
    if name == "mpdta":
        d = pd.read_csv(_ROOT / "tests/orig_parity/data/02_mpdta_original.csv")
        kw = dict(y="lemp", i="countyreal", t="year", g="first_treat")
    else:
        d = pd.read_csv(FIX / "staggered_rollout_panel.csv")
        kw = dict(y="y", i="unit", t="time", g="first_treat")
    runs = [
        (e, 0.0, S[f"stag_{name}_{e}"][0]) for e in ("simple", "cohort", "calendar")
    ]
    es = S[f"stag_{name}_eventstudy"]
    runs += [("eventstudy", 0.0, es[0]), ("eventstudy", 1.0, es[1])]
    for estimand, e, (b, adjusted, neyman) in runs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sp.staggered_sa(d, estimand=estimand, event_time=e, **kw)
        info = r.model_info
        close(
            [r.estimate, info["se_adjusted"], info["se_neyman"]], [b, adjusted, neyman]
        )


# --- csdid: cohort_anchored_event_study, harvest_did -----------------------


def test_cohort_anchored_event_study_matches_csdid():
    d = pd.read_csv(FIX / "design_robust_es_data.csv")
    d = d[d["id"] <= 48].reset_index(drop=True)
    r = sp.cohort_anchored_event_study(
        d, y="y", treat="g", time="t", id="id", leads=2, lags=2, n_boot=4
    )
    es = r.model_info["event_study"].set_index("rel_time")["att"]
    # Pre_avg Post_avg Tm2 Tp0 Tp1 Tp2
    ref = _named("anchored_w5_b", "anchored_w5_names")
    for name in ("Tm2", "Tp0", "Tp1", "Tp2"):
        close(es[_event(name)], ref[name][0], rtol=1e-9)
    close(r.estimate, S["anchored_w2_b"][0][1], rtol=1e-9)
    assert es[-1] == 0


def test_harvest_did_matches_csdid():
    d = pd.read_csv(FIX / "did_synth_misc_harvest.csv")
    r = sp.harvest_did(
        d,
        unit="id",
        time="t",
        outcome="y",
        cohort="g",
        horizons=range(-5, 6),
        weighting="n_treated",
    )
    cells = r.detail.set_index(["cohort", "t2"])
    gt = np.array(S["harvest_gtt"], float)
    b, v = np.array(S["harvest_b"], float)[0], np.array(S["harvest_v"], float)[0]
    assert len(gt) == len(cells)
    for (g, t0, t1), att, var in zip(gt[:, :3], b, v):
        # csdid stores (base, t) after treatment and (t, base) before it
        row = cells.loc[(g, t1 if t1 >= g else t0)]
        close([row["att"], row["se"]], [att, np.sqrt(var)], rtol=1e-9)
    es = r.model_info["event_study"].set_index("relative_time")
    ref = _named("harvest_event", "harvest_names")
    events = [k for k in ref if k[0] == "T"]
    assert len(events) == len(es)
    for k in events:
        close(es.loc[_event(k), ["att", "se"]], ref[k][:2], rtol=1e-9)


# --- cluster_staggered_rollout ---------------------------------------------


def test_cluster_staggered_rollout_matches_csdid():
    """Effects from csdid; standard errors from csdid on the same resamples."""
    d = pd.read_csv(FIX / "cluster_staggered_data.csv")
    r = sp.cluster_staggered_rollout(
        d,
        y="y",
        cluster="cluster",
        time="time",
        first_treat="first_treat",
        leads=3,
        lags=4,
    )
    es = r.event_study.set_index("rel_time")
    ref = _named("cluster_event", "cluster_names")
    z = stats.norm.ppf(0.975)
    for k, col in ref.items():
        # csdid's cohort weights are equal here: 18 clusters each
        if k[0] == "T" and -3 <= _event(k):
            e = _event(k)
            se = S[f"cluster_boot_E{e + 4}"]
            close(es.loc[e, ["att", "se"]], [col[0], se], rtol=1e-9)
            close(
                es.loc[e, ["ci_low", "ci_high"]],
                [col[0] - z * se, col[0] + z * se],
                rtol=1e-9,
            )
    close(r.overall_att, ref["Post_avg"][0], rtol=1e-9)
    close(r.overall_se, S["cluster_boot_post"], rtol=1e-9)


# --- aggte_from_influence --------------------------------------------------


def _our_influence():
    path = _ROOT / "src/statspai/datasets/data/castle_2013.csv"
    d = pd.read_csv(path)
    d["gvar"] = d["effyear"].fillna(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = sp.callaway_santanna(
            d,
            y="l_homicide",
            g="gvar",
            t="year",
            i="sid",
            control_group="nevertreated",
        )
    return sp.influence_functions(cs)


def _stata_influence():
    """csdid's RIF file as the frame ``sp.aggte_from_influence`` reads."""
    rif = np.array(S["rif"], float)
    rows = []
    for j, name in enumerate(S["rif_cells"].split()):
        g, a, b = (int(x) for x in name[2:].split("_"))
        t = b if b >= g else a
        att = rif[:, j].mean()
        rows.append(
            pd.DataFrame(
                dict(
                    unit=S["rif_unit"],
                    unit_cohort=S["rif_gvar"],
                    group=g,
                    time=t,
                    relative_time=t - g,
                    att=att,
                    influence=rif[:, j] - att,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("source", ["ours", "stata"])
def test_aggte_from_influence_matches_csdid_stats(source):
    rif = _our_influence() if source == "ours" else _stata_influence()
    kw = dict(bstrap=False, cband=False)

    def overall(out, ref):
        se = np.ravel(out.std_errors)[0] if hasattr(out, "std_errors") else out.se
        close([out.estimate, se], ref[:2], rtol=1e-9)

    out = sp.aggte_from_influence(rif, type="simple", **kw)
    ref = _named("rif_simple", "rif_simple_names")["ATT"]
    overall(out, ref)
    close([out.pvalue, *out.ci], [ref[3], ref[4], ref[5]], rtol=1e-8)

    for agg, key, head, prefix in (
        ("group", "group", "GAverage", "G"),
        ("calendar", "time", "CAverage", "T"),
    ):
        out = sp.aggte_from_influence(rif, type=agg, **kw)
        ref = _named(f"rif_{agg}", f"rif_{agg}_names")
        total = ref.pop(head)
        if agg == "group":
            # csdid treats the cohort shares as known in this average, R did
            # and we add their sampling variance (checked below).
            close(out.estimate, total[0], rtol=1e-9)
        else:
            overall(out, total)
        got = out.detail.set_index(key)
        assert len(got) == len(ref)
        for name, col in ref.items():
            close(got.loc[int(name[1:]), ["att", "se"]], col[:2], rtol=1e-9)

    for tag, extra in (("event", {}), ("window", dict(min_e=-3, max_e=4))):
        out = sp.aggte_from_influence(rif, type="dynamic", **extra, **kw)
        ref = _named(f"rif_{tag}", f"rif_{tag}_names")
        overall(out, ref["Post_avg"])
        got = out.detail.set_index("relative_time")
        for e, row in got.iterrows():
            name = f"T{'p' if e >= 0 else 'm'}{abs(int(e))}"
            close(row[["att", "se"]], ref[name][:2], rtol=1e-9)


@pytest.mark.parametrize("source", ["ours", "stata"])
def test_group_average_with_known_cohort_shares_is_gaverage(source):
    """``share_variance=False`` is Stata's number; the default adds the
    sampling variance of the cohort shares, as R did does."""
    rif = _our_influence() if source == "ours" else _stata_influence()
    ref = _named("rif_group", "rif_group_names")["GAverage"]
    kw = dict(type="group", bstrap=False, cband=False)
    out = sp.aggte_from_influence(rif, share_variance=False, **kw)
    close([out.estimate, out.se], ref[:2], rtol=1e-9)
    close([out.pvalue, *out.ci], [ref[3], ref[4], ref[5]], rtol=1e-8)
    out = sp.aggte_from_influence(rif, **kw)
    assert 1.012 < out.se / ref[1] < 1.014


def test_a_fit_in_stata_parity_gives_gaverage_by_itself():
    """``callaway_santanna(parity='stata')`` carries the convention along."""
    d = pd.read_csv(_ROOT / "src/statspai/datasets/data/castle_2013.csv")
    d["gvar"] = d["effyear"].fillna(0)
    ref = _named("rif_group", "rif_group_names")["GAverage"]
    kw = dict(y="l_homicide", t="year", i="sid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.callaway_santanna(
            d, g="gvar", control_group="nevertreated", parity="stata", **kw
        )
        out = sp.aggte(fit, type="group")
        again = sp.aggte_from_influence(
            sp.influence_functions(fit), type="group", share_variance=False
        )
    close([out.estimate, out.se], ref[:2], rtol=1e-9)
    close([again.estimate, again.se], ref[:2], rtol=1e-9)


# --- continuous_did --------------------------------------------------------


@pytest.mark.parametrize("panel", ["contdose", "contdose_unbal"])
@pytest.mark.parametrize("control", ["", "x"])
@pytest.mark.parametrize("cluster", ["", "id", "region"])
def test_continuous_did_twfe_matches_reghdfe(panel, control, cluster):
    d = pd.read_csv(FIX / f"did_synth_didvar_{panel}.csv")
    r = sp.continuous_did(
        d,
        "y",
        "dose",
        "time",
        "id",
        t_pre=3,
        t_post=4,
        method="twfe",
        controls=[control] if control else None,
        cluster=cluster or None,
    )
    key = f"twfe_{panel}_{control}_{cluster}"
    b, se = np.array(S[key], float)[:2, 0]
    assert r.n_obs == S[key + "_n"]
    close(r.estimate, b, rtol=1e-9)
    close(r.se, se, rtol=1e-9)


# --- did_balance -----------------------------------------------------------


def test_did_balance_matches_stddiff_and_summarize():
    d = pd.read_csv(FIX / "did_balance_panel.csv")
    r = sp.did_balance(
        d, ["x", "z"], g="g", t="t", i="i", weights="w", variance_divisor="count"
    )
    tab = r.table.set_index(["panel", "covariate"])
    panels = list(dict.fromkeys(r.table["panel"]))
    w = d.drop_duplicates("i")
    for panel, key, pre in zip(panels, ("levels", "changes"), ("", "d")):
        for j, v in enumerate(("x", "z")):
            row = tab.loc[(panel, v)]
            close(abs(row["norm_diff"]), abs(S[f"balance_{key}"][j][0]), rtol=1e-9)
            m, s2 = [], []
            for k in (0, 1):
                name = f"balance_{pre}{v}"
                assert int(((w["g"] > 0) == bool(k)).sum()) == S[f"{name}_n{k}"]
                m.append(S[f"{name}_m{k}"])
                s2.append(S[f"{name}_v{k}"])
            close([row["w_mean_comparison"], row["w_mean_treated"]], m, rtol=1e-9)
            close(row["w_norm_diff"], (m[1] - m[0]) / np.sqrt(np.mean(s2)), rtol=1e-9)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="variance_divisor"):
        sp.did_balance(d, ["x"], g="g", t="t", i="i", variance_divisor="n")
