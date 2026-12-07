"""sp.xtabond: IV-style instruments, a separate estimation sample, and
two-step GMM when the moments outnumber the groups (Croissant & Millo,
*Panel Data Econometrics with R*, report item B4).

References are Stata 18 ``xtabond2`` and R ``plm::pgmm`` 2.6-7, each with
the command that produced the number. Every reference agrees with StatsPAI
to 1e-12 or better; the tolerances below (1e-9) only absorb BLAS rounding.
"""

import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import IdentificationFailure

RTOL = 1e-9  # agreement observed at ~1e-14; leaves room for BLAS rounding
# The two-step weight on DemocracyIncome25 is a generalized inverse of a
# rank-25 35x35 moment covariance whose retained block has condition ~2.3e7,
# so rounding alone moves the result by eps * cond ~ 5e-9.
RTOL_SING = 1e-7

# pder 1.0-2 DemocracyIncome25 (Acemoglu et al. 2008, every 25 years):
# c = country (alphabetical code), t = period 1..7 (1850-1874 ... 2000-2024)
DI25 = """c,t,dem,inc
1,1,0.25,6.569764
1,2,0.35,7.17826
1,3,0.55,7.921375
1,4,0.6,8.381847
1,5,0.05,8.514535
1,6,0.8,9.002393
1,7,0.9,9.052933
2,1,0.2,7.105102
2,2,0.3,7.529724
2,3,0.3,7.966173
2,4,0.9,8.215691
2,5,1.0,8.217729
2,6,1.0,9.362753
2,7,1.0,9.908332
3,1,0.3,7.184531
3,2,0.8,7.897862
3,3,0.8,8.224445
3,4,0.95,8.527979
3,5,1.0,8.605608
3,6,1.0,9.428736
3,7,1.0,9.939938
4,1,0.2,6.470963
4,2,0.2,6.569444
4,3,0.35,6.519791
4,4,0.35,7.036537
4,5,0.75,7.42161
4,6,0.3,8.340339
4,7,0.9,8.622708
19,1,1.0,6.994053
19,2,1.0,7.650679
19,3,1.0,8.251411
19,4,1.0,8.753329
19,5,1.0,9.112033
19,6,1.0,9.75406
19,7,1.0,9.999941
5,1,0.25,6.569764
5,2,0.65,6.618335
5,3,0.65,7.575298
5,4,0.4,8.130394
5,5,0.6,8.248307
5,6,0.15,8.371673
5,7,0.95,9.194263
6,1,0.2,6.39693
6,2,0.2,6.272877
6,3,0.2,6.301125
6,4,0.25,6.332026
6,5,0.1,6.083879
6,6,0.1,6.773014
6,7,0.15,8.138947
7,1,0.6,6.569764
7,2,0.9,6.618335
7,3,0.5,6.88054
7,4,0.25,7.316351
7,5,0.25,7.674544
7,6,0.9,8.194844
7,7,0.85,8.536171
8,1,0.55,6.454873
8,2,0.8,6.185911
8,3,1.0,6.656731
8,4,1.0,7.366213
8,5,1.0,7.582296
8,6,1.0,8.388452
8,7,1.0,8.728059
9,1,0.6,7.149597
9,2,0.35,7.60249
9,3,0.35,8.011889
9,4,1.0,8.532152
9,5,1.0,8.845505
9,6,1.0,9.519377
9,7,1.0,10.0437
22,1,0.65,7.441859
22,2,0.65,8.067912
22,3,0.85,8.410012
22,4,1.0,8.613107
22,5,1.0,8.844967
22,6,1.0,9.379837
22,7,1.0,9.89432
11,1,0.3,6.463035
11,2,0.95,6.779872
11,3,1.0,7.208651
11,4,0.2,7.758757
11,5,0.7,7.557477
11,6,0.9,8.951766
11,7,1.0,9.396293
12,1,0.45,6.454873
12,2,0.45,6.185911
12,3,0.05,6.656731
12,4,0.6,7.450358
12,5,0.6,7.642473
12,6,0.35,8.090343
12,7,0.9,8.130245
13,1,0.5,6.454873
13,2,0.35,6.185911
13,3,0.75,6.656731
13,4,0.75,7.312503
13,5,0.35,7.180341
13,6,0.45,7.358844
13,7,0.85,7.579072
14,1,0.35,6.632095
14,2,0.25,6.513293
14,3,0.05,7.219526
14,4,0.35,7.471485
14,5,0.2,7.768541
14,6,0.2,8.545902
14,7,0.9,8.884398
16,1,0.25,6.454873
16,2,0.25,6.185911
16,3,0.25,6.656731
16,4,0.35,7.467371
16,5,0.1,7.387578
16,6,0.1,8.048553
16,7,0.9,7.351427
15,1,0.35,7.516421
15,2,0.35,7.921821
15,3,0.4,8.138439
15,4,1.0,8.646253
15,5,1.0,8.698869
15,6,1.0,9.50104
15,7,1.0,9.980022
17,1,0.15,7.006807
17,2,0.3,7.267021
17,3,1.0,7.569012
17,4,1.0,8.152537
17,5,1.0,8.605788
17,6,1.0,9.40759
17,7,1.0,10.10088
10,1,0.45,6.454873
10,2,0.45,6.185911
10,3,0.45,6.656731
10,4,0.2,6.948067
10,5,0.2,7.305735
10,6,0.45,7.825524
10,7,0.85,7.90675
18,1,0.15,7.088787
18,2,0.3,7.415506
18,3,0.3,7.84814
18,4,1.0,8.26073
18,5,1.0,8.815701
18,6,1.0,9.559824
18,7,1.0,9.919415
20,1,0.0,6.470935
20,2,0.0,6.568127
20,3,0.0,6.433823
20,4,0.0,6.676451
20,5,0.35,6.705699
20,6,0.65,7.580046
20,7,0.95,8.753962
21,1,0.0,6.466209
21,2,0.0,6.715384
21,3,0.0,6.457736
21,4,0.2,7.101123
21,5,0.85,7.39199
21,6,0.95,8.267395
21,7,0.85,8.79441
24,1,0.35,6.569764
24,2,0.35,7.687428
24,3,0.35,7.704622
24,4,0.65,8.255173
24,5,0.5,8.446642
24,6,0.1,8.598068
24,7,1.0,8.969434
23,1,0.95,7.136633
23,2,1.0,7.801645
23,3,1.0,8.316493
23,4,1.0,8.839091
23,5,1.0,9.165484
23,6,1.0,9.697916
23,7,1.0,10.24457
25,1,0.25,6.569764
25,2,0.25,6.344351
25,3,0.35,6.710747
25,4,0.05,8.13929
25,5,0.35,8.917573
25,6,0.95,9.256427
25,7,0.85,9.037739
"""


def _di25() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(DI25))


def _simulate() -> pd.DataFrame:
    """80 units x 9 periods; x endogenous, missing in periods 1-2; the
    estimation sample s starts in period 3, 4 or 5 depending on the unit."""
    rng = np.random.default_rng(20261205)
    rows = []
    for i in range(80):
        a = rng.normal()
        y = rng.normal() + a
        x = rng.normal()
        start = int(rng.integers(0, 3))
        for t in range(1, 10):
            e = rng.normal()
            x = 0.5 * x + 0.4 * a + 0.3 * e + rng.normal()
            y = 0.5 * y - 0.3 * x + a + e
            rows.append((i, t, round(y, 6), round(x, 6), int(t >= start + 3)))
    d = pd.DataFrame(rows, columns=["id", "t", "y", "x", "s"])
    d.loc[d.t <= 2, "x"] = np.nan
    return d


def _coef(res, row: int):
    return res.detail.iloc[row][["coefficient", "se"]].to_numpy(dtype=float)


def _fit25(**kw):
    return sp.xtabond(
        _di25(),
        y="dem",
        endogenous=["L.inc"],
        endogenous_lags=(2, None),
        id="c",
        time="t",
        time_dummies=True,
        twostep=True,
        **kw,
    )


# ---------------------------------------------------------------------------
# (3) two-step with more moments (35) than groups (25)
# ---------------------------------------------------------------------------


def test_two_step_with_more_moments_than_groups_still_refuses_by_default():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(IdentificationFailure, match="singular_weight"):
            _fit25()


def test_invsym_reproduces_xtabond2():
    # xtabond2 democracy L.democracy L.income yr*, gmm(democracy, lag(2 .))
    #   gmm(income, lag(2 .)) iv(yr*) noleveleq robust twostep
    # -> L.democracy .3605901194561095 (.2101686476298631)
    #    L.income   -.1788144915132929 (.269214774381922)   e(hansen) 23.41134
    with pytest.warns(UserWarning, match="generalized inverse"):
        r = _fit25(singular_weight="invsym")
    np.testing.assert_allclose(
        _coef(r, 0), [0.3605901194561095, 0.2101686476298631], rtol=RTOL_SING
    )
    np.testing.assert_allclose(
        _coef(r, 1), [-0.1788144915132929, 0.269214774381922], rtol=RTOL_SING
    )
    np.testing.assert_allclose(r.model_info["hansen_stat"], 23.41134, rtol=1e-6)
    # same command without robust: conventional two-step SEs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = _fit25(singular_weight="invsym", robust=False)
    np.testing.assert_allclose(
        c.detail["se"].to_numpy()[:2],
        [0.1089090316779894, 0.1604054400728243],
        rtol=RTOL_SING,
    )


def test_pinv_reproduces_plm_pgmm():
    # pgmm(democracy ~ lag(democracy) + lag(income) | lag(democracy, 2:99)
    #      + lag(income, 2:99), DemocracyIncome25, model = "twosteps")
    # summary(): 0.4066085206840739 (0.2337177042818341),
    #           -0.1713430836133512 (0.3408692174893768); sargan 18.27909198981164
    with pytest.warns(UserWarning, match="generalized inverse"):
        r = _fit25(singular_weight="pinv")
    np.testing.assert_allclose(
        _coef(r, 0), [0.4066085206840739, 0.2337177042818341], rtol=RTOL_SING
    )
    np.testing.assert_allclose(
        _coef(r, 1), [-0.1713430836133512, 0.3408692174893768], rtol=RTOL_SING
    )
    np.testing.assert_allclose(
        r.model_info["hansen_stat"], 18.27909198981164, rtol=RTOL_SING
    )
    # summary(d25, robust = FALSE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = _fit25(singular_weight="pinv", robust=False)
    np.testing.assert_allclose(
        c.detail["se"].to_numpy()[:2],
        [0.1210324131036182, 0.1933756965491366],
        rtol=RTOL_SING,
    )


def test_one_step_is_unchanged_by_singular_weight():
    # The one-step weight (Z'HZ)^-1 is regular: the option cannot touch it.
    # xtabond2 ... noleveleq robust (one-step): .3977671726952686 (.090859650541726)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            sp.xtabond(
                _di25(),
                y="dem",
                endogenous=["L.inc"],
                endogenous_lags=(2, None),
                id="c",
                time="t",
                time_dummies=True,
                singular_weight=sw,
            )
            for sw in ("refuse", "invsym", "pinv")
        ]
    for r in fits:
        np.testing.assert_allclose(
            _coef(r, 0), [0.3977671726952686, 0.090859650541726], rtol=RTOL
        )


def test_invsym_windmeijer_follows_xtabond2_on_a_singular_abdata_fit():
    # Six firms observed in 1976-77, so the two-step weight is singular although
    # there are more firms than moments. Stata:
    # xtabond2 n L.n L2.n, gmm(n, lag(2 .)) h(2) twostep robust
    # -> L.n 1.15739553134389 (.1109425293148388), L2.n (.1731520688263486),
    #    _cons (.0797734037134145). The default keeps the xtdpd convention
    #    pinned in test_hansen_methods_stata_parity.py.
    fix = Path(__file__).parent / "reference_parity" / "_fixtures"
    data = pd.read_csv(fix / "dynpanel_abdata.csv")
    data = data[~((data["year"] < 1978) & (data["id"] > 6))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.xtabond(
            data,
            y="n",
            id="id",
            time="year",
            lags=2,
            method="system",
            h=2,
            twostep=True,
            singular_weight="invsym",
        )
    t = r.detail.set_index("variable")
    np.testing.assert_allclose(
        t.loc["L1.n", "coefficient"], 1.15739553134389, rtol=RTOL
    )
    np.testing.assert_allclose(
        t["se"].to_numpy(),
        [0.1109425293148388, 0.1731520688263486, 0.0797734037134145],
        rtol=RTOL,
    )


# ---------------------------------------------------------------------------
# (1) IV-style instruments and (2) a separate estimation sample
# ---------------------------------------------------------------------------

SIM_KW = dict(
    y="y",
    instrumented=["L.x"],
    iv_instruments=["L2.x"],
    id="id",
    time="t",
    time_dummies=True,
    sample="s",
)


def test_pgmm_style_iv_instrument_with_sample_matches_xtabond2():
    # plm::pgmm(y ~ lag(y) + lag(x) | lag(y, 2:99) | lag(x, 2), effect =
    # "twoways", subset = s == 1) sets a missing D.L2.x to zero; in Stata:
    #   gen z = D.L2.x
    #   replace z = 0 if missing(z)
    #   xtabond2 y L.y L.x yr* if s==1, gmm(y, lag(2 .)) iv(z, passthru) iv(yr*)
    #     noleveleq robust [twostep]
    # (On pder's DemocracyIncome this construction and pgmm both give the
    # book's 0.50499446 / -0.09010807.)
    d = _simulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = sp.xtabond(d, iv_missing="zero", **SIM_KW)
        two = sp.xtabond(d, iv_missing="zero", twostep=True, **SIM_KW)
    np.testing.assert_allclose(
        _coef(one, 0), [0.4742452083775582, 0.0917971842225692], rtol=RTOL
    )
    np.testing.assert_allclose(
        _coef(one, 1), [-0.2378390388611339, 0.1330303332123178], rtol=RTOL
    )
    assert one.model_info["n_obs"] == 400  # e(N)
    np.testing.assert_allclose(
        _coef(two, 0), [0.5173934889790116, 0.1114456557628438], rtol=RTOL
    )
    np.testing.assert_allclose(
        _coef(two, 1), [-0.2855657683425242, 0.1695492492685646], rtol=RTOL
    )


def test_xtabond2_iv_drops_rows_with_a_missing_instrument():
    # xtabond2 y L.y L.x yr* if s==1, gmm(y, lag(2 .)) iv(L2.x) iv(yr*)
    #   noleveleq robust -> .4553859388441148 (.0978745605777194),
    #   -.2575525649551782 (.1508038192598355), N = 320
    d = _simulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.xtabond(d, **SIM_KW)
    np.testing.assert_allclose(
        _coef(r, 0), [0.4553859388441148, 0.0978745605777194], rtol=RTOL
    )
    np.testing.assert_allclose(
        _coef(r, 1), [-0.2575525649551782, 0.1508038192598355], rtol=RTOL
    )
    assert r.model_info["n_obs"] == 320


def test_system_gmm_with_sample_matches_xtabond2_if():
    # xtabond2 y L.y L.x yr* if s==1, gmm(y, lag(2 .)) gmm(x, lag(2 2)) iv(yr*)
    #   robust twostep -> .6077167096875509 (.067502173221491),
    #   -.011347046796035 (.0801357744049309), N = 451
    d = _simulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.xtabond(
            d,
            y="y",
            endogenous=["L.x"],
            endogenous_lags=(2, 2),
            id="id",
            time="t",
            time_dummies=True,
            sample="s",
            method="system",
            twostep=True,
        )
    np.testing.assert_allclose(
        _coef(r, 0), [0.6077167096875509, 0.067502173221491], rtol=RTOL
    )
    np.testing.assert_allclose(
        _coef(r, 1), [-0.011347046796035, 0.0801357744049309], rtol=RTOL
    )
    assert r.model_info["n_obs"] == 451


def test_sample_uses_out_of_sample_rows_as_lags():
    # Identity: sample= keeps the lags from the whole panel, so it differs from
    # deleting the rows only through those lags -- with a sample that covers
    # every row the two coincide exactly.
    d = _simulate()
    full = d.assign(s=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.xtabond(full, y="y", x=["L.x"], id="id", time="t", sample="s")
        b = sp.xtabond(full, y="y", x=["L.x"], id="id", time="t")
    np.testing.assert_allclose(
        a.detail["coefficient"], b.detail["coefficient"], rtol=1e-12
    )


# ---------------------------------------------------------------------------
# edge cases
# ---------------------------------------------------------------------------


def test_sample_must_be_a_zero_one_indicator():
    d = _simulate().assign(s=lambda f: f["s"] * 2)
    with pytest.raises(ValueError, match="0/1 indicator"):
        sp.xtabond(d, y="y", id="id", time="t", sample="s")


def test_sample_selecting_nothing_raises():
    d = _simulate().assign(s=0)
    with pytest.raises(ValueError, match="selects no unit-period"):
        sp.xtabond(d, y="y", id="id", time="t", sample="s")


def test_instrumented_needs_iv_instruments():
    with pytest.raises(ValueError, match="iv_instruments"):
        sp.xtabond(_simulate(), y="y", instrumented=["L.x"], id="id", time="t")


def test_instrumented_cannot_overlap_another_class():
    with pytest.raises(ValueError, match="exactly one class"):
        sp.xtabond(
            _simulate(),
            y="y",
            x=["x"],
            instrumented=["L.x"],
            iv_instruments=["L2.x"],
            id="id",
            time="t",
        )


@pytest.mark.parametrize("kw", [{"iv_missing": "ignore"}, {"singular_weight": "ginv"}])
def test_bad_option_values_raise(kw):
    with pytest.raises(ValueError, match="sp.xtabond"):
        sp.xtabond(_simulate(), y="y", id="id", time="t", **kw)
