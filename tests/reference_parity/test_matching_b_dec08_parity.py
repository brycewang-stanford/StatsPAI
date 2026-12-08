"""Reference values for the 2026-12-08 matching additions.

* ``sp.full_match(min_controls=, max_controls=, omit_fraction=, distance=<matrix>)``
  against R ``optmatch`` 0.10.8 ``fullmatch`` / ``pairmatch`` on an integer
  distance matrix (integer storage, so optmatch solves the problem exactly
  instead of rounding to its tolerance).
* ``sp.match_distance`` against ``DOS2`` 0.5.2 ``mahal`` / ``smahal`` /
  ``addcaliper`` / ``addalmostexact``.
* ``sp.trimming(method='crump').attrs['alpha']`` against R ``PSweight``
  ``PStrim(optimal = TRUE)$delta``.
* ``sp.ps_select`` and ``sp.ps_blocks`` against a Stata 18 loop of ``logit``
  and a Mata implementation of the splitting rule.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# R: D <- as.matrix(read.csv("dmat.csv", header = FALSE)); storage.mode(D) <- "integer"
# with dmat.csv written from exactly this matrix.
D = np.random.default_rng(20261208).integers(1, 1000, size=(12, 40)).astype(float)
FRAME = pd.DataFrame({"z": [1] * 12 + [0] * 40, "y": np.arange(52.0)})


def _structure(fit):
    sub = fit.subclass.dropna().astype(int)
    z = FRAME.loc[sub.index, "z"]
    counts = {}
    for _, g in z.groupby(sub):
        key = f"{int(g.sum())}:{int((1 - g).sum())}"
        counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.mark.parametrize(
    "kwargs, total, n_matched",
    [
        # fullmatch(D, min.controls = 1, max.controls = 4)
        (dict(min_controls=1, max_controls=4), 3797, 52),
        # fullmatch(D, min.controls = 2, max.controls = 4)
        (dict(min_controls=2, max_controls=4), 3808, 52),
        # fullmatch(D, min.controls = 1.33, max.controls = 5.32)  (-> 1 and 6)
        (dict(min_controls=1.33, max_controls=5.32), 3559, 52),
        # fullmatch(D, min.controls = 1, max.controls = 3, omit.fraction = 0.25)
        (dict(min_controls=1, max_controls=3, omit_fraction=0.25), 1712, 42),
    ],
)
def test_full_match_limits_match_optmatch(kwargs, total, n_matched):
    fit = sp.full_match(FRAME, "y", "z", distance=D, **kwargs)
    # integer distances: the optimum is exact on both sides
    assert fit.total_distance == pytest.approx(total, abs=1e-9)
    assert fit.n_treated + fit.n_control == n_matched


def test_full_match_structure_matches_optmatch():
    # stratumStructure(fullmatch(D, min.controls = 1, max.controls = 4)):
    # 1:1 x1, 1:3 x5, 1:4 x6
    fit = sp.full_match(FRAME, "y", "z", distance=D, min_controls=1, max_controls=4)
    assert _structure(fit) == {"1:1": 1, "1:3": 5, "1:4": 6}


@pytest.mark.parametrize(
    "kwargs, total, n_matched",
    [
        # fullmatch(D, min.controls = 0.5, max.controls = 3): 36 < 40 controls,
        # optmatch's recovery leaves 11 controls out
        (dict(min_controls=0.5, max_controls=3), 1571, 41),
        # fullmatch(D, max.controls = 2): 18 controls left out
        (dict(max_controls=2), 951, 34),
    ],
)
def test_full_match_recovery_matches_optmatch(kwargs, total, n_matched):
    with pytest.warns(RuntimeWarning, match="left out, as optmatch does"):
        fit = sp.full_match(FRAME, "y", "z", distance=D, **kwargs)
    assert fit.total_distance == pytest.approx(total, abs=1e-9)
    assert fit.n_treated + fit.n_control == n_matched


def test_full_match_transposed_limits_match_optmatch():
    # D2 <- t(D); fullmatch(D2, min.controls = 0.2, max.controls = 0.5)
    # total 3659, structure 5:1 x3, 4:1 x2, 3:1 x3, 2:1 x4
    frame = pd.DataFrame({"z": [1] * 40 + [0] * 12, "y": np.arange(52.0)})
    fit = sp.full_match(
        frame, "y", "z", distance=D.T, min_controls=0.2, max_controls=0.5
    )
    assert fit.total_distance == pytest.approx(3659, abs=1e-9)
    sub = fit.subclass.astype(int)
    sizes = frame["z"].groupby(sub).agg(["sum", "size"])
    got = sorted(zip(sizes["sum"], sizes["size"] - sizes["sum"]))
    assert got == sorted([(5, 1)] * 3 + [(4, 1)] * 2 + [(3, 1)] * 3 + [(2, 1)] * 4)


def test_unrestricted_full_match_on_matrix_matches_optmatch():
    # sum(unlist(matched.distances(fullmatch(D), D))) = 3548
    fit = sp.full_match(FRAME, "y", "z", distance=D)
    assert fit.total_distance == pytest.approx(3548, abs=1e-9)


def test_optimal_match_matrix_matches_pairmatch():
    # sum(unlist(matched.distances(pairmatch(D, controls = 1), D))) = 313
    fit = sp.optimal_match(FRAME, "z", "y", distance=D)
    assert fit.distances.sum() == pytest.approx(313, abs=1e-9)


# --------------------------------------------------------------------------
# DOS2 distance builders
# --------------------------------------------------------------------------

DOS = pd.DataFrame(
    {
        "x1": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8],
        "x2": [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
        "p": [0.62, 0.31, 0.55, 0.20, 0.71, 0.48, 0.15, 0.66, 0.39, 0.27, 0.58, 0.44],
        "f": list("abababaabbab"),
        "z": [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    },
    index=range(1, 13),
)
MAHAL = {"type": "mahalanobis", "on": ["x1", "x2"], "rank": False}
# R (DOS2 0.5.2): rows 1 and 4 of mahal(z, X), smahal(z, X),
# addcaliper(mahal(z, X), z, p, caliper = .5, penalty = 1000),
# addalmostexact(mahal(z, X), z, f, mult = 10), printed with %.15g
DOS_REF = {
    "mahal": (
        [
            4.28930817610063,
            0.622641509433962,
            5.60377358490566,
            0.155660377358491,
            4.28930817610063,
            0.0,
            4.28930817610063,
            3.89150943396226,
        ],
        [
            3.89150943396226,
            7.55817610062893,
            5.06761006289308,
            6.15723270440252,
            0.155660377358491,
            5.06761006289308,
            0.155660377358491,
            4.28930817610063,
        ],
    ),
    "smahal": (
        [
            3.85674201959056,
            0.702765512433186,
            4.39228445270741,
            0.175691378108296,
            3.36753713021585,
            0.0,
            3.36753713021585,
            3.29909365558912,
        ],
        [
            5.64164536369974,
            7.48111645072937,
            3.35201191576391,
            5.83709610565595,
            0.312340227748082,
            4.54445851679913,
            0.312340227748082,
            3.00345192581131,
        ],
    ),
    "addcaliper": (
        [
            221.79033193279,
            328.123665266123,
            53.1047973415947,
            377.656684134048,
            141.79033193279,
            257.501023756689,
            4.28930817610063,
            91.3925331906513,
        ],
        [
            261.392533190651,
            375.059199857318,
            92.5686338195822,
            423.658256461092,
            177.656684134048,
            302.568633819582,
            0.155660377358491,
            131.79033193279,
        ],
    ),
    "addalmostexact": (
        [
            79.8710691823899,
            76.2044025157233,
            81.185534591195,
            0.155660377358491,
            79.8710691823899,
            75.5817610062893,
            4.28930817610063,
            79.4732704402516,
        ],
        [
            79.4732704402516,
            83.1399371069182,
            80.6493710691824,
            6.15723270440252,
            75.7374213836478,
            80.6493710691824,
            0.155660377358491,
            79.8710691823899,
        ],
    ),
}
DOS_TERMS = {
    "mahal": [MAHAL],
    "smahal": [{"type": "mahalanobis", "on": ["x1", "x2"]}],
    "addcaliper": [
        MAHAL,
        {"type": "caliper", "on": "p", "sd": 0.5, "linear": True, "penalty": 1000},
    ],
    "addalmostexact": [MAHAL, {"type": "near_exact", "on": "f", "mult": 10}],
}


@pytest.mark.parametrize("name", sorted(DOS_REF))
def test_match_distance_matches_dos2(name):
    D_ = sp.match_distance(DOS, "z", DOS_TERMS[name])
    assert list(D_.index) == [1, 3, 5, 8]
    assert list(D_.columns) == [2, 4, 6, 7, 9, 10, 11, 12]
    first, fourth = DOS_REF[name]
    # R printed to 15 significant digits
    np.testing.assert_allclose(D_.iloc[0].to_numpy(), first, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(D_.iloc[3].to_numpy(), fourth, rtol=1e-13, atol=1e-13)


# --------------------------------------------------------------------------
# Crump trimming threshold
# --------------------------------------------------------------------------


def test_trimming_alpha_matches_psweight():
    # R PSweight 2.1.2: PStrim(data = d, zname = "treat",
    #   ps.estimate = cbind(1 - ps, ps), optimal = TRUE)$delta
    # = 0.0755585566490443; trim_sum: 192 controls and 158 treated remain.
    df = sp.datasets.nsw_dw(simulated=False)
    cov = [
        "age",
        "education",
        "black",
        "hispanic",
        "married",
        "nodegree",
        "re74",
        "re75",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.trimming(df, "treat", cov, method="crump")
    # the score is our logit fit, passed to PSweight; printed to 15 digits
    assert out.attrs["alpha"] == pytest.approx(0.0755585566490443, rel=1e-12)
    assert out.attrs["n_kept"] == 350 and int(out["treat"].sum()) == 158


# --------------------------------------------------------------------------
# Imbens-Rubin specification search and blocking
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lalonde():
    df = sp.datasets.nsw_lalonde()
    df["u74"] = (df["re74"] == 0).astype(int)
    df["u75"] = (df["re75"] == 0).astype(int)
    sel = sp.ps_select(
        df,
        "treat",
        basic=["re74", "re75", "u74", "u75"],
        candidates=["age", "educ", "black", "hispanic", "married", "nodegree"],
    )
    return df, sel


def test_ps_select_matches_stata_loop(lalonde):
    # Stata 18: forward selection with `quietly logit` and
    # LR = 2 * (e(ll) - ll_base), thresholds 1 and 2.71, second-order terms
    # generated as squares (more than two values) and non-constant products.
    _, sel = lalonde
    assert sel.linear_terms == [
        "re74",
        "re75",
        "u74",
        "u75",
        "black",
        "married",
        "hispanic",
        "educ",
        "nodegree",
    ]
    assert sel.quadratic_terms == ["u74_x_u75", "re75_x_u74", "educ_sq", "re74_x_black"]
    stata_lr = [
        159.0031587165,
        10.5739713184,
        4.2527175229,
        1.5814721907,
        1.9700547582,
        0.0354189294,
        13.4902615240,
        9.1582347318,
        8.6702004774,
        4.4604436304,
        2.3722351112,
    ]
    # Stata printed %18.10f
    np.testing.assert_allclose(sel.path["lr"], stata_lr, atol=2e-9)
    assert sel.path["entered"].tolist() == [True] * 5 + [False] + [True] * 4 + [False]
    # di %20.12f e(ll)
    assert sel.loglik == pytest.approx(-210.227803021253, abs=1e-9)
    # matrix list e(b), format(%20.0g); both stop at their own tolerance
    b = sel.model.params
    assert b["educ_sq"] == pytest.approx(-0.043614077276570018, rel=1e-6)
    assert b["u74_x_u75"] == pytest.approx(4.09952527373472986, rel=1e-6)
    assert b["Intercept"] == pytest.approx(-6.88931700561065519, rel=1e-6)


def test_ps_blocks_match_stata(lalonde):
    # Mata implementation of the rule (t > 1.96, 3 treated, 3 controls and
    # K + 2 = 15 units per half), on the untrimmed sample: tab bid treat
    df, sel = lalonde
    res = sp.ps_blocks(df, "treat", sel)
    assert res.table[["n_treated", "n_control"]].values.tolist() == [
        [10, 297],
        [4, 34],
        [12, 26],
        [39, 38],
        [120, 34],
    ]
    # list bid lmin: -8.1052767, -1.8112234, -1.4777598, -.57673148, .35175592
    # (the two logit fits stop at their own tolerance, about 1e-8 relative
    # in the coefficients, which moves the far tail of the log-odds by 3e-6)
    np.testing.assert_allclose(
        res.table["score_min"],
        [-8.1052767, -1.8112234, -1.4777598, -0.57673148, 0.35175592],
        rtol=1e-6,
    )
    # trimmed at the Crump alpha (keep if ps >= 0.09108774223414962 & ...):
    tr = sp.trimming(df, "treat", [], ps=sel.pscore)
    assert tr.attrs["alpha"] == pytest.approx(0.09108774223414962, rel=1e-9)
    res2 = sp.ps_blocks(
        tr, "treat", sel.pscore.loc[tr.index].to_numpy(), n_min=len(sel.terms) + 2
    )
    assert res2.table[["n_treated", "n_control"]].values.tolist() == [
        [13, 64],
        [37, 48],
        [125, 37],
    ]


def test_ps_blocks_ties_one_ulp_apart_stay_together(lalonde):
    # Units with the same covariates share a score in exact arithmetic; a
    # BLAS may leave them an ulp apart (seen on Linux). The trimmed sample
    # splits at such a tie, so an ulp must not move a unit between blocks.
    df, sel = lalonde
    tr = sp.trimming(df, "treat", [], ps=sel.pscore)
    s = sel.pscore.loc[tr.index].to_numpy().copy()
    want = [[13, 64], [37, 48], [125, 37]]
    rng = np.random.default_rng(0)
    for _ in range(5):
        bumped = s.copy()
        flip = rng.uniform(size=s.size) < 0.5
        bumped[flip] = np.nextafter(bumped[flip], 1.0)
        res = sp.ps_blocks(tr, "treat", bumped, n_min=len(sel.terms) + 2)
        assert res.table[["n_treated", "n_control"]].values.tolist() == want
