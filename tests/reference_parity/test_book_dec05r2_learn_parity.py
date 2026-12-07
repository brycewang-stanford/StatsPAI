"""sp.lowess / sp.kmeans / sp.hclust / sp.discrim / sp.pls / sp.cv_error
against Stata 18 and R.

The data are the CSV blocks of ``tests/_book_dec05r2_learn_data.py``; Stata
read them with ``import delimited ..., asdouble`` and R with ``read.csv``.
The command that produced each reference is next to it. Stata values were
exported with ``%21.15g`` (15 significant digits), R values with
``sprintf("%.15g")`` or ``format(digits = 17)``.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_learn_data import CV_FOLDS, frame

STATA = 1e-12  # 15 significant digits exported; the arithmetic is the same
R15 = 1e-12  # sprintf("%.15g")


# ---------------------------------------------------------------- lowess
def test_lowess_stata_default_and_options():
    d = frame("LOWESS")
    cases = {
        # lowess y2 x2, nograph gen(s_def)
        (): [-0.187824752680081, -0.978555763686934, -0.736250916007599],
        # lowess y2 x2, nograph bwidth(0.3) gen(s_b3)
        (("bwidth", 0.3),): [
            -0.154085920298825,
            -0.909836106561474,
            -0.781189495959981,
        ],
        # lowess y2 x2, nograph bwidth(0.3) mean noweight gen(s_mn)
        (("bwidth", 0.3), ("mean", True), ("noweight", True)): [
            -0.201155555555556,
            -0.96226,
            -0.6907,
        ],
        # lowess y2 x2, nograph bwidth(0.4) noweight gen(s_nw)
        (("bwidth", 0.4), ("noweight", True)): [
            -0.20306783394803,
            -0.953271863381321,
            -0.76225237402546,
        ],
    }
    for opts, ref in cases.items():
        res = sp.lowess(d, "y2", "x2", **dict(opts))
        np.testing.assert_allclose(res.fitted.to_numpy()[:3], ref, rtol=0, atol=STATA)


def test_lowess_stata_adjust_logit_and_ties():
    d = frame("LOWESS")
    # lowess b x2, nograph bwidth(0.5) adjust gen(s_adj)
    adj = sp.lowess(d, "b", "x2", bwidth=0.5, adjust=True).fitted.to_numpy()
    np.testing.assert_allclose(
        adj[:3], [0.622546608792518, 0.974517190817028, 0.908926842468262], atol=STATA
    )
    # lowess b x2, nograph bwidth(0.5) logit gen(s_logit)
    lg = sp.lowess(d, "b", "x2", bwidth=0.5, logit=True).fitted.to_numpy()
    np.testing.assert_allclose(
        lg[:3], [0.570270900786647, 3.36729582998647, 2.62883605330989], atol=1e-11
    )
    # x has ties: lowess y x, nograph bwidth(0.3) gen(t_b3)
    tb = sp.lowess(d, "y", "x", bwidth=0.3).fitted.to_numpy()
    np.testing.assert_allclose(
        tb[:4],
        [-0.4047, -0.511341678813258, -0.743404913586679, -0.846574999995263],
        atol=STATA,
    )


def test_lowess_r_convention():
    d = frame("LOWESS")
    # lowess(d$x2, d$y2)$y  (f = 2/3, iter = 3, delta = 0.01 * diff(range(x)))
    r1 = sp.lowess(d, "y2", "x2", convention="r").table["fitted"].to_numpy()
    np.testing.assert_allclose(
        r1[[0, 1, 2, -2, -1]],
        [
            1.0293586574706115,
            1.0137557216861832,
            0.967437870242235,
            -1.1053997449189628,
            -1.1177870708427315,
        ],
        rtol=0,
        atol=1e-13,  # format(digits = 17)
    )
    # lowess(d$x, d$y)$y : x tied
    r3 = sp.lowess(d, "y", "x", convention="r").table["fitted"].to_numpy()
    np.testing.assert_allclose(
        r3[[0, 1, 2, -1]],
        [
            0.4626903846353779,
            0.4626903846353779,
            0.5445585301173083,
            -0.8366979222566185,
        ],
        atol=1e-13,
    )
    # lowess(d$x2, d$y2, f = 0.5, iter = 5, delta = 1)$y : delta interpolation
    r4 = sp.lowess(d, "y2", "x2", convention="r", bwidth=0.5, iter=5, delta=1.0).table[
        "fitted"
    ]
    np.testing.assert_allclose(
        r4.to_numpy()[[0, 1, -1]],
        [0.9898752436505792, 0.9769628076163888, -1.0531235206551397],
        atol=1e-13,
    )


# ---------------------------------------------------------------- k-means
def test_kmeans_matches_r_lloyd_and_stata_firstk():
    d = frame("CLUSTER")
    res = sp.kmeans(d, 3, start="firstk")
    # R: kmeans(d, centers = d[1:3, ], algorithm = "Lloyd", iter.max = 100)
    # Stata: cluster kmeans a b c, k(3) start(firstk)  -> the same groups
    r_cluster = [
        3, 2, 3, 3, 2, 3, 1, 3, 1, 1, 2, 3, 3, 1, 3, 3, 1, 3, 3, 1,
        2, 2, 3, 3, 2, 1, 1, 1, 3, 3, 2, 2, 2, 2, 1, 2, 1, 3, 1, 3,
    ]  # fmt: skip
    assert res.labels.tolist() == r_cluster
    assert res.tot_withinss == pytest.approx(110.617838938957, abs=1e-10)
    assert res.betweenss == pytest.approx(253.242298062543, abs=1e-10)
    np.testing.assert_allclose(
        res.centers.loc[1].to_numpy(),
        [-0.3965416666666667, 4.209708333333332, 2.264283333333333],
        atol=1e-13,
    )


def test_kmeans_stata_partition_starts():
    d = frame("CLUSTER")
    # cluster kmeans a b c, k(4) start(everykth)
    every = [4, 1, 3, 4, 3, 4, 2, 4, 2, 2, 1, 4, 3, 2, 4, 4, 2, 4, 4, 2,
             3, 1, 3, 4, 1, 2, 2, 2, 4, 4, 1, 3, 1, 1, 2, 1, 2, 4, 2, 4]  # fmt: skip
    # cluster kmeans a b c, k(4) start(segments)
    seg = [1, 4, 3, 1, 3, 1, 2, 1, 2, 2, 4, 1, 4, 2, 1, 1, 2, 1, 1, 2,
           4, 3, 3, 1, 3, 2, 2, 2, 1, 1, 4, 3, 4, 4, 2, 4, 2, 1, 2, 1]  # fmt: skip
    assert sp.kmeans(d, 4, start="everykth").labels.tolist() == every
    assert sp.kmeans(d, 4, start="segments").labels.tolist() == seg
    # kmeans(d, centers = d[c(5, 9, 20, 33), ], algorithm = "Lloyd")$tot.withinss
    given = sp.kmeans(d, 4, start=d.iloc[[4, 8, 19, 32]])
    assert given.tot_withinss == pytest.approx(92.3170522590476, abs=1e-10)


# ---------------------------------------------------------------- hclust
@pytest.mark.parametrize(
    "method, metric, ref",
    [
        # hclust(dist(d), m)$height[c(1, 2, 37, 38, 39)]
        (
            "complete",
            "euclidean",
            [
                0.334429738510199,
                0.415356966957339,
                4.56183352830855,
                6.37671302396462,
                8.27212262058536,
            ],
        ),  # noqa: E501
        (
            "single",
            "euclidean",
            [
                0.334429738510199,
                0.415356966957339,
                1.58716105357963,
                1.62687206012028,
                1.6418002344987,
            ],
        ),  # noqa: E501
        (
            "average",
            "euclidean",
            [
                0.334429738510199,
                0.415356966957339,
                3.24307510066096,
                3.69588172008854,
                5.19127155878598,
            ],
        ),  # noqa: E501
        (
            "mcquitty",
            "euclidean",
            [
                0.334429738510199,
                0.415356966957339,
                3.65971033257163,
                4.03845412423813,
                5.08499890298722,
            ],
        ),  # noqa: E501
        (
            "ward.D2",
            "euclidean",
            [
                0.334429738510199,
                0.415356966957339,
                6.55278831522633,
                11.6987162361561,
                19.1606405866879,
            ],
        ),  # noqa: E501
        # hclust(dist(d)^2, m)$height[...]
        (
            "ward.D",
            "sqeuclidean",
            [
                0.11184325,
                0.17252141,
                42.9390347041667,
                136.859961574103,
                367.130147692231,
            ],
        ),  # noqa: E501
        (
            "centroid",
            "sqeuclidean",
            [
                0.11184325,
                0.17252141,
                8.16636461266272,
                9.98389640405142,
                20.1719861369358,
            ],
        ),  # noqa: E501
        (
            "median",
            "sqeuclidean",
            [
                0.11184325,
                0.17252141,
                10.6200873050977,
                11.2521974221198,
                17.5698376158327,
            ],
        ),  # noqa: E501
        # hclust(dist(d, "manhattan"), "average"); hclust(dist(d, "maximum"))
        (
            "average",
            "manhattan",
            [0.5381, 0.6002, 4.78061333333333, 5.54555947368421, 8.41612539184953],
        ),  # noqa: E501
        ("complete", "maximum", [0.2502, 0.2936, 5.4412, 6.1847, 7.4402]),
    ],
)
def test_hclust_heights_match_r(method, metric, ref):
    res = sp.hclust(frame("CLUSTER"), method=method, metric=metric)
    got = res.height.to_numpy()[[0, 1, 36, 37, 38]]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)  # %.15g


def test_hclust_merge_and_cutree_match_r():
    d = frame("CLUSTER")
    res = sp.hclust(d, method="complete")
    # hclust(dist(d))$merge: first two and last two rows
    assert res.merge.iloc[0].tolist() == [-34, -36]
    assert res.merge.iloc[1].tolist() == [-6, -24]
    assert res.merge.iloc[-2].tolist() == [35, 36]
    assert res.merge.iloc[-1].tolist() == [37, 38]
    # cutree(hclust(dist(d)), 4)
    assert res.cut(4).tolist() == [
        1, 2, 2, 1, 2, 1, 3, 1, 3, 3, 2, 1, 2, 4, 1, 1, 4, 1, 1, 4,
        2, 2, 2, 1, 2, 4, 3, 3, 1, 1, 2, 2, 2, 2, 4, 2, 3, 1, 4, 1,
    ]  # fmt: skip
    # cutree(hclust(dist(d)^2, "centroid"), 4)
    cen = sp.hclust(d, method="centroid", metric="sqeuclidean")
    assert cen.cut(4).tolist() == [
        1, 2, 3, 3, 2, 3, 1, 3, 1, 1, 2, 3, 3, 1, 3, 3, 1, 3, 3, 1,
        2, 2, 3, 3, 2, 1, 1, 1, 3, 3, 2, 2, 2, 2, 1, 2, 1, 1, 4, 3,
    ]  # fmt: skip
    # cutree(hclust(dist(d, "manhattan"), "average"), h = 3)
    man = sp.hclust(d, method="average", metric="manhattan").cut(h=3)
    assert man.tolist() == [
        1, 2, 3, 4, 2, 4, 5, 6, 5, 5, 2, 4, 3, 7, 4, 4, 8, 4, 4, 7,
        2, 9, 3, 4, 10, 8, 11, 5, 4, 12, 2, 9, 13, 2, 8, 2, 13, 1, 14, 6,
    ]  # fmt: skip


# ---------------------------------------------------------------- discrim
X3 = ["x1", "x2", "x3"]


def test_lda_matches_stata_and_mass():
    d = frame("DISCRIM")
    res = sp.discrim(d, "g", X3, method="lda")
    # discrim lda x1 x2 x3, group(g) priors(proportional)
    # estat loadings, unstandardized  -> r(L_unstd)
    np.testing.assert_allclose(
        res.loadings["function1"].to_numpy(),
        [-0.283152615143812, -0.454992800163581, -0.785249212301572, 0.729731683579971],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res.loadings["function2"].to_numpy(),
        [
            0.935237256016788,
            0.00638129075790555,
            -0.143114122701041,
            -0.481757779500265,
        ],
        atol=1e-12,
    )
    # e(Ev)
    np.testing.assert_allclose(
        res.canonical["eigenvalue"], [1.25115998050121, 0.322070586127513], atol=1e-12
    )
    # MASS: predict(lda(g ~ x1 + x2 + x3, d))$posterior[1:5, 1]
    np.testing.assert_allclose(
        res.posterior[1].to_numpy()[:5],
        [0.630567898629303, 0.240766032544592, 0.674010734044743,
         0.925941696287493, 0.655582003358346],  # fmt: skip
        atol=R15,
    )
    # lda(..., prior = c(1, 1, 1) / 3): posterior[1:5, 2] (= Stata priors(equal))
    eq = sp.discrim(d, "g", X3, priors="equal")
    np.testing.assert_allclose(
        eq.posterior[2].to_numpy()[:5],
        [0.430398719776832, 0.244620354528967, 0.391659575535919,
         0.0856394441851725, 0.40080320062437],  # fmt: skip
        atol=R15,
    )
    # lda(..., CV = TRUE)$posterior[1:5, 1]
    np.testing.assert_allclose(
        res.loo()[1].to_numpy()[:5],
        [0.62708103092323, 0.255688759025685, 0.656283163476384,
         0.922468938870554, 0.671984168920109],  # fmt: skip
        atol=R15,
    )


def test_lda_loadings_sign_convention_on_auto():
    # sysuse auto; keep if rep78 >= 2 & !missing(rep78)
    # discrim lda mpg weight length turn, group(rep78) priors(proportional)
    # estat loadings, unstandardized  (each function: negative last coefficient)
    res = sp.discrim(frame("AUTO4"), "rep78", ["mpg", "weight", "length", "turn"])
    np.testing.assert_allclose(
        res.loadings.loc["turn"].to_numpy(),
        [-0.26100426292523, -0.352838165447488, -0.0486644303452384],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res.loadings.loc["mpg"].to_numpy(),
        [0.106026362859981, -0.143149114600457, -0.198722453541966],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res.loadings.loc["_cons"].to_numpy(),
        [-0.165007651843801, 19.0956255047108, 0.919165599515089],
        atol=1e-10,  # 15 significant digits of a constant near 19
    )
    # e(Ev)
    np.testing.assert_allclose(
        res.canonical["eigenvalue"],
        [0.491000809901667, 0.100662917733057, 0.0264523084016868],
        atol=1e-12,
    )


def test_qda_and_naive_bayes_match_r():
    d = frame("DISCRIM")
    # predict(qda(g ~ x1 + x2 + x3, d))$posterior[1:5, 1]  (= Stata discrim qda)
    q = sp.discrim(d, "g", X3, method="qda")
    np.testing.assert_allclose(
        q.posterior[1].to_numpy()[:5],
        [0.584452374006789, 0.463501890763726, 0.69509599930066,
         0.962105953364406, 0.629435063140761],  # fmt: skip
        atol=R15,
    )
    # e1071: predict(naiveBayes(g ~ ., d), d, type = "raw")[1:5, 3]
    nb = sp.discrim(d, "g", X3, method="naive_bayes")
    np.testing.assert_allclose(
        nb.posterior[3].to_numpy()[:5],
        [0.00721525607217341, 0.40608945933183, 0.0017497673857295,
         0.0637734784709486, 0.0122700704291557],  # fmt: skip
        atol=R15,
    )
    # naiveBayes(...)$tables$x2[, 2]: group standard deviations of x2
    np.testing.assert_allclose(
        nb.group_sd["x2"].to_numpy(),
        [1.41518378303641, 1.21633097227952, 2.03563293906472],
        atol=1e-13,
    )


def test_knn_matches_stata_discrim_knn():
    d = frame("KNN")
    # discrim knn u v, group(g) k(4) priors(equal); predict ep1 ep2, pr;
    # predict ec, class  -> one tie, left missing (ties(missing))
    with pytest.warns(UserWarning, match="1 rows are tied"):
        res = sp.discrim(d, "g", ["u", "v"], method="knn", k=4, priors="equal")
    assert int(res.predicted.isna().sum()) == 1
    # discrim knn u v, group(g) k(5) priors(proportional): no ties
    k5 = sp.discrim(d, "g", ["u", "v"], method="knn", k=5)
    assert int(k5.predicted.isna().sum()) == 0


# ---------------------------------------------------------------- pls
def test_pls_matches_r_plsr():
    d = frame("PLS")
    xs = list("abcde")
    res = sp.pls(d, "y", xs, 4, foldid="fold")
    sd = d[xs].std(ddof=1).to_numpy()
    # coef(plsr(y ~ a + b + c + d + e, ncomp = 4, data = d, scale = TRUE),
    #      ncomp = 1:4, intercept = TRUE): coefficients of the scaled X
    r_scaled_4 = [0.8829261224714684, -1.1148122592901786, 0.0855680196827720,
                  0.9537829474610994, 0.3180643517446312]  # fmt: skip
    np.testing.assert_allclose(
        res.coefficients["4 comps"].to_numpy() * sd, r_scaled_4, atol=1e-13
    )
    np.testing.assert_allclose(
        res.intercept.to_numpy(),
        [-0.1099118501744853, -0.0380944317732998, -0.0246388935222437,
         -0.0202538068429446],  # fmt: skip
        atol=1e-13,
    )
    # explvar(fit) / 100 and R2(fit, estimate = "train")
    np.testing.assert_allclose(
        res.explained["x_var"],
        [0.310715081164458, 0.231688717073506, 0.0838761759263058, 0.153057300590233],
        atol=R15,
    )
    np.testing.assert_allclose(
        res.explained["y_cumulative"],
        [0.724981190596782, 0.788149935127606, 0.789775581597984, 0.79004880146174],
        atol=R15,
    )
    # RMSEP(plsr(..., validation = "CV", segments = <the fold column>), "CV")
    # rows 1-4 components (row 0: R reports the leave-one-out value)
    np.testing.assert_allclose(
        res.cv["RMSEP"].to_numpy()[1:],
        [1.17983954023033, 1.06648584242814, 1.07649810955682, 1.08540864443496],
        atol=R15,
    )


def test_pls_unscaled_consecutive_folds_match_r():
    d = frame("PLS")
    # plsr(..., ncomp = 3, scale = FALSE, validation = "CV", segments = 6,
    #      segment.type = "consecutive")
    res = sp.pls(d, "y", list("abcde"), 3, scale=False, n_folds=6)
    np.testing.assert_allclose(
        res.cv["RMSEP"].to_numpy()[1:],
        [1.50414819090188, 1.16038183491725, 1.09910484510576],
        atol=R15,
    )
    np.testing.assert_allclose(
        res.coefficients["3 comps"].to_numpy(),
        [0.5566695518666963, -0.5806302283096901, 0.0361741488913997,
         0.2775412103478200, 0.5074064698370390],  # fmt: skip
        atol=1e-13,
    )


# ---------------------------------------------------------------- cv_error
def test_cv_error_matches_boot_cv_glm():
    d = frame("CV")
    # cv.glm(d, glm(y ~ x, data = d))$delta
    a = sp.cv_error("y ~ x", d)
    assert a.mse == pytest.approx(12.5116087535963, abs=1e-11)
    assert a.mse_adjusted == pytest.approx(12.508408935961, abs=1e-11)
    # cv.glm(d, glm(y ~ poly(x, 2) + g, data = d))$delta
    b = sp.cv_error("y ~ poly(x, 2) + C(g)", d)
    assert b.mse == pytest.approx(7.52719563116022, abs=1e-11)
    assert b.mse_adjusted == pytest.approx(7.52298952920458, abs=1e-11)
    # set.seed(7); cv.glm(d, glm(y ~ poly(x, 2) + g, data = d), K = 5)$delta
    c = sp.cv_error("y ~ poly(x, 2) + C(g)", d, foldid=CV_FOLDS)
    assert c.mse == pytest.approx(7.11783274384355, abs=1e-11)
    assert c.mse_adjusted == pytest.approx(7.07349384552029, abs=1e-11)
