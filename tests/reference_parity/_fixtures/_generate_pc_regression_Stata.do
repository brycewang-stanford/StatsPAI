* ---------------------------------------------------------------------------
* Stata 18 references of the 2026-12-20 regression parity round.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_pc_regression_Stata.do
*
* from the repository root (or pass the fixtures directory as the first
* argument). Reads the pc_regression_*.csv files written by
* _generate_pc_regression_data.py and dynamic_modelling.csv, and writes pc_regression_Stata.csv: one "key,value" line per number, values
* as %23.16e (17 significant digits). Official Stata commands only; nothing
* is installed.
*
* Conventions pinned here
* -----------------------
* * Maximum-likelihood fits use tolerance(1e-12) ltolerance(1e-14)
*   nrtolerance(1e-12), so that what is left between Stata's optimum and
*   StatsPAI's is rounding and not Stata's default stopping rule.
* * rreg: tune(7) is the biweight constant 4.685; tune(t) is 4.685 * t / 7.
* * cfregress is not in Stata 18.0 (-which cfregress- fails; it arrived
*   later). The control-function estimator is written out as the stacked
*   just-identified GMM system it is defined by and solved by
*   -gmm, onestep-; the cluster variance carries no G/(G-1) factor.
* * rolling: -rolling _b _se, window(w)- over a tsset series; the window
*   [start, end] is in units of t. rolling keeps its results as float
*   unless saving(, double) is given (-set type double- does not reach it).
* ---------------------------------------------------------------------------
version 18
set more off
set type double
args fix
if "`fix'" == "" local fix "tests/reference_parity/_fixtures"

capture file close fh
file open fh using "`fix'/pc_regression_Stata.csv", write replace text
file write fh "key,value" _n

capture program drop put
program define put
    args key val
    file write fh "`key'," %23.16e (`val') _n
end

capture program drop putbse
program define putbse
    * coefficients and standard errors of the last estimation, by position
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local k = colsof(`b')
    forvalues j = 1/`k' {
        put `key'.b.`j' `b'[1,`j']
        put `key'.se.`j' sqrt(`V'[`j',`j'])
    }
end

capture program drop putmat
program define putmat
    args key m
    local r = rowsof(`m')
    local c = colsof(`m')
    forvalues i = 1/`r' {
        forvalues j = 1/`c' {
            put `key'.`i'.`j' `m'[`i',`j']
        }
    }
end

capture program drop putvar
program define putvar
    args key v
    forvalues i = 1/`=_N' {
        put `key'.`i' `v'[`i']
    }
end

put meta.stata_version c(stata_version)

local ml "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"

* ============================================================== ldv data
import delimited "`fix'/pc_regression_ldv.csv", clear asdouble

* ---- hetprobit
hetprobit yb x1 x2, het(z) `ml'
putbse hetprobit.oim
put hetprobit.oim.ll e(ll)
put hetprobit.oim.chi2_c e(chi2_c)
put hetprobit.oim.p_c e(p_c)
put hetprobit.oim.chi2 e(chi2)
hetprobit yb x1 x2, het(z) vce(robust) `ml'
putbse hetprobit.robust
put hetprobit.robust.chi2_c e(chi2_c)
hetprobit yb x1 x2, het(z) vce(cluster g) `ml'
putbse hetprobit.cluster
hetprobit yb x1, het(z x2) `ml'
putbse hetprobit.two_het
put hetprobit.two_het.ll e(ll)
put hetprobit.two_het.chi2_c e(chi2_c)

* ---- hetregress
hetregress y x1 x2, het(z) `ml'
putbse hetregress.ml
put hetregress.ml.ll e(ll)
put hetregress.ml.chi2_c e(chi2_c)
put hetregress.ml.p_c e(p_c)
hetregress y x1 x2, het(z) vce(robust) `ml'
putbse hetregress.robust
hetregress y x1 x2, het(z) vce(cluster g) `ml'
putbse hetregress.cluster
hetregress y x1 x2, het(z) twostep
putbse hetregress.twostep
put hetregress.twostep.chi2_c e(chi2_c)
put hetregress.twostep.p_c e(p_c)
hetregress y x1, het(z x2) twostep
putbse hetregress.twostep2
hetregress y x1, het(z x2) `ml'
putbse hetregress.ml2
put hetregress.ml2.ll e(ll)

* ---- rreg
rreg y x1 x2, genwt(w)
putbse rreg.default
quietly summarize w
put rreg.default.sum_w r(sum)
put rreg.default.rmse e(rmse)
put rreg.default.F e(F)
putvar rreg.default.w w
rreg y x1 x2, genwt(w5) tune(5)
putbse rreg.tune5
quietly summarize w5
put rreg.tune5.sum_w r(sum)
rreg y x1 x2 z, genwt(w3) tolerance(1e-6)
putbse rreg.tol
quietly summarize w3
put rreg.tol.sum_w r(sum)

* ---- tpoisson
tpoisson cnt x1 x2 if cnt > 0, ll(0) `ml'
putbse tpoisson.ll0
put tpoisson.ll0.ll e(ll)
put tpoisson.ll0.N e(N)
tpoisson cnt x1 x2 if cnt > 0, ll(0) vce(robust) `ml'
putbse tpoisson.ll0_robust
tpoisson cnt x1 x2 if cnt > 0, ll(0) vce(cluster g) `ml'
putbse tpoisson.ll0_cluster
tpoisson cnt x1 x2 if cnt > 0 & cnt < 6, ll(0) ul(6) `ml'
putbse tpoisson.ll0_ul6
put tpoisson.ll0_ul6.ll e(ll)
tpoisson cnt x1 x2 if cnt > 1, ll(1) `ml'
putbse tpoisson.ll1
put tpoisson.ll1.ll e(ll)
tpoisson cnt x1 x2 if cnt < 5, ul(5) `ml'
putbse tpoisson.ul5
put tpoisson.ul5.ll e(ll)

* ---- tnbreg
tnbreg cnt x1 x2 if cnt > 0, ll(0) `ml'
putbse tnbreg.ll0
put tnbreg.ll0.ll e(ll)
put tnbreg.ll0.chi2_c e(chi2_c)
put tnbreg.ll0.alpha e(alpha)
tnbreg cnt x1 x2 if cnt > 0, ll(0) vce(robust) `ml'
putbse tnbreg.ll0_robust
tnbreg cnt x1 x2 if cnt > 0, ll(0) vce(cluster g) `ml'
putbse tnbreg.ll0_cluster
tnbreg cnt x1 x2 if cnt > 0, ll(0) dispersion(constant) `ml'
putbse tnbreg.ll0_constant
put tnbreg.ll0_constant.ll e(ll)
put tnbreg.ll0_constant.chi2_c e(chi2_c)
* ll(1) on the 107 rows above 1: Stata's default optimiser walks along a
* ridge to alpha = exp(20) and stops at a lower likelihood; -difficult-
* reaches the maximum. Both are recorded. Stata differentiates this
* likelihood numerically, so its standard errors move in the fourth digit
* with the path taken: a second fit restarted from the first one's e(b) is
* recorded to show that spread.
tnbreg cnt x1 x2 if cnt > 1, ll(1) `ml'
put tnbreg.ll1_default.ll e(ll)
put tnbreg.ll1_default.lnalpha _b[/lnalpha]
tnbreg cnt x1 x2 if cnt > 1, ll(1) difficult `ml'
putbse tnbreg.ll1
put tnbreg.ll1.ll e(ll)
matrix b0 = e(b)
tnbreg cnt x1 x2 if cnt > 1, ll(1) from(b0) `ml'
putbse tnbreg.ll1_restart
put tnbreg.ll1_restart.ll e(ll)

* ---- mlexp: the normal linear model, four variance estimators
local nll "(ln(normalden(y, {xb: x1 x2 _cons}, exp({lnsig}))))"
mlexp `nll', `ml'
putbse mlexp.oim
put mlexp.oim.ll e(ll)
mlexp `nll', vce(opg) `ml'
putbse mlexp.opg
mlexp `nll', vce(robust) `ml'
putbse mlexp.robust
mlexp `nll', vce(cluster g) `ml'
putbse mlexp.cluster
* a Weibull proportional-hazards likelihood without censoring
mlexp ({b: x1 _cons} + {lnp} + (exp({lnp}) - 1) * ln(t) - exp({b:}) * t^exp({lnp})), `ml'
putbse mlexp.weibull
put mlexp.weibull.ll e(ll)

* ==================================================== fractional polynomials
import delimited "`fix'/pc_regression_fp.csv", clear asdouble
capture program drop putfp
program define putfp
    args key
    tempname m
    putbse `key'
    matrix `m' = e(fp_fp)
    putmat `key'.powers `m'
    matrix `m' = e(fp_compare)
    putmat `key'.compare `m'
    matrix `m' = e(fp_compare_stat)
    putmat `key'.compare_stat `m'
    matrix `m' = e(fp_compare_df1)
    putmat `key'.compare_df1 `m'
    matrix `m' = e(fp_compare_fp)
    putmat `key'.compare_fp `m'
    put `key'.df2 e(fp_compare_df2)
    put `key'.scale_a e(fp_scale_a)
    put `key'.scale_b e(fp_scale_b)
    put `key'.center_mean e(fp_center_mean)
    put `key'.rss e(rss)
end
fp <z>, replace: regress yy <z> x1
matrix list e(fp_compare)
matrix list e(fp_compare_stat)
matrix list e(fp_compare_fp)
putfp fp.d2
fp <z>, replace dimension(1): regress yy <z> x1
putfp fp.d1
fp <z>, replace dimension(3): regress yy <z> x1
putfp fp.d3
fp <z>, replace scale center: regress yy <z> x1
putfp fp.scale_center
* a user-chosen set of candidate powers
fp <z>, replace powers(-1 0 2): regress yy <z> x1
putfp fp.powers

* ============================================================ cfregress
import delimited "`fix'/pc_regression_cf.csv", clear asdouble
* The control-function estimator is OLS of y on (x, d, v) with v the
* first-stage residuals. Its moments: W_j'v_j = 0 for each first stage,
* (x, d, 1)'u = 0 and v_j'u = 0 for the outcome equation, where both v_j
* and u depend on the first-stage coefficients. gmm instruments must be
* variables, so the last two moments are written as equations whose
* "residual" is the product v_j * u and whose only instrument is the
* constant.
local u0 "(y - {b: x d1 d2 _cons} - {r1}*(d1 - {p1:}) - {r2}*(d2 - {p2:}))"
local u "(y - {b:} - {r1}*(d1 - {p1:}) - {r2}*(d2 - {p2:}))"
local sys "(e1: d1 - {p1: x z1 z2 _cons}) (e2: d2 - {p2: x z3 _cons}) (e3: `u0') (e4: (d1 - {p1:}) * `u') (e5: (d2 - {p2:}) * `u')"
local ins "instruments(e1: x z1 z2) instruments(e2: x z3) instruments(e3: x d1 d2)"
local opt "onestep winitial(identity) conv_ptol(1e-12) conv_vtol(1e-12)"
gmm `sys', `ins' `opt' vce(robust)
putbse cf.robust
put cf.robust.N e(N)
test _b[/r1] = 0, notest
test _b[/r2] = 0, accumulate
put cf.robust.exog_chi2 r(chi2)
put cf.robust.exog_p r(p)
gmm `sys', `ins' `opt' vce(cluster cl)
putbse cf.cluster
test _b[/r1] = 0, notest
test _b[/r2] = 0, accumulate
put cf.cluster.exog_chi2 r(chi2)
put cf.cluster.exog_p r(p)
* one endogenous regressor, two instruments
gmm (e1: d1 - {q1: x z1 z2 _cons}) ///
    (e3: y - {c: x d1 _cons} - {s1}*(d1 - {q1:})) ///
    (e4: (d1 - {q1:}) * (y - {c:} - {s1}*(d1 - {q1:}))), ///
    instruments(e1: x z1 z2) instruments(e3: x d1) `opt' vce(robust)
putbse cf.one
test _b[/s1] = 0
put cf.one.exog_chi2 r(chi2)
* the coefficients of the outcome equation are those of 2SLS when every
* endogenous regressor has the same instruments: the one-regressor system
ivregress 2sls y x (d1 = z1 z2)
putbse cf.one_ivregress

* ================================================================ kmeans
import delimited "`fix'/pc_regression_cluster.csv", clear asdouble
foreach s in firstk lastk everykth segments {
    foreach k in 3 4 {
        cluster kmeans a b c, k(`k') start(`s') name(km_`s'_`k')
        putvar kmeans.`s'.`k' km_`s'_`k'
    }
}
cluster kmeans a b c, k(3) start(firstk) measure(L2squared) name(km_sq)
putvar kmeans.firstk_L2squared.3 km_sq

* =============================================================== discrim
import delimited "`fix'/pc_regression_discrim.csv", clear asdouble
discrim lda x1 x2 x3, group(g) priors(proportional)
matrix Ev = e(Ev)
putmat discrim.lda.Ev Ev
estat loadings, unstandardized
matrix L = r(L_unstd)
putmat discrim.lda.L_unstd L
estat loadings, standardized
matrix L = r(L_std)
putmat discrim.lda.L_std L
predict double p1 p2 p3, pr
predict double q1 q2 q3, loopr
predict cls, classification
forvalues j = 1/3 {
    putvar discrim.lda.pr`j' p`j'
    putvar discrim.lda.loopr`j' q`j'
}
putvar discrim.lda.class cls
drop p1 p2 p3 q1 q2 q3 cls
discrim lda x1 x2 x3, group(g) priors(equal)
predict double p1 p2 p3, pr
forvalues j = 1/3 {
    putvar discrim.lda_equal.pr`j' p`j'
}
drop p1 p2 p3
discrim qda x1 x2 x3, group(g) priors(proportional)
predict double p1 p2 p3, pr
predict double q1 q2 q3, loopr
forvalues j = 1/3 {
    putvar discrim.qda.pr`j' p`j'
    putvar discrim.qda.loopr`j' q`j'
}

import delimited "`fix'/pc_regression_knn.csv", clear asdouble
discrim knn u v, group(g) k(4) priors(equal)
predict double p1 p2, pr
predict cls, classification
putvar discrim.knn4_equal.pr1 p1
putvar discrim.knn4_equal.pr2 p2
putvar discrim.knn4_equal.class cls
drop p1 p2 cls
discrim knn u v, group(g) k(5) priors(proportional)
predict double p1 p2, pr
predict cls, classification
putvar discrim.knn5.pr1 p1
putvar discrim.knn5.pr2 p2
putvar discrim.knn5.class cls
drop p1 p2 cls
discrim knn u v, group(g) k(4) priors(equal) ties(first)
predict cls, classification
putvar discrim.knn4_first.class cls

* ======================================================= factor and pca
import delimited "`fix'/pc_regression_factor.csv", clear asdouble
* ml: the default stopping rule leaves the loadings 2e-5 short of the
* maximum; the tolerances below close that. ipf has no tolerance option:
* Stata stops after 25 passes here, when the communalities still move by
* 6e-5 a pass.
foreach m in pf ipf pcf ml {
    local tight = cond("`m'" == "ml", "`ml'", "")
    factor a b c d e f, `m' factors(2) `tight'
    matrix L = e(L)
    matrix Psi = e(Psi)
    matrix Ev = e(Ev)
    putmat factor.`m'.L L
    putmat factor.`m'.Psi Psi
    putmat factor.`m'.Ev Ev
    put factor.`m'.chi2_i e(chi2_i)
    put factor.`m'.df_i e(df_i)
    if "`m'" == "ml" {
        put factor.ml.chi2_1 e(chi2_1)
        put factor.ml.df_1 e(df_1)
        put factor.ml.p_1 e(p_1)
        put factor.ml.ll e(ll)
    }
}
factor a b c d e f
put factor.pf_default.f e(f)
pca a b c d e f
matrix L = e(L)
matrix Ev = e(Ev)
putmat pca.correlation.L L
putmat pca.correlation.Ev Ev
predict double s1 s2, score
putvar pca.correlation.s1 s1
putvar pca.correlation.s2 s2
drop s1 s2
pca a b c d e f, covariance
matrix L = e(L)
matrix Ev = e(Ev)
putmat pca.covariance.L L
putmat pca.covariance.Ev Ev
pca a b c d e f, components(2)
matrix Psi = e(Psi)
putmat pca.k2.Psi Psi
put pca.k2.rho e(rho)

* ===================================================== check_zeroinflation
import delimited "`fix'/pc_regression_zi.csv", clear asdouble
quietly count if y == 0
put zi.observed r(N)
poisson y x, `ml'
predict double p0, pr(0)
quietly summarize p0
put zi.poisson.predicted r(sum)
drop p0
nbreg y x, `ml'
predict double p0, pr(0)
quietly summarize p0
put zi.nb2.predicted r(sum)
drop p0
nbreg y x, dispersion(constant) `ml'
predict double p0, pr(0)
quietly summarize p0
put zi.nb1.predicted r(sum)

* ================================================================= anova
import delimited "`fix'/pc_regression_anova.csv", clear asdouble
capture program drop putanova
program define putanova
    args key nterm
    put `key'.rss e(rss)
    put `key'.df_r e(df_r)
    put `key'.mss e(mss)
    put `key'.df_m e(df_m)
    put `key'.F e(F)
    forvalues j = 1/`nterm' {
        put `key'.ss_`j' e(ss_`j')
        put `key'.df_`j' e(df_`j')
        put `key'.F_`j' e(F_`j')
    }
end
anova y treat##dep
putanova anova.factorial 3
anova y treat##dep c.x
putanova anova.partial 4
anova y treat##dep c.x, sequential
putanova anova.sequential 4

* =============================================================== rolling
import delimited "`fix'/dynamic_modelling.csv", clear asdouble
tsset t
tempfile base roll
save `base'
rolling _b _se, window(36) saving(`roll', double replace): regress stk mkt x
use `roll', clear
foreach v in start end _b_mkt _b_x _b_cons _se_mkt _se_x _se_cons {
    putvar rolling.w36.`v' `v'
}
use `base', clear
rolling _b _se, window(40) stepsize(7) saving(`roll', double replace): regress stk mkt, vce(robust)
use `roll', clear
foreach v in start end _b_mkt _b_cons _se_mkt _se_cons {
    putvar rolling.w40s7_robust.`v' `v'
}
use `base', clear
rolling _b _se, window(30) recursive saving(`roll', double replace): regress stk mkt
use `roll', clear
foreach v in start end _b_mkt _b_cons _se_mkt _se_cons {
    putvar rolling.rec30.`v' `v'
}
use `base', clear
rolling _b _se, window(40) stepsize(7) saving(`roll', double replace): regress stk mkt, vce(hc3)
use `roll', clear
foreach v in _se_mkt _se_cons {
    putvar rolling.w40s7_hc3.`v' `v'
}

* ============================================================== invlogit
import delimited "`fix'/pc_regression_invlogit.csv", clear asdouble
generate double p = invlogit(x)
putvar invlogit p

file close fh
