* ---------------------------------------------------------------------------
* Stata 18 side of functions first compared with R: 2x2 tables, kappa,
* E-values, regression diagnostics, cross-validation error, standardising.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_tables.do
*
* from the repository root. Needs from SSC: evalue, episens, cv_regress,
* center; from the Stata Journal: kapci (st0076). Reads the committed
* diagnostics_data.csv, cv_error_cvglm.csv and pc_regression_counts.csv.
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_tables_Stata.csv

* ---- 2x2 tables. csi a b c d: cases exposed / unexposed, noncases
local t1 30 20 70 80
local t2 45 18 105 132
local t3 12 40 188 160
forvalues i = 1/3 {
    csi `t`i''
    foreach r in rd lb_rd ub_rd rr lb_rr ub_rr {
        put csi.`i'.`r' r(`r')
    }
    csi `t`i'', level(90)
    foreach r in lb_rd ub_rd lb_rr ub_rr {
        put csi.`i'.`r'90 r(`r')
    }
}

* ---- rate ratio. iri cases-exposed cases-unexposed time-exposed time-unexposed
local r1 40 20 100 100
local r2 15 41 1250.5 2300
local r3 7 3 82 131
forvalues i = 1/3 {
    iri `r`i''
    foreach r in irr lb_irr ub_irr p_twosided_exact p_twosided_midp {
        put iri.`i'.`r' r(`r')
    }
}

* ---- kappa
clear
input ra rb n
1 1 22
1 2 4
1 3 2
2 1 5
2 2 31
2 3 6
3 1 1
3 2 7
3 3 19
end
expand n
kap ra rb, tab
foreach r in prop_o prop_e kappa se z {
    put kap.none.`r' r(`r')
}
kap ra rb, wgt(w)
foreach r in prop_o prop_e kappa se z {
    put kap.w.`r' r(`r')
}
kap ra rb, wgt(w2)
foreach r in prop_o prop_e kappa se z {
    put kap.w2.`r' r(`r')
}
* kapci: the asymptotic standard error of Fleiss, Cohen and Everitt, 2 x 2 only
clear
input ra rb n
0 0 44
0 1 7
1 0 11
1 1 28
end
expand n
kapci ra rb
put kapci.kappa r(kappa)
put kapci.se r(se)
put kapci.lb r(lb_an)
put kapci.ub r(ub_an)

* ---- E-values
evalue rr 1.5, lcl(1.1) ucl(2.0454545454545454)
put ev.rr1.est r(eval_est)
put ev.rr1.ci r(eval_ci)
* the limits of the risk ratio of the three tables above, from csi
forvalues i = 1/3 {
    csi `t`i''
    local rr = r(rr)
    local lb = r(lb_rr)
    local ub = r(ub_rr)
    evalue rr `rr', lcl(`lb') ucl(`ub')
    put ev.tab`i'.est r(eval_est)
    put ev.tab`i'.ci r(eval_ci)
}
* risk difference: exposed cases, exposed noncases, unexposed cases, noncases
evalue rd 200 150 100 250
put ev.rd1.est r(eval_est)
put ev.rd1.ci r(eval_ci)
evalue rd 397 78557 51 108778
put ev.rd2.est r(eval_est)
put ev.rd2.ci r(eval_ci)
evalue rd 397 78557 51 108778, true(0.001)
put ev.rd3.est r(eval_est)
put ev.rd3.ci r(eval_ci)
evalue rd 60 40 45 55, level(90) grid(0.001)
put ev.rd4.est r(eval_est)
put ev.rd4.ci r(eval_ci)

* ---- external adjustment for one binary confounder
episensi 45 94 257 945, st(cs) dpexp(c(.4)) dpunexp(c(.1)) drrcd(c(1.8))
put epi.1.adj r(rrdx_unc)
episensi 45 94 257 945, st(cs) dpexp(c(.2)) dpunexp(c(.55)) drrcd(c(3.1))
put epi.2.adj r(rrdx_unc)

* ---- regression diagnostics
import delimited using "$SIDE_FIX/diagnostics_data.csv", clear asdouble
regress y x1 x2
estat hettest x1 x2, iid
put het.chi2 r(chi2)
put het.p r(p)
put het.df r(df)
estat vif
forvalues j = 1/2 {
    if "`r(name_`j')'" == "x1" put vif.x1 r(vif_`j')
    else put vif.x2 r(vif_`j')
}
estat ovtest
put ov.F r(F)
put ov.p r(p)
put ov.df r(df)
put ov.df_r r(df_r)
predict fit, xb
* ovtest: powers of the fitted values rescaled to [0, 1], stored as float
summarize fit, meanonly
gen double fs = (fit - r(min))/(r(max) - r(min))
forvalues p = 2/4 {
    gen float fs`p' = fs^`p'
}
regress y x1 x2 fs2 fs3 fs4
test fs2 fs3 fs4
put ov_float.F r(F)
put ov_float.p r(p)
gen f2 = fit^2
gen f3 = fit^3
gen f4 = fit^4
regress y x1 x2 f2 f3 f4
test f2 f3 f4
put reset4.F r(F)
put reset4.p r(p)
regress y x1 x2 f2 f3
test f2 f3
put reset3.F r(F)
put reset3.p r(p)
regress y x1 x2 f2
test f2
put reset2.F r(F)
put reset2.p r(p)

* ---- overdispersion: the auxiliary regressions after poisson
import delimited using "$SIDE_FIX/pc_regression_counts.csv", clear asdouble
poisson y x1 x2, tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)
predict mu, n
gen aux = ((y - mu)^2 - y) / mu
regress aux
put disp.nb1.est _b[_cons]
put disp.nb1.t "_b[_cons] / _se[_cons]"
regress aux mu, noconstant
put disp.nb2.est _b[mu]
put disp.nb2.t "_b[mu] / _se[mu]"
gen aux0 = (y - mu)^2 / mu - y / mu + 1
regress aux0
put disp.none.est _b[_cons]
put disp.none.t "(_b[_cons] - 1) / _se[_cons]"

* ---- prediction error
import delimited using "$SIDE_FIX/cv_error_cvglm.csv", clear asdouble
encode g, gen(gg)
gen x2 = x^2
gen x3 = x^3
regress y x
cv_regress
put cv.linear r(rmse)^2
put cv.linear.app "e(rss) / e(N)"
regress y x x2 i.gg
cv_regress
put cv.poly2_factor r(rmse)^2
regress y x x2 x3
cv_regress
put cv.poly3 r(rmse)^2
regress y c.x##i.gg
cv_regress
put cv.inter r(rmse)^2
* K folds, assignment 1..5 in row order, one regress per fold. The adjusted
* figure of Davison and Hinkley adds the apparent error and takes off the
* fold-weighted error of each held-out fit on the whole sample.
gen fold = mod(_n - 1, 5) + 1
gen e2 = .
regress y x i.gg
predict r, resid
gen r2 = r^2
summarize r2, meanonly
scalar app = r(mean)
scalar sub = 0
forvalues k = 1/5 {
    regress y x i.gg if fold != `k'
    predict p, xb
    replace e2 = (y - p)^2 if fold == `k'
    gen q = (y - p)^2
    summarize q, meanonly
    scalar m = r(mean)
    count if fold == `k'
    scalar sub = sub + r(N) / _N * m
    drop p q
}
summarize e2, meanonly
put cv.k5 r(mean)
put cv.k5.adj "r(mean) + app - sub"

* ---- standardising
import delimited using "$SIDE_FIX/diagnostics_data.csv", clear asdouble
egen z1 = std(x1), sd(0.5)
center x2, standardize gen(c2)
gen z2 = c2 / 2
center x2, gen(m2)
gen d = x1 > 0.3
center d, gen(dc)
forvalues i = 1/15 {
    put std.x1.`i' z1[`i']
    put std.x2.`i' z2[`i']
    put std.m2.`i' m2[`i']
    put std.d.`i' dc[`i']
}
file close fh
