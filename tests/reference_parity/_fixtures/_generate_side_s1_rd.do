* Stata references for the regression-discontinuity functions that were
* compared with R only. Data: the files the R tests use.
*
* SSC: rdrobust 11.1.1 (rdrobust, rdbwselect, rdplot), rddensity 3.0, lprobust.
* Authors' sites (private tree): rdpower, rdhte, rd2d (rdpackages), rdhonest
* (Armstrong, Kolesar and coauthors).
do "tests/reference_parity/_fixtures/_side_s1_common.do"
foreach u in rdpower rdhte rd2d {
    capture which `=cond("`u'" == "rdpower", "rdpow", "`u'")'
    if _rc net install `u', from("https://raw.githubusercontent.com/rdpackages/`u'/main/stata")
}
capture which rdhonest
if _rc net install rdhonest, from("https://raw.githubusercontent.com/tbarmstr/RDHonest-vStata/master")
mata: mata mlib index

* one rdrobust fit: conventional, bias-corrected, robust
capture program drop rdg
program rdg
    gettoken key 0 : 0
    quietly rdrobust `0'
    tempname M
    matrix `M' = (e(tau_cl), e(tau_bc), e(se_tau_cl), e(se_tau_rb), e(pv_cl), e(pv_rb), ///
        e(ci_l_rb), e(ci_r_rb), e(h_l), e(h_r), e(b_l), e(b_r), e(N_h_l), e(N_h_r))
    jmat `key' `M'
end
capture program drop honest
program honest
    gettoken key 0 : 0
    quietly rdhonest `0'
    tempname M
    matrix `M' = (e(est), e(se), e(bias), e(TCiL), e(TCiU), e(bandwidth), e(M), e(M_fs), e(est_fs))
    jmat `key' `M'
end

jopen "$SIDE_FIX/side_s1_rd_Stata.json"
jstr stata "`c(stata_version)'"

* ---- rdplot -----------------------------------------------------------------
capture program drop plotg
program plotg
    gettoken key 0 : 0
    capture drop rdplot_*
    rdplot `0' genvars hide ci(95)
    jmat plot_`key'_coef_l e(coef_l)
    jmat plot_`key'_coef_r e(coef_r)
    jmat plot_`key'_J (e(J_star_l), e(J_star_r))
    preserve
    keep in 1/60
    jvar plot_`key'_hat rdplot_hat_y
    restore, preserve
    quietly bysort rdplot_id: keep if _n == 1 & rdplot_id < .
    foreach v in N mean_bin mean_x mean_y se_y ci_l ci_r {
        jvar plot_`key'_`v' rdplot_`v'
    }
    restore
end
import delimited using "$SIDE_FIX/rd_iv_kink.csv", clear asdouble
gen long obs = _n
foreach b in es espr esmv esmvpr qs qspr qsmv qsmvpr {
    plotg `b' y x, binselect(`b')
    sort obs
}
plotg custom y x, kernel(triangular) p(2) h(0.5) nbins(7 9)
sort obs
plotg covs y x, covs(t)
sort obs
gen double g2 = cos(obs)
gen double wt = 1 + mod(obs, 3)
plotg covs2 y x, covs(t g2)
sort obs
plotg covsqs y x, covs(t) binselect(qs) nbins(6 5)
sort obs
plotg covsw y x, covs(t) weights(wt)
sort obs
plotg w y x, weights(wt)
import delimited using "$SIDE_FIX/rdsenate.csv", clear asdouble
gen long obs = _n
plotg senate vote margin,

* ---- power and sample size ----------------------------------------------------
import delimited using "$SIDE_FIX/rdsenate.csv", clear asdouble
foreach tau in 1 3 5 {
    quietly rdpow vote margin, tau(`tau')
    jmat power_`tau' (r(se_rbc), r(power_rbc), r(samph_l), r(N_h_l), r(N_h_r))
    quietly rdsampsi vote margin, tau(`tau')
    jmat sampsi_`tau' (r(sampsi_h_l), r(sampsi_h_r), r(sampsi_h_tot), r(var_l), r(var_r))
}

* ---- one rdrobust call per covariate, bandwidth, quantile ----------------------
import delimited using "$SIDE_FIX/rd_closure.csv", clear asdouble
rdg main y x
local hopt = e(h_l)
forvalues j = 1/3 {
    rdg balance_`j' z`j' x
    rdg balance_h_`j' z`j' x, h(0.3)
}
local i 0
foreach h in 0.15 0.25 0.4 0.6 {
    rdg bw_`i' y x, h(`h')
    local ++i
}
forvalues i = 0/6 {
    local h = `hopt' * (0.5 + 1.5 * `i' / 6)
    rdg bwauto_`i' y x, h(`h')
}
rdg main2 y x
rddensity x, c(0)
jnum dens_t e(T_q)
jnum dens_p e(pv_q)
honest honest y x, kernel("tri")
quietly rdrobust y x
local tau = e(tau_bc)
quietly rdpow y x, tau(`tau')
jmat power_closure (r(se_rbc), r(power_rbc))
foreach s in mserd msetwo msesum msecomb1 msecomb2 cerrd certwo cersum cercomb1 cercomb2 {
    quietly rdbwselect y x, bwselect(`s')
    jmat bws_`s' (e(mat_h), e(mat_b))
}
* outcome residualised on the covariates, full sample and cross-fitted
regress y z1 z2 z3
predict double r_full, residuals
rdg flex_full r_full x
gen double r_cf = .
forvalues f = 0/4 {
    quietly regress y z1 z2 z3 if fold != `f'
    quietly predict double tmp if fold == `f', residuals
    quietly replace r_cf = tmp if fold == `f'
    drop tmp
}
rdg flex_cf r_cf x
* distributional jumps and kinks at the pooled quantiles (type 7)
sort y
local n = _N
local q 0
foreach p in 0.10 0.25 0.50 0.75 0.90 {
    local pos = 1 + (`n' - 1) * `p'
    local lo = floor(`pos')
    scalar yq`q' = y[`lo'] + (`pos' - `lo') * (y[`lo' + 1] - y[`lo'])
    jnum dist_yq_`q' yq`q'
    local ++q
}
foreach cell in "h05 0.5 triangular" "epa 0.4 epanechnikov" {
    tokenize `cell'
    forvalues q = 0/4 {
        capture drop ind
        gen double ind = y <= yq`q'
        rdg dist_`1'_jump_`q' ind x, h(`2') kernel(`3')
        rdg dist_`1'_kink_`q' ind x, h(`2') kernel(`3') p(1) deriv(1)
    }
}
* effects at five cutoffs, then a regression of the effects on the cutoff
local i 0
foreach c in -0.6 -0.3 0 0.3 0.6 {
    rdg multi_`i' y x, c(`c')
    scalar mt`i' = e(tau_bc)
    scalar ms`i' = e(se_tau_rb)
    scalar mc`i' = `c'
    local ++i
}
clear
set obs 14
gen double tau = .
gen double s = .
gen double c = .
forvalues i = 0/4 {
    replace tau = mt`i' in `=`i' + 1'
    replace s = ms`i' in `=`i' + 1'
    replace c = mc`i' in `=`i' + 1'
}
replace c = -0.8 + 0.2 * (_n - 6) if _n > 5
gen double w = 1 / s^2
capture program drop extrap
program extrap
    args key
    capture drop fit sefit
    predict double fit in 6/14
    predict double sefit in 6/14, stdp
    preserve
    keep in 6/14
    jvar multi_`key'_fit fit
    jvar multi_`key'_se sefit
    restore
end
regress tau c in 1/5
extrap linear
lincom _cons
jmat multi_linear_ate (r(estimate), r(se))
regress tau c [aw = w] in 1/5
extrap weighted
lincom _cons
jmat multi_weighted_ate (r(estimate), r(se))
regress tau c c.c#c.c c.c#c.c#c.c in 1/5
extrap polynomial
local m2 = (0.64 + 0.36 + 0.16 + 0.04) * 2 / 9
lincom _cons + `m2' * c.c#c.c
jmat multi_polynomial_ate (r(estimate), r(se))

* ---- heterogeneous effects ------------------------------------------------------
import delimited using "$SIDE_FIX/rd_iv_hte.csv", clear asdouble
capture program drop lc
program lc
    gettoken key 0 : 0
    rdhte_lincom `0'
    tempname M
    matrix `M' = (e(rdhte_lincom_est), e(rdhte_lincom_pv), e(rdhte_lincom_lb), e(rdhte_lincom_ub))
    jmat `key' `M'
end
quietly rdhte y x, covs_hte(i.zb)
jmat hte_sub_h e(h)
jmat hte_sub_V e(tau_V)
jmat hte_sub_hat e(tau_hat)
jmat hte_sub_bc e(tau_bc)
lc lincom_sub 1.zb - 0.zb
quietly rdhte y x, covs_hte(z)
jmat hte_cont_h e(h)
jmat hte_cont_V e(tau_V)
jmat hte_cont_hat e(tau_hat)
jmat hte_cont_bc e(tau_bc)
lc lincom_cont T + c.T#c.z

* ---- honest fuzzy intervals ------------------------------------------------------
import delimited using "$SIDE_FIX/rd_iv_frd.csv", clear asdouble
honest frd_tri y (d = x), m(2 0.5) h(0.4) kernel("tri")
honest frd_uni y (d = x), m(2 0.5) h(0.4) kernel("uni")
honest frd_default y (d = x), kernel("tri")

* ---- boundary designs --------------------------------------------------------------
import delimited using "$SIDE_FIX/rd_open_bd.csv", clear asdouble
local b "b(-0.6 -0.18 -0.3 -0.09 0 0 0.3 0.09 0.6 0.18)"
capture program drop bd
program bd
    gettoken key 0 : 0
    `0'
    jmat `key' e(main)
    jmat `key'_V e(V_main)
end
bd bd_default rd2d y x1 x2 t, `b'
matrix list e(main)
bd bd_user rd2d y x1 x2 t, `b' h(0.5) p(2) kernel(epa) vce(hc3) fitmethod(separate)
bd bd_cluster rd2d y x1 x2 t, `b' cluster(g) fitmethod(separate)
bd bd_cluster_h rd2d y x1 x2 t, `b' cluster(g) h(0.5)
bd bd_deriv rd2d y x1 x2 t, `b' p(2) deriv(1 0)
bd bd_gau rd2d y x1 x2 t, `b' kernel(gau) bwselect(cerrd)
bd bd_fuzzy rd2d yf x1 x2 t, `b' fuzzy(takeup)
jmat bd_fuzzy_itt e(itt)
jmat bd_fuzzy_fs e(fs)
local j 0
foreach pt in "-0.6 -0.18" "-0.3 -0.09" "0 0" "0.3 0.09" "0.6 0.18" {
    tokenize `pt'
    local ++j
    gen double D`j' = sqrt((x1 - (`1'))^2 + (x2 - (`2'))^2) * (2*t - 1)
}
bd dist_default rd2d_dist y D1 D2 D3 D4 D5, `b'
matrix list e(main)
bd dist_kink rd2d_dist y D1 D2 D3 D4 D5, `b' kinkunknown(on)
bd dist_epa rd2d_dist y D1 D2 D3 D4 D5, `b' kernel(epa) bwselect(imsetwo)
bd dist_cluster rd2d_dist y D1 D2 D3 D4 D5, `b' cluster(g) h(0.5)
bd dist_cluster_auto rd2d_dist y D1 D2 D3 D4 D5, `b' cluster(g) vce(hc0)
bd dist_hc0_auto rd2d_dist y D1 D2 D3 D4 D5, `b' vce(hc0) fitmethod(separate)

* ---- constant-bias extrapolation: four local fits --------------------------------
import delimited using "$SIDE_FIX/rd_extrapolate.csv", clear asdouble
foreach part in t c l {
    preserve
    if "`part'" == "t" {
        quietly keep if cutoff < 0 & x >= -0.4
        local pts "-0.2 0 0.1 0.3 0.5"
    }
    if "`part'" == "l" {
        quietly keep if cutoff < 0 & x < -0.4
        local pts "-0.4"
    }
    if "`part'" == "c" {
        quietly keep if cutoff > 0 & x < 0.5
        local pts "-0.4 -0.2 0 0.1 0.3 0.5"
    }
    gen double at = .
    local i 0
    foreach p of local pts {
        local ++i
        quietly replace at = `p' in `i'
    }
    gen double hh = 0.35 if at < .
    lprobust y x, eval(at) h(hh) kernel(tri) covgrid
    jmat lp_`part' e(Result)
    jmat lp_`part'_us e(cov_us)
    jmat lp_`part'_rb e(cov_rb)
    restore
}
jclose
