* IV variances and kernels, IV count / limited dependent variable models by
* variance type, finite mixtures, tests after mlogit: options that no
* comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_iv_Stata.do
* needs ivreg2, weakivtest, weakiv, spost13_ado (listcoef, mlogtest)
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_gaps_iv_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'
capture program drop put
program define put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        if `V'[`k',`k'] == 0 & `b'[1,`k'] == 0 continue
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
capture program drop fit
program define fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end
capture program drop putm
program define putm
    args key M
    tempname A
    matrix `A' = `M'
    forvalues i = 1/`=rowsof(`A')' {
        forvalues j = 1/`=colsof(`A')' {
            file write $H `"`key',"`i'_`j'","' %24.16g (`A'[`i',`j']) "," _n
        }
    }
end
capture program drop puts
program define puts
    args key v
    file write $H "`key',scalar," %24.16g (`v') "," _n
end
import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
gen t = _n
quietly tsset t
gen double z2 = z^2
gen double z3 = z*x2

* ---------------------------------------------------------------- kernels and variances of 2SLS, LIML, GMM
foreach k in bar par qs {
    fit h2_`k' ivreg2 yc x1 (w = z z2), robust kernel(`k') bw(4)
    fit hs_`k' ivreg2 yc x1 (w = z z2), robust kernel(`k') bw(4) small
    fit hg_`k' ivreg2 yc x1 (w = z z2), gmm2s robust kernel(`k') bw(4)
    fit hl_`k' ivreg2 yc x1 (w = z z2), liml robust kernel(`k') bw(4)
}
foreach v in unadjusted robust "cluster g" {
    local s = substr("`v'", 1, 2)
    foreach m in 2sls liml gmm {
        fit iv_`m'_`s' ivregress `m' yc x1 (w = z z2), vce(`v')
        fit is_`m'_`s' ivregress `m' yc x1 (w = z z2), vce(`v') small
    }
}
fit gw_un ivregress gmm yc x1 (w = z z2), wmatrix(unadjusted)
fit gw_unro ivregress gmm yc x1 (w = z z2), wmatrix(unadjusted) vce(robust)
fit gw_hacbar ivregress gmm yc x1 (w = z z2), wmatrix(hac bartlett 3)
fit gw_hacpar ivregress gmm yc x1 (w = z z2), wmatrix(hac parzen 3)
fit gw_hacqs ivregress gmm yc x1 (w = z z2), wmatrix(hac quadraticspectral 3)
fit gw_ro ivreg2 yc x1 (w = z z2), gmm2s robust
fit gw_igmm ivregress gmm yc x1 (w = z z2), igmm vce(robust) eps(1e-13) weps(1e-13)
fit iv_fuller ivreg2 yc x1 (w = z z2), fuller(1) robust
* weak instruments
quietly ivreg2 yc x1 (w = z z2), robust
quietly weakivtest
puts wf_robust r(F_eff)
quietly ivreg2 yc x1 (w = z z2), cluster(g)
quietly weakivtest
puts wf_cluster r(F_eff)
foreach v in "" robust "cluster(g)" {
    local s = cond("`v'" == "", "iid", substr("`v'", 1, 2))
    quietly weakiv ivreg2 yc x1 (w = z z2), `v' null(0.3)
    foreach q in ar_chi2 clr_stat k_chi2 j_chi2 wald_chi2 ar_p clr_p k_p {
        capture puts wk_`s'_`q' e(`q')
    }
}

* ---------------------------------------------------------------- IV Poisson, probit, tobit
foreach e in additive multiplicative {
    foreach m in onestep twostep igmm {
        fit ip_`e'_`m' ivpoisson gmm cntp x1 (w = z z2), `e' `m' conv_ptol(1e-12) conv_vtol(1e-14)
        fit ic_`e'_`m' ivpoisson gmm cntp x1 (w = z z2), `e' `m' vce(cluster g) conv_ptol(1e-12) conv_vtol(1e-14)
        if "`m'" != "onestep" {
            fit iw_`e'_`m' ivpoisson gmm cntp x1 (w = z z2), `e' `m' wmatrix(cluster g) conv_ptol(1e-12) conv_vtol(1e-14)
            fit iu_`e'_`m' ivpoisson gmm cntp x1 (w = z z2), `e' `m' wmatrix(unadjusted) vce(unadjusted) conv_ptol(1e-12) conv_vtol(1e-14)
        }
    }
}
fit ip_cf ivpoisson cfunction cntp x1 (w = z z2), conv_ptol(1e-12) conv_vtol(1e-14)
fit ic_cf ivpoisson cfunction cntp x1 (w = z z2), vce(cluster g) conv_ptol(1e-12) conv_vtol(1e-14)
foreach v in oim robust "cluster g" opg {
    local s = substr("`v'", 1, 2)
    fit vp_`s' ivprobit ivb x1 (w = z z2), vce(`v') tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-10)
    fit vt_`s' ivtobit ivt x1 (w = z z2), ll(0) vce(`v') tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-10)
}
fit vp_two ivprobit ivb x1 (w = z z2), twostep
fit vt_two ivtobit ivt x1 (w = z z2), ll(0) twostep

* ---------------------------------------------------------------- finite mixtures
local o "tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-10)"
fit fm_oim fmm 2, `o': regress yc x1
fit fm_robust fmm 2, vce(robust) `o': regress yc x1
fit fm_cluster fmm 2, vce(cluster g) `o': regress yc x1
fit fm_fw fmm 2 [fw=fw], `o': regress yc x1
fit fm_pw fmm 2 [pw=pw], `o': regress yc x1
fit fm_pois fmm 2, `o': poisson cntp x1
fit fm_logit fmm 2, lcprob(z) `o': regress yc x1

* ---------------------------------------------------------------- after mlogit
quietly mlogit wo x1 x2 z, tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
estimates store m
foreach t in lr wald combine lrcomb {
    quietly estimates restore m
    quietly mlogtest, `t'
    matrix T = r(`t')
    if "`t'" == "lr" matrix T = r(lrtest)
    putm ml_`t' T
}
foreach o in "" "gt" "lt" "adjacent" "percent" {
    local s = cond("`o'" == "", "all", "`o'")
    quietly estimates restore m
    noisily listcoef, `o'
    matrix T = r(table)
    putm lc_`s' T
}
* mlogtest refits the smaller model at Stata's default tolerance (2e-6 off in
* the statistic); hausman and suest on tight fits are the same tests
local o "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
forvalues k = 0/2 {
    local base = cond(`k' == 0, 2, 0)
    local other = 3 - `k' - `base'
    quietly mlogit wo x1 x2 z, base(`base') `o'
    estimates store full
    quietly mlogit wo x1 x2 z if wo != `k', base(`base') `o'
    estimates store part
    quietly hausman part full, alleqs constant
    puts mt_hausman_`k' r(chi2)
    puts mt_hausman_df_`k' r(df)
    quietly suest full part
    quietly test [full_`other' = part_`other'], constant
    puts mt_suest_`k' r(chi2)
    puts mt_suest_df_`k' r(df)
}
quietly logit bin2 x1 x2 z, tolerance(1e-12) ltolerance(1e-14)
foreach o in "" "reverse" "percent" "std" {
    local s = cond("`o'" == "", "all", "`o'")
    noisily listcoef, `o'
    matrix T = r(table)
    putm ll_`s' T
}
quietly ologit ord x1 x2 z, tolerance(1e-12) ltolerance(1e-14)
foreach o in "" "reverse" "percent" "std" {
    local s = cond("`o'" == "", "all", "`o'")
    noisily listcoef, `o'
    matrix T = r(table)
    putm lo_`s' T
}
file close `h'
