* Stata 18 references for the design2 parity round (2026-12-20):
*   xttest0 after xtreg, re          -> sp.xttest0
*   nlcom after regress / logit      -> sp.nlcom
*   power onecorrelation / twomeans / onemean / pairedmeans / rsquared
*                                    -> sp.power, sp.power_onecorrelation,
*                                       sp.power_ols
*   pc_dd_analytic (SSC pcpanel, Burlig, Preonas and Woerman)
*                                    -> sp.power_did
*   regress, vce()                   -> sp.robustness_report
*   rdpower without data (net install rdpower, from(https://raw.
*   githubusercontent.com/rdpackages/rdpower/master/stata))
*                                    -> the power map of sp.power_rd
* Run from the repository root:
*   python tests/reference_parity/_fixtures/_generate_design2_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_design2_Stata.do
* pcpanel is read from a private ado directory (ssc install pcpanel there);
* it is run as a black box and prints four decimals, parsed from its
* outfile().
version 18
clear all
set type double
adopath ++ "~/.statspai-ado-pc-design2"
local F "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`F'/design2_Stata.csv", write replace
file write `fh' "key,value" _n
capture program drop put
program put
    args fh key value
    file write `fh' "`key'," %24.17g (`value') _n
end
file write `fh' "stata_version," (c(stata_version)) _n

* ---- xttest0 ------------------------------------------------------------
import delimited using "`F'/design2_panel.csv", clear asdouble
xtset id t
xtreg y x1 x2, re
xttest0
put `fh' xttest0_unbal_lm r(lm)
put `fh' xttest0_unbal_p r(p)
put `fh' xttest0_unbal_df r(df)
xtreg y x1, re
xttest0
put `fh' xttest0_unbal1_lm r(lm)
put `fh' xttest0_unbal1_p r(p)
preserve
keep if bal == 1
xtreg y x1 x2, re
xttest0
put `fh' xttest0_bal_lm r(lm)
put `fh' xttest0_bal_p r(p)
restore

* ---- nlcom --------------------------------------------------------------
capture program drop nl
program nl
    args fh tag expr
    nlcom `expr'
    matrix b = r(b)
    matrix V = r(V)
    put `fh' nlcom_`tag'_b b[1,1]
    put `fh' nlcom_`tag'_se sqrt(V[1,1])
    local z = b[1,1] / sqrt(V[1,1])
    put `fh' nlcom_`tag'_p 2*normal(-abs(`z'))
    put `fh' nlcom_`tag'_lo b[1,1]-invnormal(0.975)*sqrt(V[1,1])
    put `fh' nlcom_`tag'_hi b[1,1]+invnormal(0.975)*sqrt(V[1,1])
end
regress y x1 x2
nl `fh' ols_ratio "_b[x1]/_b[x2]"
nl `fh' ols_turn "-_b[x1]/(2*_b[x2])"
nl `fh' ols_exp "exp(_b[x1])-1"
nl `fh' ols_prod "_b[x1]*_b[x2]+_b[_cons]^2"
nl `fh' ols_fun "sqrt(abs(_b[x2]))+ln(_b[_cons])"
nl `fh' ols_normal "normal(_b[x1])-normalden(_b[x2])"
nl `fh' ols_quant "_b[_cons]+_b[x1]*invnormal(0.05)"
nl `fh' ols_invt "_b[x1]*invt(20,0.975)+invchi2(3,0.9)*_b[x2]"
regress y x1 x2, vce(cluster id)
nl `fh' cl_ratio "_b[x1]/_b[x2]"
logit d x1 x2
nl `fh' logit_ratio "_b[x1]/_b[x2]"
nl `fh' logit_invlogit "invlogit(_b[_cons]+_b[x1])-invlogit(_b[_cons])"

* ---- power onecorrelation ------------------------------------------------
power onecorrelation 0 0.3, n(50)
put `fh' cor_power_two r(power)
power onecorrelation 0.2 0.5, n(40) onesided
put `fh' cor_power_one r(power)
power onecorrelation 0 -0.25, n(120) alpha(0.01)
put `fh' cor_power_neg r(power)
power onecorrelation 0 0.3, power(0.8) nfractional
put `fh' cor_n_exact r(N)
power onecorrelation 0 0.3, power(0.8)
put `fh' cor_n r(N)
power onecorrelation 0, n(100) power(0.8)
put `fh' cor_mde_upper r(ra)
power onecorrelation 0.1, n(100) power(0.8) direction(lower)
put `fh' cor_mde_lower r(ra)

* ---- power twomeans, z test (sp.power('rct')) ----------------------------
power twomeans 0 0.3, sd(1) knownsds n(500)
put `fh' rct_power r(power)
power twomeans 0 1.5, sd(4) knownsds n(300) nratio(2)
put `fh' rct_power_ratio r(power)
power twomeans 0 0.3, sd(1) knownsds power(0.8)
put `fh' rct_n1 r(N1)
put `fh' rct_n r(N)
power twomeans 0 0.3, sd(1) knownsds power(0.8) nfractional
put `fh' rct_n_exact r(N)
power twomeans 0, sd(1) knownsds n(400) power(0.8)
put `fh' rct_mde r(delta)
power twomeans 0, sd(2.5) knownsds n(250) power(0.9) alpha(0.01)
put `fh' rct_mde_sd r(delta)

* ---- power twomeans, cluster (sp.power('cluster_rct')) -------------------
power twomeans 0 0.3, cluster k1(20) k2(20) m1(30) m2(30) rho(0.05) sd(1)
put `fh' crt_power r(power)
power twomeans 0 0.25, cluster k1(30) k2(30) m1(15) m2(15) rho(0.02) sd(1)
put `fh' crt_power2 r(power)
power twomeans 0 0.3, cluster m1(20) m2(20) rho(0.05) sd(1) power(0.8)
put `fh' crt_k1 r(K1)
power twomeans 0 0.3, cluster m1(20) m2(20) rho(0.05) sd(1) power(0.8) nfractional
put `fh' crt_k1_exact r(K1)
power twomeans 0 0.4, cluster k1(12) k2(12) rho(0.05) sd(1) power(0.8) nfractional
put `fh' crt_m_exact r(M1)

* ---- t tests (sp.power('twomeans' / 'onemean' / 'pairedmeans')) ----------
power twomeans 0 0.5, sd(1) n(200)
put `fh' tt_two_power r(power)
power twomeans 0 0.5, sd(1) power(0.9) nfractional
put `fh' tt_two_n1_exact r(N1)
power onemean 0 0.4, sd(1.5) n(60)
put `fh' tt_one_power r(power)
power pairedmeans, altdiff(0.3) sddiff(1.2) n(80)
put `fh' tt_paired_power r(power)

* ---- power rsquared (sp.power_ols, sp.power('ols')) ----------------------
* effect 0.2, sigma 1, r2_other 0: R2_R = 0, R2_F = .04/1.04 (the
* one-argument form tests all coefficients; ncontrol(0) is refused)
local r2f = 0.04/1.04
power rsquared `r2f', ntested(1) n(500)
put `fh' ols_power_a r(power)
* effect 0.3, sigma 1, r2_other 0.1, 3 covariates
local r2r = 0.1/(0.09+1)
local r2f = (0.09+0.1)/(0.09+1)
power rsquared `r2r' `r2f', ntested(1) ncontrol(3) n(100)
put `fh' ols_power_b r(power)
* effect 1.2, sigma 4, r2_other 0.35, 6 covariates, alpha 0.01
local r2r = 0.35*16/(1.44+16)
local r2f = (1.44+0.35*16)/(1.44+16)
power rsquared `r2r' `r2f', ntested(1) ncontrol(6) n(80) alpha(0.01)
put `fh' ols_power_c r(power)
power rsquared `r2r' `r2f', ntested(1) ncontrol(6) power(0.8) alpha(0.01)
put `fh' ols_n_c r(N)
put `fh' ols_n_c_power r(power)
local r2f = 0.04/1.04
power rsquared `r2f', ntested(1) power(0.9)
put `fh' ols_n_a r(N)

* ---- regress rows of sp.robustness_report --------------------------------
import delimited using "`F'/design2_panel.csv", clear asdouble
capture program drop rr
program rr
    args fh tag
    put `fh' rr_`tag'_b _b[x1]
    put `fh' rr_`tag'_se _se[x1]
    put `fh' rr_`tag'_lo _b[x1]-invttail(e(df_r),0.025)*_se[x1]
    put `fh' rr_`tag'_hi _b[x1]+invttail(e(df_r),0.025)*_se[x1]
    put `fh' rr_`tag'_p 2*ttail(e(df_r),abs(_b[x1]/_se[x1]))
    put `fh' rr_`tag'_n e(N)
    put `fh' rr_`tag'_r2 e(r2)
end
regress y x1 x2, vce(robust)
rr `fh' baseline
regress y x1 x2
rr `fh' ols
regress y x1 x2, vce(cluster id)
rr `fh' cluster
regress y x1 x2 d, vce(robust)
rr `fh' add_d
regress y x1, vce(robust)
rr `fh' drop_x2
regress y x1 x2 if bal == 1, vce(robust)
rr `fh' sub_bal

file close `fh'

* ---- rdpower without data (rdpackages/rdpower, private ado directory) ----
* The power function of rdpower at a variance constant and sample sizes
* given by hand: sp.power_rd's map from (effect, n h f, variance) to power.
* Without data rdpower stores no results (R's rdpower 3.0 stops with
* "object 'Vl.cl' not found"), so the printed table, three decimals at
* 0, 0.2, 0.5, 0.8 and 1 times tau, is kept as a log.
* Columns of each spec: tau, observations per side, variance, bandwidth.
set linesize 100
log using "`F'/design2_rdpower_Stata.txt", text replace nomsg
foreach spec in "0.25 1000 4.8 0.5" "0.25 1000 4 0.5" "0.4 300 4.8 0.2" "0.1 5000 4.497823506133756 0.3" "0.6 150 19.2 0.5" {
    tokenize `spec'
    display "SPEC `spec'"
    rdpower, tau(`1') nsamples(`2' `2' `2' `2') bias(0 0) variance(`3' `3') ///
        samph(`4' `4') sampsi(`2' `2')
}
log close

* ---- pc_dd_analytic -------------------------------------------------------
* Columns of each call: n mde pre post p sd ar1 (power solved), then
* n power ... (mde solved), then mde power ... (n solved). The rows with
* ar1 = 0 and ar1 < 0 record two departures of pc_dd_analytic that the test
* pins: n T - n - T degrees of freedom without serial correlation, and
* -|ar1|^k as the lag-k autocorrelation for a negative ar1.
capture erase "`F'/design2_pcpanel_Stata.txt"
foreach spec in "200 0.2 5 5 0.5 1 0.5" "200 0.2 3 7 0.3 2 0.8" "200 0.2 1 1 0.5 1 0" ///
    "60 0.5 4 2 0.4 1.5 0.3" "24 0.9 2 6 0.5 1 0.6" "1000 0.1 5 5 0.5 1 0.5" ///
    "12 1.5 3 3 0.25 2 -0.4" "500 0.15 8 4 0.6 1 0.9" "40 0.6 1 5 0.5 1 0.7" ///
    "12 1.5 3 3 0.25 2 0" "16 1.5 3 3 0.25 2 0" "200 0.2 5 5 0.5 1 0" ///
    "200 0.2 2 2 0.5 1 -0.4" "200 0.2 1 1 0.5 1 -0.4" "200 0.2 5 5 0.5 1 -0.4" {
    tokenize `spec'
    pc_dd_analytic, n(`1') mde(`2') pre(`3') post(`4') p(`5') sd(`6') ar1(`7') ///
        outfile("`F'/design2_pcpanel_Stata") append
}
foreach spec in "1000 0.8 5 5 0.5 1 0.5" "150 0.9 3 7 0.3 2 0.8" "30 0.8 2 2 0.5 1 0.2" {
    tokenize `spec'
    pc_dd_analytic, n(`1') power(`2') pre(`3') post(`4') p(`5') sd(`6') ar1(`7') ///
        outfile("`F'/design2_pcpanel_Stata") append
}
foreach spec in "0.1 0.8 5 5 0.5 1 0.5" "0.5 0.9 3 7 0.3 2 0.8" "0.8 0.8 2 2 0.5 1 0.2" ///
    "0.3 0.8 2 3 0.5 1 0.4" "0.33 0.8 2 3 0.5 1 0.4" "0.37 0.85 4 3 0.4 1 0.6" ///
    "0.21 0.7 1 1 0.5 1 0.3" "0.45 0.8 3 3 0.2 1.3 0.5" "0.52 0.9 6 2 0.35 1.1 0.25" {
    tokenize `spec'
    pc_dd_analytic, mde(`1') power(`2') pre(`3') post(`4') p(`5') sd(`6') ar1(`7') ///
        outfile("`F'/design2_pcpanel_Stata") append
}
