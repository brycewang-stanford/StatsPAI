* Reference values for tests/reference_parity/test_ivdiag_stata_parity.py
* (sp.c_statistic, sp.iv_redundancy, sp.pagan_hall, sp.cumby_huizinga).
*
* Stata 18 MP with the user-written commands of Baum, Schaffer and Stillman:
* ivreg2 (orthog(), redundant()), ivhettest, actest and ivactest, plus
* ranktest, which ivreg2 calls. Run from this folder:
*     stata-mp -b do _generate_ivdiag_Stata.do
* Reads ivdiag_syn.csv and ivdiag_lutkepohl.csv (written by
* _generate_ivdiag_data.py); writes ivdiag_Stata.csv, one row per number
* (key, value at %24.17g), and one "version" row per command with the first
* line of its ado-file.
*
* Missing commands are installed from SSC into a private directory outside
* the repository, never into the user's PLUS directory.
clear all
set more off
set type double
capture mkdir "~/.statspai-ado-pc-iv2"
adopath ++ "~/.statspai-ado-pc-iv2"
foreach c in ivreg2 ranktest ivhettest actest ivactest {
    capture which `c'
    if _rc {
        net set ado "~/.statspai-ado-pc-iv2"
        ssc install `c'
    }
}

tempname post
postfile `post' str60 key double value str120 text using "_ivdiag_tmp", replace

capture program drop rec
program define rec
    args post key value
    post `post' ("`key'") (`value') ("")
end

foreach c in ivreg2 ranktest ivhettest actest ivactest {
    quietly findfile `c'.ado
    tempname fh
    file open `fh' using "`r(fn)'", read text
    file read `fh' line
    file close `fh'
    post `post' ("version_`c'") (.) (`"`macval(line)'"')
}
post `post' ("version_stata") (c(stata_version)) ("`c(born_date)'")

* ---------------------------------------------------------------- synthetic
import delimited using "ivdiag_syn.csv", clear case(preserve) asdouble
tsset t
local F1 "y x1 x2 (d1 = z1 z2 z3 z4)"
local F2 "y x1 x2 (d1 d2 = z1 z2 z3 z4)"

* C statistic (orthog) after 2SLS
quietly ivreg2 `F1', orthog(z4)
rec `post' c_f1_iid_z4_jfull   e(j)
rec `post' c_f1_iid_z4_stat    e(cstat)
rec `post' c_f1_iid_z4_p       e(cstatp)
rec `post' c_f1_iid_z4_df      e(cstatdf)
quietly ivreg2 `F1', orthog(z4) robust
rec `post' c_f1_rob_z4_jfull   e(j)
rec `post' c_f1_rob_z4_stat    e(cstat)
rec `post' c_f1_rob_z4_p       e(cstatp)
quietly ivreg2 `F1', orthog(z4 z3) cluster(g)
rec `post' c_f1_cl_z4z3_jfull  e(j)
rec `post' c_f1_cl_z4z3_stat   e(cstat)
rec `post' c_f1_cl_z4z3_p      e(cstatp)
rec `post' c_f1_cl_z4z3_df     e(cstatdf)
quietly ivreg2 `F1', orthog(x1)
rec `post' c_f1_iid_x1_stat    e(cstat)
rec `post' c_f1_iid_x1_p       e(cstatp)
quietly ivreg2 `F2', orthog(z4 x1)
rec `post' c_f2_iid_z4x1_stat  e(cstat)
rec `post' c_f2_iid_z4x1_p     e(cstatp)
quietly ivreg2 `F2', orthog(z4 x1) robust
rec `post' c_f2_rob_z4x1_stat  e(cstat)
rec `post' c_f2_rob_z4x1_p     e(cstatp)
quietly ivreg2 y x1 i.g (d1 = z1 z2 z3 z4), orthog(z4) robust
rec `post' c_fe_rob_z4_stat    e(cstat)
rec `post' c_fe_rob_z4_p       e(cstatp)

* Redundancy after 2SLS
quietly ivreg2 `F1', redundant(z3)
rec `post' red_f1_iid_z3_stat  e(redstat)
rec `post' red_f1_iid_z3_p     e(redp)
rec `post' red_f1_iid_z3_df    e(reddf)
quietly ivreg2 `F1', redundant(z3) robust
rec `post' red_f1_rob_z3_stat  e(redstat)
rec `post' red_f1_rob_z3_p     e(redp)
quietly ivreg2 `F1', redundant(z3) cluster(g)
rec `post' red_f1_cl_z3_stat   e(redstat)
rec `post' red_f1_cl_z3_p      e(redp)
quietly ivreg2 `F2', redundant(z2 z3)
rec `post' red_f2_iid_z2z3_stat e(redstat)
rec `post' red_f2_iid_z2z3_p   e(redp)
rec `post' red_f2_iid_z2z3_df  e(reddf)
quietly ivreg2 `F2', redundant(z2 z3) robust
rec `post' red_f2_rob_z2z3_stat e(redstat)
rec `post' red_f2_rob_z2z3_p   e(redp)
quietly ivreg2 `F2', redundant(z2 z3) cluster(g)
rec `post' red_f2_cl_z2z3_stat e(redstat)
rec `post' red_f2_cl_z2z3_p    e(redp)

* C and redundancy after two-step GMM
quietly ivreg2 `F1', gmm2s robust orthog(z4) redundant(z4)
rec `post' c_gmm_rob_z4_stat   e(cstat)
rec `post' c_gmm_rob_z4_p      e(cstatp)
rec `post' red_gmm_rob_z4_stat e(redstat)
rec `post' red_gmm_rob_z4_p    e(redp)
quietly ivreg2 `F1', gmm2s robust orthog(z3 z4)
rec `post' c_gmm_rob_z3z4_stat e(cstat)
rec `post' c_gmm_rob_z3z4_p    e(cstatp)
quietly ivreg2 `F1', gmm2s orthog(z4)
rec `post' c_gmm_iid_z4_stat   e(cstat)

* Pagan-Hall (ivhettest) after 2SLS
capture program drop rechet
program define rechet
    args post stub
    post `post' ("`stub'_ph")      (r(ph))      ("")
    post `post' ("`stub'_php")     (r(php))     ("")
    post `post' ("`stub'_phnorm")  (r(phnorm))  ("")
    post `post' ("`stub'_phnormp") (r(phnormp)) ("")
    post `post' ("`stub'_wk")      (r(nr2))     ("")
    post `post' ("`stub'_wkp")     (r(nr2p))    ("")
    post `post' ("`stub'_bp")      (r(bpg))     ("")
    post `post' ("`stub'_bpp")     (r(bpgp))    ("")
    post `post' ("`stub'_df")      (r(df))      ("")
end
quietly ivreg2 `F1'
foreach s in ivlev ivsq ivcp fitlev fitsq {
    quietly ivhettest, `s' all
    rechet `post' ph_f1_iid_`s'
}
quietly ivreg2 `F2', robust
quietly ivhettest z1 z2, all
rechet `post' ph_f2_rob_z1z2
quietly ivreg2 `F1', gmm2s robust
rec `post' gmm_f1_rob_b_d1 _b[d1]
quietly ivhettest, all
rechet `post' ph_gmm_f1_rob_ivlev
quietly ivhettest, fitsq all
rechet `post' ph_gmm_f1_rob_fitsq
quietly ivreg2 `F2', gmm2s cluster(g)
quietly ivhettest, ivsq all
rechet `post' ph_gmm_f2_cl_ivsq
quietly ivreg2 `F1', gmm2s robust bw(3)
quietly ivhettest, fitlev all
rechet `post' ph_gmm_f1_hac3_fitlev

* Cumby-Huizinga (ivactest / actest) after 2SLS
capture program drop recac
program define recac
    args post stub
    post `post' ("`stub'_chi2") (r(chi2)) ("")
    post `post' ("`stub'_p")    (r(p))    ("")
    post `post' ("`stub'_df")   (r(df))   ("")
end
quietly ivreg2 `F1'
quietly ivactest
recac `post' ch_f1_ivactest_s1
quietly ivactest, s(3)
recac `post' ch_f1_ivactest_s3
quietly actest, lags(2 3)
recac `post' ch_f1_actest_q1s2_iid
* actest 2.0.16 aborts with r(3301) in minbw95() when the largest lag is 1
* and robust is on (after displaying the statistic), so the lag-1 statistic
* is read from the first row of r(results) of the lags(2) call.
quietly actest, lags(2) robust
matrix R = r(results)
post `post' ("ch_f1_actest_q0s1_rob_chi2") (R[1,3]) ("")
post `post' ("ch_f1_actest_q0s1_rob_p")    (R[1,4]) ("")
recac `post' ch_f1_actest_q0s2_rob
quietly actest, lags(3) robust
recac `post' ch_f1_actest_q0s3_rob
quietly actest, lags(2 3) robust
recac `post' ch_f1_actest_q1s2_rob
quietly actest, lags(3 4) robust
recac `post' ch_f1_actest_q2s2_rob
quietly ivreg2 `F2', robust
quietly actest, lags(2 4) robust
recac `post' ch_f2rob_actest_q1s3_rob
quietly ivreg2 `F1', robust bw(4)
quietly actest, lags(4) robust bw(5) kernel(parzen)
recac `post' ch_f1hac_actest_q0s4_rob_parzen5
quietly actest, lags(1 3) bw(2) kernel(tukey-hanning)
recac `post' ch_f1hac_actest_q0s3_iid_thann2
quietly ivreg2 `F1', gmm2s robust
quietly actest, lags(3) robust
recac `post' ch_gmm_f1_q0s3_rob
quietly actest, lags(2 4) robust bw(3) kernel(bartlett)
recac `post' ch_gmm_f1_q1s3_rob_bartlett3

* ---------------------------------------------------------------- lutkepohl
import delimited using "ivdiag_lutkepohl.csv", clear case(preserve) asdouble
tsset t
local FL "investment (income = L(1/2).income)"
quietly ivreg2 `FL', robust bw(5)
quietly actest, lags(8)
recac `post' ch_lut_q0s8_iid
quietly actest, lags(8) robust bw(4) kernel(bartlett)
recac `post' ch_lut_q0s8_rob_bartlett4
quietly actest, lags(8) bw(4) kernel(bartlett)
recac `post' ch_lut_q0s8_iid_bartlett4
quietly actest, lags(3 6) robust bw(3) kernel(parzen)
recac `post' ch_lut_q2s4_rob_parzen3
quietly actest, lags(4) robust bw(2.5) kernel(qs)
recac `post' ch_lut_q0s4_rob_qs25
quietly actest, lags(4) robust bw(3) kernel(thann)
recac `post' ch_lut_q0s4_rob_thann3
quietly actest, lags(4) robust bw(2.5) kernel(bartlett)
recac `post' ch_lut_q0s4_rob_bartlett25
quietly actest, lags(2 5) bw(2) kernel(truncated)
recac `post' ch_lut_q1s4_iid_truncated2
quietly ivreg2 `FL', gmm2s robust bw(3)
quietly actest, lags(4) robust
recac `post' ch_lutgmm_q0s4_rob
quietly actest, lags(4) robust bw(3) kernel(bartlett)
recac `post' ch_lutgmm_q0s4_rob_bartlett3
quietly actest, lags(2 4)
recac `post' ch_lutgmm_q1s3_iid

postclose `post'
use "_ivdiag_tmp", clear
format value %24.17g
export delimited using "ivdiag_Stata.csv", replace
erase "_ivdiag_tmp.dta"
