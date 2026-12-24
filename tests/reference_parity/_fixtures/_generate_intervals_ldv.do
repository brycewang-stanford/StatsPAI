* ---------------------------------------------------------------------------
* Stata p-values and confidence limits for the likelihood family
* (tests/reference_parity/test_intervals_ldv_parity.py): logit, probit,
* poisson, nbreg, glm, tobit, heckman, qreg, qreg2, ppmlhdfe.
*
* Requires Stata 18 with ppmlhdfe, qreg2 (SSC).
* Run from this directory:  stata-mp -b do _generate_intervals_ldv.do
* Reads vce_grammar_data.csv, ldv_design_data.csv, glm_gamma_dispersion.csv,
* qreg_cluster_data.csv, ../../stata_translation_holdout/holdout_cross.csv.
* Writes intervals_ldv_Stata.csv.
* ---------------------------------------------------------------------------
version 18
clear all
set more off
set processors 1
set type double
run _intervals_dump.do
iv_open "intervals_ldv_Stata.csv"
local tight tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)

* --- one cross-section of 1200 rows, 40 clusters ---
import delimited "vce_grammar_data.csv", clear asdouble
foreach v in oim robust cluster {
    local o = cond("`v'" == "oim", "", cond("`v'" == "robust", "vce(robust)", "vce(cluster g)"))
    iv_run logit_`v'    logit yb x1 x2, `o' `tight'
    iv_run probit_`v'   probit yp x1 x2, `o' `tight'
    iv_run poisson_`v'  poisson yc x1 x2, `o' `tight'
    iv_run nbreg_`v'    nbreg ynb x1 x2, `o' `tight'
    iv_run nb1_`v'      nbreg ynb x1 x2, dispersion(constant) `o' `tight'
    iv_run glm_gaussian_identity_`v'   glm yl x1 x2, family(gaussian) `o' `tight'
    iv_run glm_gaussian_log_`v'        glm yl x1 x2, family(gaussian) link(log) `o' `tight'
    iv_run glm_binomial_logit_`v'      glm yb x1 x2, family(binomial) `o' `tight'
    iv_run glm_binomial_probit_`v'     glm yp x1 x2, family(binomial) link(probit) `o' `tight'
    iv_run glm_binomial_cloglog_`v'    glm yb x1 x2, family(binomial) link(cloglog) `o' `tight'
    iv_run glm_poisson_log_`v'         glm yc x1 x2, family(poisson) `o' `tight'
}

import delimited "glm_gamma_dispersion.csv", clear asdouble
iv_run glm_gamma_log             glm y x1 x2, family(gamma) link(log) `tight' iterate(200)
iv_run glm_inverse_gaussian_log  glm y x1 x2, family(igaussian) link(log) `tight' iterate(200)

* --- weights: importance / frequency (model based), sampling ---
import delimited "../../stata_translation_holdout/holdout_cross.csv", clear asdouble case(preserve)
gen double pos = cnt + 0.5
gen int    h   = mod(_n, 13) + 1
gen int    r   = mod(_n, 5) + 1
foreach m in "logit yb" "probit yb" "poisson cnt" {
    local c = word("`m'", 1)
    iv_run `c'_iw         `m' x1 x2 [iw=w], `tight'
    iv_run `c'_fw         `m' x1 x2 [fw=fw], `tight'
    iv_run `c'_pw         `m' x1 x2 [pw=w], `tight'
    iv_run `c'_pw_cluster `m' x1 x2 [pw=w], vce(cluster g) `tight'
}
iv_run poisson_exposure  poisson cnt x1 x2, exposure(pos) `tight'
iv_run ppml_robust       ppmlhdfe cnt x1 x2, absorb(k) vce(robust) tolerance(1e-12)
iv_run ppml_cluster      ppmlhdfe cnt x1 x2, absorb(k) vce(cluster g) tolerance(1e-12)
iv_run ppml_pw           ppmlhdfe cnt x1 x2 [pw=w], absorb(k) vce(robust) tolerance(1e-12)
iv_run ppml_pw_cluster   ppmlhdfe cnt x1 x2 [pw=w], absorb(k) vce(cluster g) tolerance(1e-12)
iv_run ppml_multi_robust  ppmlhdfe cnt x1 x2, absorb(k g) vce(robust) tolerance(1e-12)
iv_run ppml_multi_cluster ppmlhdfe cnt x1 x2, absorb(k g) vce(cluster g) tolerance(1e-12)
iv_run ppml_twoway        ppmlhdfe cnt x1 x2, absorb(k) vce(cluster g h) tolerance(1e-12)
iv_run ppml_multi_twoway  ppmlhdfe cnt x1 x2, absorb(k r) vce(cluster g h) tolerance(1e-12)

* --- censored, selected and quantile regression: 1200 rows, 48 clusters ---
import delimited "ldv_design_data.csv", clear asdouble
foreach v in oim robust cluster pw pw_cluster {
    local w = cond(substr("`v'", 1, 2) == "pw", "[pw=w]", "")
    local o = cond("`v'" == "robust", "vce(robust)", cond(strpos("`v'", "cluster"), "vce(cluster g)", ""))
    iv_run tobit_left_`v'  tobit y x1 x2 `w', ll(0) `o' `tight'
    iv_run tobit_right_`v' tobit y2 x1 x2 `w', ul(1.5) `o' `tight'
    iv_run tobit_two_`v'   tobit y2 x1 x2 `w', ll(0) ul(1.5) `o' `tight'
    iv_run heckman_`v'     heckman yh x1 x2 `w', select(s = x1 x2 z3) `o' `tight'
}
iv_run heckman_twostep heckman yh x1 x2, select(s = x1 x2 z3) twostep
foreach q in 25 50 {
    iv_run qreg_`q'_iid    qreg yq x1 x2, quantile(0.`q')
    iv_run qreg_`q'_robust qreg yq x1 x2, quantile(0.`q') vce(robust)
    iv_run qreg_`q'_pw     qreg yq x1 x2 [pw=w], quantile(0.`q')
}
import delimited "qreg_cluster_data.csv", clear asdouble
iv_run qreg2_kernel  qreg2 y x1 x2, quantile(0.5)
iv_run qreg2_cluster qreg2 y x1 x2, quantile(0.5) cluster(g)
file close IV
