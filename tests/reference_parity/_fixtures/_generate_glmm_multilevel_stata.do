* Stata reference for tests/reference_parity/test_glmm_multilevel_parity.py.
* Reads glmm_multilevel_data.csv, writes glmm_multilevel_Stata.json: e(ll),
* e(b) and the standard errors (diagonal of e(V)) keyed by colfullnames.
* Run from this directory (Stata 18): stata-mp -b do _generate_glmm_multilevel_stata.do
version 18
clear all
set more off
set processors 2
set type double
import delimited using "glmm_multilevel_data.csv", clear asdouble
global TIGHT "tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-10) iterate(200)"
global MC "intmethod(mcaghermite)"
tempname fh
file open `fh' using "glmm_multilevel_Stata.json", write replace text
global FH `fh'
file write $FH "{"  _n `""_stata_version": "`c(stata_version)'""'

capture program drop dump
program define dump
    syntax , spec(string)
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = colsof(`b')
    local ncl = cond(missing(e(N_clust)), 0, e(N_clust))
    file write $FH "," _n `""`spec'": {"ll": "' %23.16e (e(ll)) `", "converged": "' (e(converged)) `", "n_clust": "' (`ncl') `", "cmd": "`e(cmdline)'""'
    foreach w in b se {
        file write $FH `", "`w'": {"'
        forvalues j = 1/`k' {
            local nm : word `j' of `names'
            local sep = cond(`j' < `k', ", ", "")
            if "`w'" == "b"  file write $FH `""`nm'": "' %23.16e (`b'[1,`j']) "`sep'"
            if "`w'" == "se" file write $FH `""`nm'": "' %23.16e (sqrt(`V'[`j',`j'])) "`sep'"
        }
        file write $FH "}"
    }
    file write $FH "}"
end

capture program drop runfit
program define runfit
    gettoken spec 0 : 0
    display _n(2) "=== `spec': `0'"
    `0' $TIGHT
    dump, spec(`spec')
end

* estat icc of the last fit: r(icc2), r(icc3) ... with standard errors
capture program drop iccout
program define iccout
    args spec nlev
    estat icc
    file write $FH "," _n `""icc_`spec'": {"'
    forvalues j = `nlev'(-1)2 {
        local sep = cond(`j' > 2, ", ", "")
        file write $FH `""`r(label`j')'": ["' %23.16e (r(icc`j')) ", " %23.16e (r(se`j')) "]`sep'"
    }
    file write $FH "}"
end

* --- nested levels, mode-curvature adaptive quadrature --------------------
foreach k in 3 7 15 {
    runfit n3_logit_q`k' melogit ybin x grp || cl: || sub:, $MC intpoints(`k')
}
iccout n3_logit_q15 3
matrix B15 = e(b)
runfit n3_logit_lap melogit ybin x grp || cl: || sub:, intmethod(laplace)
runfit n3_logit_mv15 melogit ybin x grp || cl: || sub:, intpoints(15)
matrix b_logit = B15
runfit n3_pois_q15 mepoisson ycnt x grp || cl: || sub:, $MC intpoints(15)
matrix b_pois = e(b)
runfit n3_probit_q15 meprobit ybin x grp || cl: || sub:, $MC intpoints(15)
matrix b_probit = e(b)
iccout n3_probit_q15 3
* 25 points, from the 15-point solution (the default start fails for Poisson)
runfit n3_logit_q25 melogit ybin x grp || cl: || sub:, $MC intpoints(25) from(b_logit)
runfit n3_probit_q25 meprobit ybin x grp || cl: || sub:, $MC intpoints(25) from(b_probit)
runfit n3_pois_q25 mepoisson ycnt x grp || cl: || sub:, $MC intpoints(25) from(b_pois)
runfit n3_olog_q15 meologit yord x grp || cl: || sub:, $MC intpoints(15)
iccout n3_olog_q15 3
runfit n3_slope_q9 melogit ybin x grp || cl: x, covariance(unstructured) || sub:, $MC intpoints(9)
* --- crossed factors, Laplace ---------------------------------------------
runfit cr_logit melogit ycr x grp || _all: R.rater || cl:, intmethod(laplace)
* --- robust / cluster covariance ------------------------------------------
* 30 points: Stata's Newton steps hold the adaptive nodes fixed, which moves its
* solution by the quadrature error, 3e-6 at 12 points and nothing at 30
global Q30 "$MC intpoints(30)"
foreach v in oim rob clu {
    local vce = cond("`v'" == "oim", "", cond("`v'" == "rob", "vce(robust)", "vce(cluster reg)"))
    runfit logit_`v'  melogit ybin x grp || cl:, $Q30 `vce'
    runfit pois_`v'   mepoisson ycnt x grp || cl:, $Q30 `vce'
    runfit nb_`v'     menbreg ynb x grp || cl:, $Q30 `vce'
    runfit gam_`v'    meglm ygam x grp || cl:, family(gamma) link(log) $Q30 `vce'
    runfit olog_`v'   meologit yord x grp || cl:, $Q30 `vce'
    runfit oprob_`v'  meoprobit yop x grp || cl:, $Q30 `vce'
    runfit probit_`v' meprobit ybin x grp || cl:, $Q30 `vce'
    runfit clog_`v'   mecloglog ybin x grp || cl:, $Q30 `vce'
    if "`v'" == "oim" iccout clog_oim 2
}
runfit gauss_rob meglm ycon x grp || cl:, family(gaussian) $Q30 vce(robust)
runfit slope_rob melogit ybin x grp || cl: x, covariance(unstructured) $Q30 vce(robust)
runfit n3_logit_rob melogit ybin x grp || cl: || sub:, $MC intpoints(25) from(b_logit) vce(robust)
runfit n3_pois_clu mepoisson ycnt x grp || cl: || sub:, $MC intpoints(25) from(b_pois) vce(cluster reg)
file write $FH _n "}" _n
file close $FH
