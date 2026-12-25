* Two-step GMM with two-way clustering: ivreg2, gmm2s cluster(g t).
* Data: iv_gmm_twoway_data.csv (40 x 30 clusters; the inclusion-exclusion
* matrix of the moments is positive definite, which ivreg2 requires).
* Last block: vce_menu_data.csv, where it is not, and ivreg2 stops.
* Requires ivreg2 4.1.12, ranktest, ivreghdfe, reghdfe. Run from the
* repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_iv_gmm_twoway_Stata.do
version 18
clear all
set type double
global FIX "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "$FIX/iv_gmm_twoway_Stata.csv", write replace text
file write `fh' "key,term,b,se,p,lo,hi,j,jp" _n

capture program drop _put
program define _put
    args fh key terms
    tempname T
    ereturn display
    matrix `T' = r(table)
    foreach t of local terms {
        file write `fh' "`key',`t'"
        foreach s in b se pvalue ll ul {
            file write `fh' "," %24.17e (`T'["`s'", "`t'"])
        }
        file write `fh' "," %24.17e (e(j)) "," %24.17e (e(jp)) _n
    }
end

import delimited "$FIX/iv_gmm_twoway_data.csv", clear asdouble
foreach sm in "" small {
    local tag = cond("`sm'" == "", "nosmall", "small")
    ivreg2 y x1 (d = z1 z2 z3), gmm2s cluster(g t) `sm'
    _put `fh' "over_`tag'" "d x1 _cons"
    * the same weights given by hand: the sandwich variance
    matrix WG = e(W)
    ivreg2 y x1 (d = z1 z2 z3), wmatrix(WG) cluster(g t) `sm'
    _put `fh' "sandwich_`tag'" "d x1 _cons"
    ivreg2 y x1 (d = z1), gmm2s cluster(g t) `sm'
    _put `fh' "just_`tag'" "d x1 _cons"
}
ivreg2 y x1 (d = z1 z2 z3) [aw=w], gmm2s cluster(g t) small
_put `fh' "over_aw_small" "d x1 _cons"
ivreghdfe y x1 (d = z1 z2 z3), absorb(h) gmm2s cluster(g t)
_put `fh' "over_absorb" "d x1"

* The robust weight matrix with a two-way variance (wmatrix() + cluster())
ivreg2 y x1 (d = z1 z2 z3), robust
predict double e0, resid
matrix accum A = z1 z2 z3 x1 [iw=e0^2]
matrix W = syminv(A/_N)
matrix rownames W = z1 z2 z3 x1 _cons
matrix colnames W = z1 z2 z3 x1 _cons
ivreg2 y x1 (d = z1 z2 z3), wmatrix(W) cluster(g t) small
_put `fh' "robustw_small" "d x1 _cons"

import delimited "$FIX/vce_menu_data.csv", clear asdouble
capture ivreg2 y x1 x2 x3 (d = z1 z2), gmm2s cluster(g yr)
file write `fh' "not_pd_rc,," (_rc) ",,,,," _n
file close `fh'
