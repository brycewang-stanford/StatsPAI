* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_option_values_iv_parity.py
*
* ivregress 2sls / liml / gmm under analytic and sampling weights, crossed with
* the variance words and, for gmm, with the weighting matrix.  Data: the
* committed iv_weights_data.csv (twenty outcomes are missing).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_iv_Stata.do
* ---------------------------------------------------------------------------
version 18
clear all
set more off
local fix "tests/reference_parity/_fixtures"
import delimited using "`fix'/iv_weights_data.csv", clear asdouble

file open fh using "`fix'/option_values_iv_Stata.csv", write replace text
file write fh "key,coef,b,se" _n

capture program drop fit
program define fit
    gettoken key 0 : 0
    capture noisily quietly `0'
    if _rc {
        file write fh "`key',ERROR `=_rc',.,." _n
        exit
    }
    foreach t in d x1 _cons {
        file write fh "`key',`t'," %24.16g (_b[`t']) "," %24.16g (_se[`t']) _n
    }
end

foreach w in aw pw {
    foreach m in 2sls liml {
        foreach s in small large {
            local sm = cond("`s'" == "small", "small", "")
            if "`w'" == "aw" {
                fit `m'_`w'_unadjusted_`s' ivregress `m' y x1 (d = z1 z2) [`w'=w], vce(unadjusted) `sm'
            }
            fit `m'_`w'_robust_`s' ivregress `m' y x1 (d = z1 z2) [`w'=w], vce(robust) `sm'
            fit `m'_`w'_cluster_`s' ivregress `m' y x1 (d = z1 z2) [`w'=w], vce(cluster g) `sm'
        }
    }
    foreach s in small large {
        local sm = cond("`s'" == "small", "small", "")
        fit gmm_`w'_robust_`s' ivregress gmm y x1 (d = z1 z2) [`w'=w], wmatrix(robust) vce(robust) `sm'
        fit gmm_`w'_cluster_`s' ivregress gmm y x1 (d = z1 z2) [`w'=w], wmatrix(cluster g) vce(cluster g) `sm'
        fit igmm_`w'_robust_`s' ivregress gmm y x1 (d = z1 z2) [`w'=w], wmatrix(robust) vce(robust) igmm eps(1e-13) weps(1e-13) iterate(500) `sm'
    }
}
file close fh
