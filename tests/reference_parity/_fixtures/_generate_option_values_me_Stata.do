* Mixed models: ordered outcomes with random slopes, and standard errors
* clustered above the group (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_me_Stata.do
* Reads glmm_multilevel_data.csv. 13 points of quadrature per random effect:
* Stata holds the nodes fixed within a Newton step, so with fewer points it does
* not stop at the maximum. The other families and structures are compared with
* glmmTMB (_generate_option_values_me_R.R). With 21 points or more meoprobit
* reports "initial values not feasible".
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_me_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

program put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    file write $H "`key',ll," %24.16g (e(ll)) "," _n
end
program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end

import delimited using "`fx'/glmm_multilevel_data.csv", clear asdouble
local agq intmethod(mcaghermite) intpoints(13) tolerance(1e-11) ltolerance(1e-14) nrtolerance(1e-12) iterate(200)
foreach c in "meologit yord" "meoprobit yord" {
    tokenize `c'
    foreach s in identity independent unstructured {
        fit `s'_`1' `1' `2' x grp || cl: x, covariance(`s') `agq'
    }
    fit slope_`1' `1' `2' x grp || cl: x, noconstant `agq'
}
foreach c in "meprobit ybin" "mecloglog ybin" "mepoisson ycnt" "menbreg ycnt" "meologit yord" "meoprobit yop" {
    tokenize `c'
    fit cluster_`1' `1' `2' x grp || cl:, vce(cluster reg) `agq'
}
fit cluster_megamma meglm ygam x grp || cl:, family(gamma) link(log) vce(cluster reg) `agq'
fit gauss_meglm meglm ycon x grp || cl:, family(gaussian) link(identity) vce(cluster reg) `agq'
file close `h'
