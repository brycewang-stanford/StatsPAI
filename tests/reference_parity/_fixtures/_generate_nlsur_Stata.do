* Reference for sp.nlsur: Stata 18's nlsur on latent_models.csv (written by
* _generate_latent_models_data.py) with eps(1e-13).
*
* Dumped per case: e(b), diag of e(V), e(Sigma), e(ll), e(N), and per
* equation e(rmse_#) and e(r2_#).
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_nlsur_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/nlsur_Stata.json", write replace text
file write `fh' "{" _n `""stata_version": "`c(stata_version)'""'

capture program drop _wmat
program define _wmat
    args fh M
    file write `fh' "["
    forvalues i = 1/`=rowsof(`M')' {
        if `i' > 1 file write `fh' ", "
        file write `fh' "["
        forvalues j = 1/`=colsof(`M')' {
            if `j' > 1 file write `fh' ", "
            file write `fh' %22.15e (`M'[`i', `j'])
        }
        file write `fh' "]"
    }
    file write `fh' "]"
end

capture program drop _case
program define _case
    args fh key cmd
    `cmd' eps(1e-13)
    tempname B V S
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    matrix `S' = e(Sigma)
    file write `fh' "," _n `""`key'": {"ll": "' %24.17e (e(ll)) `", "N": "' (e(N))
    file write `fh' `", "params": ""' "`e(params)'" `"""'
    file write `fh' `", "b": "'
    _wmat `fh' `B'
    file write `fh' `", "V": "'
    _wmat `fh' `V'
    file write `fh' `", "Sigma": "'
    _wmat `fh' `S'
    file write `fh' `", "rmse": ["' %22.15e (e(rmse_1)) ", " %22.15e (e(rmse_2)) "]"
    file write `fh' `", "r2": ["' %22.15e (e(r2_1)) ", " %22.15e (e(r2_2)) "]}"
end

import delimited using "`DIR'/latent_models.csv", clear case(preserve)
gen byte one = 1
local A "(k1 = exp({a: x z one})) (k2 = exp({b: x one}))"
local B "(cost = {a=1}*exp({c}*x)) (visits = {d} + {c}*x)"
* without this nlsur does not see that d is a constant and reports an
* uncentered R-squared
local H "hasconstants(. d)"
foreach m in nls fgnls ifgnls {
    _case `fh' exp_`m' "nlsur `A', `m'"
    _case `fh' exp_`m'_robust "nlsur `A', `m' vce(robust)"
    _case `fh' exp_`m'_cluster "nlsur `A', `m' vce(cluster g)"
    _case `fh' shared_`m' "nlsur `B', `H' `m'"
    _case `fh' shared_`m'_cluster "nlsur `B', `H' `m' vce(cluster g)"
}
file write `fh' _n "}" _n
file close `fh'
