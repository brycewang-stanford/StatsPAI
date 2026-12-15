* Reference for sp.eregress / sp.eprobit / sp.eoprobit / sp.eintreg: Stata 18's
* commands of the same names on erm.csv (written by _generate_erm_data.py),
* with tightened convergence criteria.
*
* Dumped per case: e(b), diag of e(V), e(ll), e(N), and the estimate and
* standard error of estat teffects (ate, atet, pomean) and of up to two
* margins calls.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_erm_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/erm_Stata.json", write replace text
file write `fh' "{" _n `""stata_version": "`c(stata_version)'""'

capture program drop _wmat
program define _wmat
    args fh M
    local cn : colfullnames `M'
    file write `fh' `"{"names": ["'
    local j = 0
    foreach c of local cn {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`c'""'
    }
    file write `fh' "], " `""values": ["'
    forvalues i = 1/`=rowsof(`M')' {
        if `i' > 1 file write `fh' ", "
        file write `fh' "["
        forvalues j = 1/`=colsof(`M')' {
            if `j' > 1 file write `fh' ", "
            local v = `M'[`i', `j']
            if missing(`v') file write `fh' "null"
            else file write `fh' %20.13e (`v')
        }
        file write `fh' "]"
    }
    file write `fh' "]}"
end

capture program drop _case
program define _case
    * _case fh key te(0/1) "command" ["margins 1" "margins 2"]
    args fh key te cmd m1 m2
    `cmd' nrtolerance(1e-12) tolerance(1e-10) ltolerance(1e-13)
    assert e(converged) == 1
    tempname B V S
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    file write `fh' "," _n `""`key'": {"ll": "' %24.17e (e(ll)) `", "N": "' (e(N))
    file write `fh' `", "b": "'
    _wmat `fh' `B'
    file write `fh' `", "V": "'
    _wmat `fh' `V'
    if `te' {
        foreach s in ate atet pomean {
            estat teffects, `s'
            matrix `S' = r(table)
            matrix `S' = `S'[1..2, 1...]
            file write `fh' `", "`s'": "'
            _wmat `fh' `S'
        }
    }
    forvalues i = 1/2 {
        if `"`m`i''"' != "" {
            margins, `m`i''
            matrix `S' = r(b) \ vecdiag(r(V))
            file write `fh' `", "margins`i'": "'
            _wmat `fh' `S'
        }
    }
    file write `fh' "}"
end

import delimited "`DIR'/erm.csv", clear asdouble
local W "endogenous(w = x1 z1)"
local S "select(s = x2 z3)"
_case `fh' reg_endog 0 "eregress ya x1 x2, `W'" "dydx(x1 w)"
_case `fh' reg_endog_cluster 0 "eregress ya x1 x2, `W' vce(cluster g)"
_case `fh' reg_entreat 1 "eregress yb x1 x2, entreat(t = x1 z2)"
_case `fh' reg_entreat_po_robust 1 "eregress yb x1 x2, entreat(t = x1 z2, povariance pocorrelation) vce(robust)"
_case `fh' reg_entreat3 1 "eregress yb x1 x2, entreat(t3 = x1 z2, pocorrelation)"
_case `fh' reg_entreat3_nointeract 1 "eregress yb x1 x2, entreat(t3 = x1 z2, nointeract)"
_case `fh' reg_extreat 1 "eregress yb x1 x2, extreat(t)"
_case `fh' reg_select_endog 0 "eregress ysel x1 x2, `W' `S'"
_case `fh' reg_endog_probit 0 "eregress yb x1 x2, endogenous(t = x1 z2, probit)"
_case `fh' pro_endog 0 "eprobit p1 x1 x2, `W'" "dydx(x1 w)" "dydx(x1 w) predict(pr fix(w))"
_case `fh' pro_entreat 1 "eprobit p2 x1 x2, entreat(t = x1 z2)" "dydx(x1)"
_case `fh' pro_entreat_po_robust 1 "eprobit p2 x1 x2, entreat(t = x1 z2, pocorrelation) vce(robust)"
_case `fh' pro_select_endog 0 "eprobit p1s x1 x2, `W' `S'"
_case `fh' pro_select_entreat 1 "eprobit p1s x1 x2, entreat(t = x1 z2, nointeract) `S'"
_case `fh' pro_endog_entreat 1 "eprobit p1 x1 x2, entreat(t = x1 z2) `W'"
_case `fh' opr_endog 0 "eoprobit o1 x1 x2, `W'" "dydx(x1 w)" "dydx(w) predict(pr fix(w))"
_case `fh' opr_entreat 1 "eoprobit o2 x1 x2, entreat(t = x1 z2)"
_case `fh' int_endog 0 "eintreg lo hi x1 x2, `W'" "dydx(w)"
_case `fh' int_entreat 1 "eintreg lo hi x1 x2, entreat(t = x1 z2, povariance)"

local D "endogenous(s = x2 z3, probit)"
_case `fh' pro_endog_probit 0 "eprobit p2 x1 x2, endogenous(t = x1 z2, probit)" "dydx(x1 t)"
_case `fh' pro_entreat_discrete 1 "eprobit p1 x1 x2, entreat(t = x1 z2) `D'" "dydx(x1)"
_case `fh' reg_entreat_discrete 1 "eregress ya x1 x2, entreat(t = x1 z2, pocorrelation) `D'" "dydx(x1 s)"

file write `fh' _n "}" _n
file close `fh'
