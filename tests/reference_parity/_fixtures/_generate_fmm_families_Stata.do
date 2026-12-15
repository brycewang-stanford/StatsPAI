* Reference for the families of sp.fmm beyond regress / logit / poisson:
* Stata 18 fmm with nbreg (mean and constant dispersion), glm gamma with a
* log link, tobit (one and two limits), probit, cloglog, ologit, oprobit,
* mlogit and streg (weibull PH and AFT, exponential, lognormal,
* loglogistic), with lcprob(), lcbase() and OIM / robust / cluster
* covariances, on fmm_families.csv (written by
* _generate_fmm_families_data.py).
*
* Each fit starts from the simulated class, whose numbering is StatsPAI's
* default class order, with tightened convergence criteria.
*
* Dumped per case: e(b), e(V), e(ll), e(N), e(rank), estat lcprob,
* estat lcmean, and r(b), r(V) of up to three margins calls.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_fmm_families_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/fmm_families_Stata.json", write replace text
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
    * _case fh key "options" "model" ["margins 1" "margins 2" "margins 3"]
    args fh key opts model m1 m2 m3
    local TOL "nrtolerance(1e-13) tolerance(1e-10) ltolerance(1e-13)"
    fmm 2, `opts' startvalues(classid cls) `TOL': `model'
    assert e(converged) == 1
    tempname B V S
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    file write `fh' "," _n `""`key'": {"ll": "' %24.17e (e(ll)) `", "N": "' (e(N)) `", "rank": "' (e(rank))
    file write `fh' `", "b": "'
    _wmat `fh' `B'
    file write `fh' `", "V": "'
    _wmat `fh' `V'
    quietly estat lcprob
    matrix `S' = r(table)
    matrix `S' = `S'[1..2, 1...]
    file write `fh' `", "lcprob": "'
    _wmat `fh' `S'
    quietly estat lcmean
    matrix `S' = r(table)
    matrix `S' = `S'[1..2, 1...]
    file write `fh' `", "lcmean": "'
    _wmat `fh' `S'
    forvalues i = 1/3 {
        if `"`m`i''"' != "" {
            margins, `m`i''
            matrix `S' = r(b) \ vecdiag(r(V))
            file write `fh' `", "margins`i'": "'
            _wmat `fh' `S'
        }
    }
    file write `fh' "}"
end

import delimited "`DIR'/fmm_families.csv", clear asdouble
local A "dydx(x1 x2)"
local C "dydx(x1) predict(mu class(1)) predict(mu class(2))"
_case `fh' gamma "" "glm yg x1 x2, family(gamma) link(log)" "`A'" "`C'" "at(x1=(0 1))"
_case `fh' gamma_lcprob_robust "lcprob(z) vce(robust)" "glm yg x1 x2, family(gamma) link(log)" "dydx(x1 z)" "dydx(z) predict(classpr class(1)) predict(classpr class(2))" "predict(classpr class(2)) at(z=1)"
_case `fh' gamma_factor "" "glm yg x1 i.f, family(gamma) link(log)" "dydx(f)" "dydx(x1) atmeans"
_case `fh' nb2 "" "nbreg yn2 x1 x2" "`A'" "`C'"
_case `fh' nb2_lcprob_cluster "lcprob(z) vce(cluster g)" "nbreg yn2 x1 x2" "dydx(x1)"
_case `fh' nb1 "" "nbreg yn1 x1 x2, dispersion(constant)" "`A'"
_case `fh' tobit_ll "lcprob(z)" "tobit yt x1 x2, ll(0)" "`A'"
_case `fh' tobit_both "" "tobit yt x1 x2, ll(0) ul(5)" "`A'"
_case `fh' probit "lcprob(z)" "probit yp x1 x2" "`A'"
_case `fh' cloglog "lcprob(z)" "cloglog ycl x1" "dydx(x1)"
_case `fh' ologit "lcprob(z)" "ologit yo x1 x2" "dydx(x1)"
_case `fh' ologit_lcbase "lcprob(z) lcbase(2)" "ologit yo x1 x2"
_case `fh' oprobit "lcprob(z)" "oprobit yop x1 x2" "dydx(x1)"
_case `fh' mlogit "lcprob(z)" "mlogit ym x1 x2" "dydx(x1)" "dydx(x1) predict(mu class(1) outcome(ym 2))"
_case `fh' mlogit_base1 "lcprob(z)" "mlogit ym x1 x2, baseoutcome(1)"

stset tw, failure(dtw)
_case `fh' weibull_ph "" "streg x1 x2, distribution(weibull)" "`A'"
_case `fh' weibull_aft "lcprob(z)" "streg x1 x2, distribution(weibull) time" "dydx(x1)"
stset te, failure(dte)
_case `fh' exponential "lcprob(z)" "streg x1, distribution(exponential)" "dydx(x1)"
stset tl, failure(dtl)
_case `fh' lognormal "" "streg x1, distribution(lognormal)" "dydx(x1)"
stset tg, failure(dtg)
_case `fh' loglogistic "" "streg x1, distribution(loglogistic)" "dydx(x1)"

file write `fh' _n "}" _n
file close `fh'
