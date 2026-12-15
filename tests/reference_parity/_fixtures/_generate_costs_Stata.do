* Reference for sp.gengam and sp.pglm on costs.csv (written by
* _generate_costs_data.py):
*   - Stata 18 streg, distribution(ggamma) time, with margins;
*   - pglm of the Stata Journal (SJ 5-4, st0092), which needs matewmf
*     (STB-56, dm79). Install both first and point PLUS at them:
*       net install st0092, from(https://www.stata-journal.com/software/sj5-4)
*       net install dm79, from(http://www.stata.com/stb/stb56)
*   - Stata 18 gmm on the same estimating equations (with weights pglm
*     returned the unweighted estimates).
*
* pglm does not reach a tolerance below about 4e-7 on these data, so its
* estimates are compared to 2e-6 standard errors.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_costs_Stata.do
version 18
set type double
clear all
set more off
set processors 2
if "$REFADO" != "" sysdir set PLUS "$REFADO"

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/costs_Stata.json", write replace text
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

capture program drop _dump
program define _dump
    * _dump fh key : the estimates in memory
    args fh key
    tempname B V
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    file write `fh' "," _n `""`key'": {"N": "' (e(N)) `", "b": "'
    _wmat `fh' `B'
    file write `fh' `", "V": "'
    _wmat `fh' `V'
    if e(ll) < . file write `fh' `", "ll": "' %24.17e (e(ll))
end

capture program drop _first
program define _first
    * _first fh name var : the first six rows
    args fh name v
    sort row
    file write `fh' `", "`name'": ["'
    forvalues i = 1/6 {
        if `i' > 1 file write `fh' ", "
        file write `fh' %20.13e (`v'[`i'])
    }
    file write `fh' "]"
end

capture program drop _margins
program define _margins
    args fh name opts
    margins, `opts'
    tempname S
    matrix `S' = r(b) \ vecdiag(r(V))
    file write `fh' `", "`name'": "'
    _wmat `fh' `S'
end

import delimited using "`DIR'/costs.csv", clear case(preserve) asdouble
generate long row = _n

* ------------------------------------------------------------ gengam
stset spend
local tight "nrtolerance(1e-9) tolerance(1e-9) ltolerance(1e-12)"
streg x1 x2, d(ggamma) time `tight'
_dump `fh' gg
predict mean1, mean time
predict med1, median time
_first `fh' mean mean1
_first `fh' median med1
_margins `fh' me "dydx(x1 x2) predict(mean time)"
test _b[/kappa] = 1
file write `fh' `", "weibull": "' %20.13e (r(chi2))
testnl _b[/kappa] = exp(_b[/lnsigma])
file write `fh' `", "gamma": "' %20.13e (r(chi2)) "}"

streg x1 x2, d(ggamma) time ancillary(x1) `tight'
_dump `fh' gg_scale
predict mean2, mean time
predict med2, median time
_first `fh' mean mean2
_first `fh' median med2
_margins `fh' me "dydx(x1 x2) predict(mean time)"
_margins `fh' me_median "dydx(x1) predict(median time)"
file write `fh' "}"

streg x1 i.x2, d(ggamma) time ancillary(x1) anc2(i.x2) vce(robust) `tight'
_dump `fh' gg_shape
_margins `fh' me "dydx(x1 x2) predict(mean time)"
file write `fh' "}"

streg x1 x2, d(ggamma) time ancillary(x1) vce(cluster grp) `tight'
_dump `fh' gg_cluster
file write `fh' "}"

stset spend [pweight = w]
streg x1 x2, d(ggamma) time ancillary(x1) `tight'
_dump `fh' gg_pw
file write `fh' "}"

* ------------------------------------------------------------ pglm (SJ)
pglm cost x1 x2, conv(1e-6) iter(2000)
_dump `fh' sj_power
pglmpredict mu1, mu se(smu1)
pglmpredict ie1, ie(x2) se(sie1)
pglmpredict me1, me(x1) se(sme1)
foreach v in mu1 smu1 ie1 sie1 me1 sme1 {
    _first `fh' `v' `v'
}
foreach v in ie1 me1 {
    summarize `v', meanonly
    file write `fh' `", "mean_`v'": "' %20.13e (r(mean))
}
file write `fh' "}"
pglm cost x1 x2, conv(1e-6) iter(2000) cluster(grp)
_dump `fh' sj_cluster
file write `fh' "}"
pglm cost x1 x2, conv(1e-6) iter(2000) family(gamma)
_dump `fh' sj_gamma
file write `fh' "}"
pglm visits x1 x2, conv(1e-6) iter(2000) vf(q)
_dump `fh' sj_quadratic
file write `fh' "}"

* ------------------------------------------------------------ gmm
local xb "({b1}*x1 + {b2}*x2 + {b0})"
local m "((1 + {lam=0.7}*`xb')^(1/{lam}))"
local V "({t1=0.65}*`m'^{t2=1.4})"
local r "(cost - `m')"
local e1 "(`r'/`V'*`m'^(1-{lam}))"
local e2 "(`r'/`V'*(`m'^(1-{lam})*`xb'/{lam} - `m'*ln(`m')/{lam}))"
local e3 "((`r'^2 - `V')/`V'^2*`m'^{t2})"
local e4 "((`r'^2 - `V')/`V'*ln(`m'))"
foreach k in robust cluster pw {
    local o "vce(robust)"
    local wt
    if "`k'" == "cluster" local o "vce(cluster grp)"
    if "`k'" == "pw" local wt "[pweight = w]"
    gmm (`e1') (`e2') (`e3') (`e4') `wt', instruments(1: x1 x2) ///
        instruments(2:) instruments(3:) instruments(4:) onestep ///
        winitial(identity) from(b1 0.258 b2 0.557 b0 0.317) `o' ///
        conv_ptol(1e-12) conv_vtol(1e-14) iterate(200)
    _dump `fh' gmm_`k'
    if "`k'" == "robust" {
* margins takes no dydx() after gmm: average the derivative instead
        forvalues j = 1/2 {
            _margins `fh' me_x`j' "expression(_b[/b`j']*(1 + _b[/lam]*(_b[/b1]*x1 + _b[/b2]*x2 + _b[/b0]))^((1 - _b[/lam])/_b[/lam]))"
        }
    }
    file write `fh' "}"
}

file write `fh' _n "}" _n
file close `fh'
