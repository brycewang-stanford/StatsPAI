* Limited dependent variable models: variance, weight and equation options
* that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_ldv_Stata.do
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
global fx `fx'
tempname h
file open `h' using "`fx'/option_gaps_ldv_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

* every free coefficient of the last fit, in the order of e(b)
capture program drop put
program define put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        if `V'[`k',`k'] == 0 & `b'[1,`k'] == 0 continue
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
capture program drop fit
program define fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end
capture program drop mfx
program define mfx
    args key opts
    margins, dydx(x1 x2) `opts'
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    forvalues k = 1/2 {
        file write $H "`key',x`k'," %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end

import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
local tight tolerance(1e-10) ltolerance(1e-15) nrtolerance(1e-14)
foreach m in probit logit cloglog {
    foreach v in "oim" "robust" "cluster g" "opg" {
        local k = word("`v'", 1)
        fit `m'_`k' `m' bin x1 x2, vce(`v') `tight'
    }
    `m' bin x1 x2, `tight'
    mfx `m'_mean "atmeans"
    mfx `m'_at "at(x1=0.5 x2=-0.25)"
    mfx `m'_average ""
}
foreach m in ologit oprobit {
    fit `m'_cluster `m' ord x1 x2, vce(cluster g) `tight'
}
foreach v in "oim" "robust" "cluster g" {
    local k = word("`v'", 1)
    fit tobit_`k' tobit tob x1 x2, ll(0) vce(`v') `tight'
    fit heckman_`k' heckman ysel x1 x2, select(sel = x1 x2 z) vce(`v') `tight'
    fit heckprobit_`k' heckprobit bsel x1 x2, select(sel = x1 x2 z) vce(`v') `tight'
    fit hetprobit_`k' hetprobit bin x1 x2, het(x2) vce(`v') `tight'
    fit hetprobitnc_`k' hetprobit bin x1 x2, het(x2) noconstant vce(`v') `tight'
    fit hetregress_`k' hetregress yc x1 x2, het(x2) vce(`v') `tight'
    fit ivprobit_`k' ivprobit ivb x1 x2 (w = z), vce(`v') `tight'
    fit ivtobit_`k' ivtobit ivt x1 x2 (w = z), ll(0) vce(`v') `tight'
    fit tnbreg_`k' tnbreg pos x1 x2, ll(0) vce(`v') `tight'
    fit tpoisson_`k' tpoisson pos x1 x2, ll(0) vce(`v') `tight'
    fit intreg_`k' intreg lo hi x1 x2, vce(`v') `tight'
    fit biprobit_`k' biprobit (bin = x1 x2) (bin2 = x1 z), vce(`v') `tight'
    fit betareg_`k' betareg prop x1 x2, scale(x2) vce(`v') `tight'
    fit etpoisson_`k' etpoisson ycnt x1, treat(bin2 = x1 z) vce(`v') `tight'
    fit slogit_`k' slogit cat x1 x2, vce(`v') `tight'
    fit gnbreg_`k' gnbreg cnt x1 x2, lnalpha(x2) vce(`v') `tight'
    fit clogit_`k' clogit bin x1 x2, group(g) vce(`v') `tight'
}
foreach l in logit probit {
    fit fracreg`l'_robust fracreg `l' prop x1 x2, vce(robust) `tight'
    fit fracreg`l'_cluster fracreg `l' prop x1 x2, vce(cluster g) `tight'
}
* extended regressions: weights, kinds of endogenous variable, treatment options
foreach w in fw pw {
    fit eregress_`w' eregress yc x1 x2 [`w'=`w'], endogenous(w = x1 z) `tight'
    fit eprobit_`w' eprobit bin x1 x2 [`w'=`w'], endogenous(w = x1 z) `tight'
    fit eoprobit_`w' eoprobit ord x1 x2 [`w'=`w'], endogenous(w = x1 z) `tight'
    fit eintreg_`w' eintreg lo hi x1 x2 [`w'=`w'], endogenous(w = x1 z) `tight'
    fit gnbreg_`w' gnbreg cnt x1 x2 [`w'=`w'], lnalpha(x2) `tight'
    fit bipr_`w' biprobit (bin = x1 x2) (bin2 = x1 z) [`w'=`w'], `tight'
}
local yeregress yb
local yeprobit bin
local yeoprobit ord
local yeintreg lo hi
foreach m in eregress eprobit eoprobit eintreg {
    fit `m'_kindprobit `m' `y`m'' x1, endogenous(wb = x1 z, probit) `tight'
    fit `m'_kindoprobit `m' `y`m'' x1, endogenous(wo = x1 z, oprobit) `tight'
    fit `m'_nomain `m' `y`m'' x1, endogenous(w = x1 z, nomain) `tight'
    fit `m'_entreat `m' `y`m'' x1, entreat(wb = x1 z) `tight'
    fit `m'_nointeract `m' `y`m'' x1, entreat(wb = x1 z, nointeract) `tight'
    fit `m'_pocorr `m' `y`m'' x1, entreat(wb = x1 z, pocorrelation) `tight'
}
fit eoprobit_nocuts eoprobit ord x1, entreat(wb = x1 z, nocutsinteract) `tight'
fit eoprobit_neither eoprobit ord x1, entreat(wb = x1 z, nointeract nocutsinteract) `tight'
file close `h'
