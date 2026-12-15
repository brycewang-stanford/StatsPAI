* Reference values for tests/reference_parity/test_survreg_margins_parity.py
* margins after streg and stintreg.
* Stata 18. Run from this folder: do _generate_survreg_margins_Stata.do
* Reads the ldv_margins_*.csv files of _generate_ldv_margins_data.py and
* writes survreg_margins_Stata.csv ("|"-separated: tag|...|estimate|standard error).
version 18
clear all
set more off
file open out using "survreg_margins_Stata.csv", write text replace
set linesize 250
set type double
capture program drop show
program define show
    args tag what
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    local names : colnames `b'
    forvalues j = 1/`=colsof(`b')' {
        file write out "R|`tag'|`what'|`: word `j' of `names''|" %20.15g (`b'[1,`j']) "|" %20.15g (sqrt(`V'[`j',`j'])) _n
    }
end
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
import delimited using ldv_margins_durations.csv, asdouble clear
quietly stset t, failure(died)
foreach m in "exponential" "weibull" "weibull, time" "gompertz" "loglogistic" "lognormal" "ggamma" {
    gettoken dist rest : m, parse(",")
    local rest = subinstr("`rest'", ",", "", 1)
    quietly streg x i.f i.g, distribution(`dist') `rest' `opt'
    foreach p in "median time" "mean time" "median lntime" "mean lntime" "hr" "xb" {
        if "`dist'"=="gompertz" & substr("`p'",1,4)=="mean" continue
        if inlist("`dist'","loglogistic","lognormal","ggamma") & "`p'"=="hr" continue
        quietly margins, predict(`p')
        show "`m'|`p'" pred
        quietly margins, predict(`p') dydx(x f)
        show "`m'|`p'" dydx
    }
}
quietly streg x i.f i.g, distribution(weibull) `opt'
quietly margins, at(x=(0 1)) predict(median time)
show "weibull|median time" at
quietly margins, dydx(x) atmeans
show "weibull|median time" mem
quietly margins, expression(exp(-exp(predict(xb)+ln(5)*exp(_b[/ln_p]))))
show "weibull|surv(5)" pred
import delimited using ldv_margins_frailty.csv, asdouble clear
quietly stset t, failure(died)
foreach k in gamma invgaussian {
    quietly streg x i.f, distribution(weibull) frailty(`k') `opt'
    foreach p in "median time" "median time alpha1" "mean time alpha1" "median lntime" {
        quietly margins, predict(`p')
        show "`k'|`p'" pred
        quietly margins, predict(`p') dydx(x)
        show "`k'|`p'" dydx
    }
}
* interval data: duration known to the half unit, beyond 4 only a lower bound
import delimited using ldv_margins_durations.csv, asdouble clear
generate double lo = floor(2*t)/2
generate double hi = lo + .5
replace hi = . if lo >= 4
foreach m in "weibull" "gompertz" "lognormal" "ggamma" {
    quietly stintreg x i.f, interval(lo hi) distribution(`m') `opt'
    foreach p in "median time" "mean time" "hr" {
        if "`m'"=="gompertz" & "`p'"=="mean time" continue
        if inlist("`m'","lognormal","ggamma") & "`p'"=="hr" continue
        quietly margins, predict(`p')
        show "interval `m'|`p'" pred
        quietly margins, predict(`p') dydx(x f)
        show "interval `m'|`p'" dydx
    }
}
file close out
