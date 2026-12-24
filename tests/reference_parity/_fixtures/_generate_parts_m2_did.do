* Options of the DiD-family functions that earlier fixtures left out, Stata
* side. Writes parts_m2_did_Stata.csv (key, value), read by
* ../test_parts_m2_did_parity.py. Run in this folder:
*   stata-mp -b do _generate_parts_m2_did.do
* Needs did_had, lprobust, xtevent 3.1.0, reghdfe, csdid, drdid (SSC).
version 18
clear all
set processors 1
set type double
tempname fh
file open `fh' using "parts_m2_did_Stata.csv", write replace
file write `fh' "key,value" _n
capture program drop put
program define put
    args fh key value
    file write `fh' "`key'," %24.16e (`value') _n
end

capture mkdir "~/.statspai-ado-m2"
adopath ++ "~/.statspai-ado-m2"
capture which xtevent
if _rc {
    net set ado "~/.statspai-ado-m2"
    ssc install xtevent, replace
    net set ado PLUS
}

* ---- did_had: cumulative dose and linear trends, a dose that changes ---------
import delimited "../../stata_parity/option_parity/data_87_did_had.csv", clear asdouble
gen double dv = d * (1 + 0.2 * mod(g, 3) * (t - 4))
* one more pre-period, so that two placebos are left after the trend
preserve
keep if t == 5
keep g y
rename y y5
tempfile y5
save `y5'
restore
preserve
keep if t == 1
merge 1:1 g using `y5', nogen
replace y = y + 0.3 * y5
replace t = 0
drop y5
tempfile extra
save `extra'
restore
append using `extra'
foreach c in plain dynamic trends both {
    local o = cond("`c'" == "plain", "", cond("`c'" == "dynamic", "dynamic", ///
        cond("`c'" == "trends", "trends_lin", "trends_lin dynamic")))
    qui did_had y g t dv, effects(3) placebo(2) `o' graph_off
    matrix E = e(estimates)
    forvalues i = 1/`=rowsof(E)' {
        local k = E[`i', 10]
        forvalues j = 1/7 {
            put `fh' "had.`c'.`k'.`j'" "E[`i', `j']"
        }
    }
}

* ---- xtevent, reghdfe with clustered errors ---------------------------------
capture program drop xte
program define xte
    args fh key
    matrix b = e(b)
    matrix V = e(V)
    put `fh' "xte.`key'.N" "e(N)"
    local names : colnames b
    forvalues j = 1/`=colsof(b)' {
        local nm : word `j' of `names'
        if strpos("`nm'", "_k_eq_") {
            local nm = subinstr("`nm'", "o._k", "_k", 1)
            put `fh' "xte.`key'.b.`nm'" "b[1, `j']"
            put `fh' "xte.`key'.se.`nm'" "sqrt(V[`j', `j'])"
        }
    }
end
import delimited using "xtevent_omitted.csv", clear asdouble
xtset id t
xtevent y, policyvar(z) window(3) vce(cluster id) reghdfe
xte `fh' omitted
xtset id t
xtevent y, policyvar(z) window(2) vce(cluster id) reghdfe
xte `fh' w2

* ---- csdid, saverif() -------------------------------------------------------
import delimited using "cs_parity_mpdta.csv", clear asdouble
csdid lemp lpop, ivar(countyreal) time(year) gvar(first_treat) method(dripw) ///
    saverif("parts_m2_rif") replace
* one row per county: ATT(g, t) plus the influence function. Every tenth county.
use "parts_m2_rif.dta", clear
sort countyreal
keep if mod(_n, 10) == 0
foreach v of varlist _g* {
    forvalues i = 1/`=_N' {
        put `fh' "rif.`v'.`=countyreal[`i']'" "`v'[`i']"
    }
}
erase "parts_m2_rif.dta"
file close `fh'
