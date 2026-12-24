* Stata reference values for test_parts_m2_ts_parity.py. Run in this folder:
*   stata-mp -b do _generate_parts_m2_ts.do
* Reads dynamic_modelling.csv and ts3_closure_ts.csv, writes parts_m2_ts_Stata.csv.
version 18
clear all
set processors 1
set type double
tempname h
file open `h' using parts_m2_ts_Stata.csv, write replace text
file write `h' "key,value" _n
global H `h'
program put
    args key val
    file write $H "`key'," %24.17g (`val') _n
end
put stata_version c(stata_version)

import delimited dynamic_modelling.csv, clear asdouble
tsset t
* break at a known date, robust covariance
regress y x, vce(robust)
estat sbknown, break(101)
put chow_robust.chi2 r(chi2)
put chow_robust.p r(p)

* Granger test and dynamic forecasts of an ADL
gen dg = D.gdp
gen r = ret
drop if missing(dg)
tsset t
foreach v in ols robust {
    local o = cond("`v'" == "ols", "", "vce(robust)")
    regress dg L(1/2).dg L(1/2).x L.r, `o'
    testparm L(1/2).x
    put granger.`v'.F r(F)
    put granger.`v'.p r(p)
}
local T = t[_N]
tsappend, add(6)
replace x = 0.1 * (t - `T') if t > `T'
replace r = -0.05 * (t - `T') if t > `T'
regress dg L(1/2).dg L(1/2).x L.r
put ardl.sigma e(rmse)
estimates store adl
forecast create fc, replace
forecast estimates adl
forecast exogenous x
forecast exogenous r
forecast solve, begin(`=`T'+1') prefix(f_) double
forvalues j = 1/6 {
    put ardl.fc.`j' f_dg[_N-6+`j']
}

* unobserved components: dynamic predictions and their standard errors
import delimited ts3_closure_ts.csv, clear asdouble
tsset t
local n = _N
tsappend, add(8)
replace x = 0.25 * (t - `n') if t > `n'
local rw_s4 "u, model(strend) seasonal(4)"
local ll_x "walk x, model(llevel)"
local drift "u, model(rwdrift) seasonal(4)"
foreach m in rw_s4 ll_x drift {
    gettoken vars opts : `m', parse(",")
    ucm `vars' if t <= `n' `opts' tolerance(1e-13) ltolerance(1e-13) nrtolerance(1e-11) iterate(500)
    put ucm.`m'.ll e(ll)
    predict f_`m', xb dynamic(`=`n'+1') rmse(s_`m')
    predict d_`m' if t <= `n', xb dynamic(121) rmse(e_`m')
    foreach j of numlist 1 2 5 8 {
        put ucm.`m'.f`j' f_`m'[`n'+`j']
        put ucm.`m'.s`j' s_`m'[`n'+`j']
    }
    foreach j of numlist 40 121 130 160 {
        put ucm.`m'.d`j' d_`m'[`j']
        put ucm.`m'.e`j' e_`m'[`j']
    }
}
file close `h'
