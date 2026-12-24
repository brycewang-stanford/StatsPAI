* Stata 18 arima on the series of test_probe_ts_parity.py and
* test_arima_default_stata_parity.py with the search run to the end, for
* tests/reference_parity/test_ts_spatial_tight_parity.py.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_ts_tight_Stata.do
version 18
clear all
set processors 1
set type double
local here "tests/reference_parity/_fixtures"
tempname h
file open `h' using "`here'/ts_tight_Stata.csv", write replace
file write `h' "case,name,b,se" _n
local tight nolog tolerance(1e-13) ltolerance(1e-15) nrtolerance(1e-13) iterate(300)
program define wr
    args h case
    matrix B = e(b)
    matrix V = e(V)
    local cn : colfullnames B
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case',`c'," %24.16g (B[1,`j']) "," %24.16g (sqrt(V[`j',`j'])) _n
    }
    file write `h' "`case',_ll," %24.16g (e(ll)) ",." _n
end
import delimited "`here'/probe_ts_airpassengers.csv", clear asdouble
gen ly = ln(y)
gen t = _n
tsset t
foreach v in opg oim {
    capture noisily arima ly, arima(0,1,1) sarima(0,1,1,12) noconstant vce(`v') `tight'
    wr `h' air.`v'
}
predict double e, resid
foreach r in 14 15 144 {
    file write `h' "air.resid,`r'," %24.16g (e[`r']) ",." _n
}
wntestq e, lags(24)
file write `h' "air.q24,stat," %24.16g (r(stat)) ",." _n
file write `h' "air.q24,p," %24.16g (r(p)) ",." _n
import delimited "`here'/probe_ts_nile.csv", clear asdouble
gen t = _n
tsset t
foreach v in opg oim {
    capture noisily arima y, arima(0,1,1) noconstant vce(`v') `tight'
    wr `h' nile.`v'
}
import delimited "`here'/probe_ts_lynx.csv", clear asdouble
gen ly = log10(y)
gen t = _n
tsset t
foreach v in opg oim {
    capture noisily arima ly, arima(2,0,0) vce(`v') `tight'
    wr `h' lynx.`v'
}
import delimited "`here'/arima_default_stata.csv", clear asdouble
gen t = _n
tsset t
foreach m in "1,0,0" "2,0,0" "1,0,1" "0,0,2" {
    local k = subinstr("`m'", ",", "", .)
    capture noisily arima y, arima(`m') vce(oim) `tight'
    wr `h' default`k'.oim
}
* test_dynamic_modelling_parity.py; its own do-file reads the data as float
import delimited "`here'/dynamic_modelling.csv", clear asdouble
tsset t
capture noisily arima gdp, arima(1,1,0) noconstant vce(oim) `tight'
wr `h' gdp_110.oim
capture noisily arima gdp, arima(1,1,0) vce(oim) `tight'
wr `h' gdp_110_drift.oim
capture noisily arima gdp, arima(0,2,1) noconstant vce(oim) `tight'
wr `h' gdp_021.oim
file close `h'
