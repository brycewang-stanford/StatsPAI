* Reference numbers for test_scope_timeseries_parity.py (Stata arima, var, irf, lpirf).
* Run in a scratch folder that holds scope_ts_data.csv.
version 18
set processors 2
clear all
set type double
import delimited using scope_ts_data.csv, clear asdouble case(preserve)
tsset t
tempname h
file open `h' using scope_ts_Stata.csv, write replace
file write `h' "case,name,b,se,p,lo,hi" _n
program define wr
    args h case
    matrix T = r(table)
    local cn : colfullnames T
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case'," _char(34) "`c'" _char(34)
        foreach r in 1 2 4 5 6 {
            file write `h' "," %24.16g (T[`r',`j'])
        }
        file write `h' _n
    }
    file write `h' "`case',_ll," %24.16g (e(ll)) ",,,," _n
end
* arima, condition leaves no r(table): estimates and SEs from e(b), e(V)
program define wrv
    args h case
    matrix B = e(b)
    matrix V = e(V)
    local cn : colfullnames B
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case'," _char(34) "`c'" _char(34) "," %24.16g (B[1,`j']) "," %24.16g (sqrt(V[`j',`j'])) ",,," _n
    }
    file write `h' "`case',_ll," %24.16g (e(ll)) ",,,," _n
end
local tight nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-11) iterate(300)
local ar1 "a, arima(1,0,0)"
local arma11 "a, arima(1,0,1)"
local ar2 "a, arima(2,0,0)"
local nocons "a, arima(1,0,1) noconstant"
local exog "a w, arima(1,0,1)"
local sarma "a w, arima(1,0,1) sarima(1,0,0,4)"
local d1drift "j, arima(1,1,1)"
local d1 "j, arima(1,1,1) noconstant"
local airline "i, arima(0,1,1) sarima(0,1,1,4) noconstant"
local d1exog "j w, arima(0,1,1) noconstant"
foreach m in ar1 arma11 ar2 nocons exog sarma d1drift d1 airline d1exog {
    foreach v in opg oim robust {
        capture noisily arima ``m'' vce(`v') `tight'
        if _rc == 0 & e(converged) wr `h' arima.`m'.ml.`v'
        else display "FAILED `m' `v'"
    }
}
foreach m in ar1 arma11 ar2 nocons exog d1 {
    foreach v in opg oim robust {
        capture noisily arima ``m'' condition vce(`v') `tight'
        if _rc == 0 & e(converged) wrv `h' arima.`m'.condition.`v'
        else display "FAILED `m' condition `v'"
    }
}
gen c1 = 1
foreach p in 1 2 4 {
    var y1 y2 y3, lags(1/`p')
    wr `h' var.c.none.p`p'.stata
    var y1 y2 y3, lags(1/`p') dfk small
    wr `h' var.c.none.p`p'.dfk
    var y1 y2 y3, lags(1/`p') noconstant
    wr `h' var.n.none.p`p'.stata
    var y1 y2 y3, lags(1/`p') noconstant dfk small
    wr `h' var.n.none.p`p'.dfk
    gen tt = t - `p'
    var y1 y2 y3, lags(1/`p') exog(tt)
    wr `h' var.ct.none.p`p'.stata
    var y1 y2 y3, lags(1/`p') exog(tt) dfk small
    wr `h' var.ct.none.p`p'.dfk
    drop tt
    var y1 y2 y3, lags(1/`p') exog(w)
    wr `h' var.c.exog.p`p'.stata
    var y1 y2 y3, lags(1/`p') exog(w) dfk small
    wr `h' var.c.exog.p`p'.dfk
}
constraint 1 [y1]L.y3 = 0
constraint 2 [y3]L.y1 = 0
var y1 y2 y3, lags(1/2) constraints(1 2) tolerance(1e-12) isure
wr `h' varcns.isure
var y1 y2 y3, lags(1/2) constraints(1 2) noisure
wr `h' varcns.noisure
foreach v in ols robust "hac nwest 3" {
    foreach k in "" dfk {
        local vn : word 1 of `v'
        local vv = cond("`v'" == "ols", "", "vce(`v')")
        lpirf y1, exog(g) lags(1/2) step(6) `vv' `k'
        wr `h' lpirf.`vn'.`=cond("`k'" == "", "nodfk", "dfk")'
    }
}
file close `h'

* confidence limits of the impulse responses (irf table)
var y1 y2 y3, lags(1/2)
irf create base, step(8) set(scope_ts, replace)
irf table irf oirf cirf coirf, impulse(y1) response(y2) stderror
use scope_ts.irf, clear
keep if impulse == "y1" & response == "y2"
sort step
format irf oirf cirf coirf stdirf stdoirf stdcirf stdcoirf %24.16g
export delimited step irf oirf cirf coirf stdirf stdoirf stdcirf stdcoirf using scope_ts_irf_Stata.csv, datafmt replace
