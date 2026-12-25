* Panel and moment estimators: option values (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_panel_Stata.do
* Official gmm and areg, SSC reghdfe and xtabond2, all as black boxes.
version 18
clear all
set processors 2
set type double
mata: mata set matafavor speed, perm
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_panel_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

program put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end

* ---- linear GMM systems: weight and variance chosen separately
import delimited using "`fx'/gmm_system_data.csv", clear asdouble
tsset t
local a "(a: y1 - {a:p x1 _cons})"
local b "(b: y2 - {b:p x2 x1 _cons})"
local z "instruments(a: x1 z1 z2) instruments(b: x2 x1 z2 z3)"
* without wmatrix() the weight would follow vce()
local opt winitial(unadjusted, independent) conv_ptol(1e-13) conv_vtol(1e-14)
foreach m in twostep onestep {
    local rob = cond("`m'" == "twostep", "wmatrix(robust)", "")
    fit gmm_`m'_cluster gmm `a' `b', `z' `m' `rob' vce(cluster g) `opt'
    fit gmm_`m'_hac gmm `a' `b', `z' `m' `rob' vce(hac bartlett 3) `opt'
}
fit gmm_wcluster_vrobust gmm `a' `b', `z' twostep wmatrix(cluster g) vce(robust) `opt'
fit gmm_whac_vrobust gmm `a' `b', `z' twostep wmatrix(hac bartlett 3) vce(robust) `opt'
fit gmm_wunadj_vcluster gmm `a' `b', `z' twostep wmatrix(unadjusted) vce(cluster g) `opt'
local a "(a: y1 - {a:p x1})"
local b "(b: y2 - {b:p x2 x1})"
local z "instruments(a: x1 z1 z2, noconstant) instruments(b: x2 x1 z2 z3, noconstant)"
fit gmm_nocons gmm `a' `b', `z' twostep `opt'
fit gmm_nocons_cluster gmm `a' `b', `z' twostep wmatrix(cluster g) `opt'

* ---- absorbed regressions: dummy-variable degrees of freedom, slopes
import delimited using "`fx'/absorb_ols_data.csv", clear asdouble
gen row = _n
fit areg_iid areg y x1 x2, absorb(firm)
fit areg_cluster areg y x1 x2, absorb(firm) vce(cluster firm)
fit areg_robust areg y x1 x2, absorb(firm) vce(robust)
fit areg_other areg y x1 x2, absorb(firm) vce(cluster year)
local tight "tolerance(1e-13)"
fit slope_iid reghdfe y x1, absorb(firm i.year##c.x2) `tight'
fit slope_robust reghdfe y x1, absorb(firm i.year##c.x2) vce(robust) `tight'
fit slope_cluster reghdfe y x1, absorb(firm i.year##c.x2) vce(cluster firm) `tight'
fit slopeonly_iid reghdfe y x1, absorb(firm i.year#c.x2) `tight'
fit slopeonly_cluster reghdfe y x1, absorb(firm i.year#c.x2) vce(cluster firm) `tight'
reghdfe y, absorb(firm i.year##c.x2) `tight' residuals(ry)
gen byte used = e(sample)
format ry %24.16g
export delimited row used ry using "`fx'/option_values_panel_demean_Stata.csv", replace datafmt

* ---- dynamic panels: which equation the regressors instrument, collapse
import delimited using "`fx'/dynpanel_abdata.csv", clear case(preserve) asdouble
xtset id year
foreach v in "" robust "cluster(ind)" {
    local w = cond("`v'" == "", "iid", substr("`v'", 1, 6))
    foreach e in both diff level {
        local q = cond("`e'" == "both", "", ", eq(`e')")
        fit x2_`e'_`w' xtabond2 n L.n w k, gmm(L.n) iv(w k`q') h(3) `v'
        fit x2_`e'_`w'_c xtabond2 n L.n w k, gmm(L.n, collapse) iv(w k`q') h(2) `v'
        fit x2_`e'_`w'_2 xtabond2 n L.n w k, gmm(L.n, collapse) iv(w k`q') h(3) twostep `v'
    }
}
gen byte d1 = .
forvalues j = 1978/1984 {
    replace d1 = year == `j'
    gen byte d`j' = d1
}
foreach e in both diff level {
    local q = cond("`e'" == "both", "", ", eq(`e')")
    fit x2_`e'_dummies xtabond2 n L.n w k d1978-d1984, gmm(L.n, collapse) iv(w k d1978-d1984`q') h(3) robust
}
fit official xtdpdsys n w k, lags(1)
fit official_robust xtdpdsys n w k, lags(1) vce(robust)
file close `h'
