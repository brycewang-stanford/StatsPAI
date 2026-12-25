* spatial Durbin model with binary weights (no lagged constant), and the
* Oaxaca-Blinder decomposition of recentred influence functions, by
* statistic (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_panel_Stata.do
* needs rif (oaxaca_rif) and oaxaca
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
file open h using "`fx'/option_gaps_panel_Stata.csv", write replace
file write h "key,coef,b,se" _n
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
        file write h `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
import delimited using "`fx'/option_gaps_panel_W.csv", clear asdouble
mkmat _all, matrix(A)
import delimited using "`fx'/option_gaps_panel_cs.csv", clear asdouble
gen id = _n
spset id
mata: A = st_matrix("A")
mata: idv = st_data(., "id")
spmatrix spfrommata B = A idv, normalize(none)
spregress y x1 x2, ml dvarlag(B) ivarlag(B: x1 x2) vce(oim) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
put sdm
import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
gen double w0 = exp(yc / 3)
foreach s in mean var gini "iqr(25 75)" std "atkin(1)" "entropy(0)" "entropy(1)" {
    local k = cond(strpos("`s'", "iqr"), "iqr", "`s'")
    forvalues w = 0/1 {
        capture noisily oaxaca_rif w0 x1 x2 z, by(bin2) rif(`s') wgt(`w')
        if _rc file write h "rif`w'_`k',ERROR,`=_rc'," _n
        else put rif`w'_`k'
    }
}
* variance of logs: rif(logvar) is another statistic, around ln(mean)
gen double lw0 = ln(w0)
forvalues w = 0/1 {
    quietly oaxaca_rif lw0 x1 x2 z, by(bin2) rif(var) wgt(`w')
    put "rif`w'_varlog"
}
* oaxaca_rif gives the second group the kernel bandwidth of the first (rifvar,
* by() does; rifvar on that group alone does not). With the reference group
* first its coefficients are those of rifhdreg on that group.
gen byte other = 1 - bin2
quietly oaxaca_rif w0 x1 x2 z, by(bin2) rif(q(50)) wgt(1)
put "rif1_q(50)"
quietly oaxaca_rif w0 x1 x2 z, by(other) rif(q(50)) wgt(1)
put "rif0_q(50)"
file close h
