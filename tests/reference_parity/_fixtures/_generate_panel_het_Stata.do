* Stata references for sp.xtrc / sp.xtmg / sp.cips / sp.pcdtest.
* Run from the repository root:
*   python tests/reference_parity/_fixtures/_generate_panel_het_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_panel_het_Stata.do
* Writes tests/reference_parity/_fixtures/panel_het_Stata.json (%24.16e).
* xtrc is official Stata. xtmg (1.0.1), xtdcce2 (4.7), pescadf (1.0.3) and
* xtcd2 (4.1) come from SSC and are installed into a private ado directory,
* never into PLUS:  net set ado "~/.statspai-ado-pc-panel"; ssc install ...
version 18
clear all
set type double
adopath ++ "~/.statspai-ado-pc-panel"
foreach p in xtmg xtdcce2 pescadf xtcd2 {
    capture which `p'
    if _rc {
        net set ado "~/.statspai-ado-pc-panel"
        ssc install `p', replace
        capture ssc install moremata, replace
    }
}
local fix "tests/reference_parity/_fixtures"

capture program drop wvec
program define wvec
    * wvec handle "key" matrix : one JSON array from a row vector
    args fh key m
    local k = colsof(`m')
    file write `fh' `""`key'": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (`m'[1, `j'])
    }
    file write `fh' "]"
end

capture program drop west
program define west
    * west handle "key" : coefficient names, e(b) and sqrt(diag(e(V)))
    args fh key last
    tempname b V se
    matrix `b' = e(b)
    matrix `V' = e(V)
    matrix `se' = vecdiag(`V')
    local k = colsof(`b')
    forvalues j = 1/`k' {
        matrix `se'[1, `j'] = sqrt(`se'[1, `j'])
    }
    local names : colnames `b'
    file write `fh' `"  "`key'": {"names": ["'
    local j = 0
    foreach n of local names {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`n'""'
    }
    file write `fh' "], "
    wvec `fh' coef `b'
    file write `fh' ", "
    wvec `fh' se `se'
    if "`e(cmd)'" == "xtrc" {
        file write `fh' `", "chi2_c": "' %24.16e (e(chi2_c)) `", "df_chi2c": "' (e(df_chi2c))
    }
    file write `fh' "}`last'" _n
end

tempname fh
file open `fh' using "`fix'/panel_het_Stata.json", write replace
file write `fh' "{" _n
file write `fh' `"  "versions": {"stata": "`c(stata_version)'", "xtmg": "1.0.1", "xtdcce2": "4.7", "pescadf": "1.0.3", "xtcd2": "4.1"},"' _n

* ---- Swamy panel: xtrc --------------------------------------------------
import delimited using "`fix'/panel_het_swamy.csv", clear asdouble
xtset id t
xtrc y x
west `fh' xtrc_swamy ","

* ---- heterogeneous-slope panel, balanced --------------------------------
import delimited using "`fix'/panel_het.csv", clear asdouble
xtset id t
xtrc y x1 x2
west `fh' xtrc_het_balanced ","
xtmg y x1 x2
west `fh' xtmg_mg_balanced ","
xtmg y x1 x2, trend
west `fh' xtmg_mg_trend_balanced ","
xtmg y x1 x2, cce
west `fh' xtmg_cce_balanced ","
xtdcce2 y x1 x2, cr(y x1 x2) pooled(x1 x2) nocd
west `fh' xtdcce2_pooled_balanced ","
xtdcce2 y x1 x2, cr(y x1 x2) nocd
west `fh' xtdcce2_mg_balanced ","
xtcd2 y, noestimation
tempname cd pv
matrix `cd' = r(CD)
matrix `pv' = r(p)
file write `fh' `"  "xtcd2_y_balanced": {"cd": "' %24.16e (`cd'[1, 1]) `", "p": "' %24.16e (`pv'[1, 1]) "}," _n

* ---- the same panel, unbalanced -----------------------------------------
keep if unb == 1
xtset id t
xtrc y x1 x2
west `fh' xtrc_het_unbalanced ","
xtmg y x1 x2
west `fh' xtmg_mg_unbalanced ","
xtmg y x1 x2, trend
west `fh' xtmg_mg_trend_unbalanced ","
xtdcce2 y x1 x2, cr(y x1 x2) pooled(x1 x2) nocd
west `fh' xtdcce2_pooled_unbalanced ","

* ---- random-walk panel: Pesaran CADF t-bar ------------------------------
import delimited using "`fix'/panel_het_rw.csv", clear asdouble
xtset id t
file write `fh' `"  "pescadf": {"'
local first 1
foreach det in drift trend {
    forvalues lg = 0/3 {
        if "`det'" == "trend" pescadf x, lags(`lg') trend
        else pescadf x, lags(`lg')
        if !`first' file write `fh' ", "
        local first 0
        file write `fh' `""`det'_`lg'": "' %24.16e (r(tbar))
    }
}
file write `fh' "}" _n
file write `fh' "}" _n
file close `fh'
