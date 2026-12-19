* Stata reference for sp.xtpoisson (gamma random effects): xtpoisson, re.
* Run from the repository root:
*   python tests/reference_parity/_fixtures/_generate_xtpoisson_re_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_xtpoisson_re_Stata.do
* Writes tests/reference_parity/_fixtures/xtpoisson_re_Stata.json (%24.16e).
* Official Stata only. The optimiser is run to nrtolerance(1e-13) so that the
* reference, not only StatsPAI, sits at the maximum.
version 18
clear all
set type double
local fix "tests/reference_parity/_fixtures"

capture program drop wfit
program define wfit
    args fh key last
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local k = colsof(`b')
    file write `fh' `"  "`key'": {"coef": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (`b'[1, `j'])
    }
    file write `fh' `"], "se": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (sqrt(`V'[`j', `j']))
    }
    file write `fh' `"], "V": ["'
    forvalues i = 1/`k' {
        if `i' > 1 file write `fh' ", "
        file write `fh' "["
        forvalues j = 1/`k' {
            if `j' > 1 file write `fh' ", "
            file write `fh' %24.16e (`V'[`i', `j'])
        }
        file write `fh' "]"
    }
    file write `fh' `"], "ll": "' %24.16e (e(ll)) `", "ll_c": "' %24.16e (e(ll_c))
    file write `fh' `", "alpha": "' %24.16e (e(alpha)) `", "chi2_c": "' %24.16e (e(chi2_c))
    file write `fh' `", "N": "' (e(N)) `", "N_g": "' (e(N_g)) "}`last'" _n
end

tempname fh
file open `fh' using "`fix'/xtpoisson_re_Stata.json", write replace
file write `fh' "{" _n
file write `fh' `"  "versions": {"stata": "`c(stata_version)'", "born": "`c(born_date)'"},"' _n
file write `fh' `"  "order": "e(b): regressors, _cons, /lnalpha","' _n

* ---- small balanced panel (40 x 3), the book fixture ----------------------
import delimited using "tests/fixtures/book_dec05r2_multilevel/xtp.csv", clear asdouble
xtset id
xtpoisson y x, re nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
wfit `fh' small ","
xtpoisson y x, re exposure(e) nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
wfit `fh' small_exposure ","

* ---- unbalanced panel, two regressors -------------------------------------
import delimited using "`fix'/xtpoisson_re_panel.csv", clear asdouble
xtset id
xtpoisson y x1 x2, re nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
wfit `fh' panel ","
xtpoisson y x1 x2, re exposure(e) nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
wfit `fh' panel_exposure ","
gen double lne = ln(e)
xtpoisson y x1 x2, re offset(lne) nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
wfit `fh' panel_offset ","
* r(table) of the incidence-rate-ratio display
xtpoisson y x1 x2, re exposure(e) irr nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
matrix T = r(table)
file write `fh' `"  "panel_exposure_irr": {"'
local rn b se z pvalue ll ul
local i = 0
foreach r of local rn {
    local ++i
    if `i' > 1 file write `fh' ", "
    file write `fh' `""`r'": ["'
    forvalues j = 1/2 {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (T[`i', `j'])
    }
    file write `fh' "]"
}
file write `fh' "}" _n
file write `fh' "}" _n
file close `fh'
