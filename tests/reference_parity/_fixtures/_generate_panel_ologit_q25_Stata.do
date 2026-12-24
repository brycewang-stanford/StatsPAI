* Stata reference for the ordered-logit cases of test_panel_glmm_parity.py and
* test_panel_icc_lrtest_parity.py with enough quadrature points.
*
* Stata's Newton steps hold the adaptive nodes fixed, so with few points the
* fit stops within the quadrature error of the maximum: 1.3e-6 in the standard
* errors with 7 points, 2.4e-6 in the ICC with one (Laplace). With 25 nothing
* of it is left.
*
* Reads panel_glmm_data.csv, writes panel_ologit_q25_Stata.json.
* Run from this directory (Stata 18):
*   stata-mp -b do _generate_panel_ologit_q25_Stata.do
version 18
clear all
set type double
import delimited using "panel_glmm_data.csv", clear asdouble
meologit y_ord x1 x2 || gid:, intmethod(mcaghermite) intpoints(25) ///
    tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
matrix b = e(b)
matrix V = e(V)
local names : colfullnames b
tempname fh
file open `fh' using "panel_ologit_q25_Stata.json", write replace text
file write `fh' `"{"ll": "' %23.16e (e(ll)) `", "converged": "' (e(converged))
foreach w in b se {
    file write `fh' `", "`w'": {"'
    forvalues j = 1/`=colsof(b)' {
        local nm : word `j' of `names'
        if `j' > 1 file write `fh' ", "
        if "`w'" == "b" file write `fh' `""`nm'": "' %23.16e (b[1, `j'])
        else file write `fh' `""`nm'": "' %23.16e (sqrt(V[`j', `j']))
    }
    file write `fh' "}"
}
estat icc
file write `fh' `", "icc": {"icc": "' %23.16e (r(icc2)) `", "se": "' %23.16e (r(se2))
file write `fh' `", "lb": "' %23.16e (r(ci2)[1, 1]) `", "ub": "' %23.16e (r(ci2)[1, 2]) "}}" _n
file close `fh'
