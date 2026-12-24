* Stata reference for test_me_binary_ordinal_links_parity.py: meoprobit on
* schiz.csv with 30 quadrature points and tight criteria (with 10 points
* Stata's fixed nodes leave 5e-6 of quadrature error in the estimates).
* Writes me_links_Stata.json. Run from this directory (Stata 18):
*   stata-mp -b do _generate_me_links_Stata.do
version 18
clear all
set type double
import delimited using "../../fixtures/book_dec05r2_multilevel/schiz.csv", clear asdouble
recode imps (0/2.4=1) (2.5/4.4=2) (4.5/5.4=3) (5.5/7=4), gen(impso)
gen double weeksqrt = sqrt(week)
gen double interact = weeksqrt*treatment
meoprobit impso weeksqrt treatment interact || id:, intmethod(mcaghermite) ///
    intpoints(30) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
matrix b = e(b)
matrix V = e(V)
local names : colfullnames b
tempname fh
file open `fh' using "me_links_Stata.json", write replace text
file write `fh' `"{"meoprobit_q30": {"ll": "' %23.16e (e(ll)) `", "converged": "' (e(converged))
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
file write `fh' "}}" _n
file close `fh'
