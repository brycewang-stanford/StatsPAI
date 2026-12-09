* Frozen Stata 18 reference for sp.series(basis="spline", knots="pctile")
* (Stata npregress series, spline).
*
* Data: Cameron & Trivedi (2022), Microeconometrics Using Stata 2e, ch. 27:
* earnings and annual hours of a 5% sample (188 rows) of mus202psid92m.dta
* with earnings in (0, 145000], drawn by the book repository's mus_data.py
* (seed 10116) -> b6_series_psid.csv.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_b6_series_stata.do
* Writes tests/reference_parity/_fixtures/b6_series_stata.json
version 18
clear all
set type double
local FX "tests/reference_parity/_fixtures"
import delimited using "`FX'/b6_series_psid.csv", clear varnames(1) asdouble
quietly summarize hours
local lo = r(min)
local span = r(max) - r(min)

tempname fh
file open `fh' using "`FX'/b6_series_stata.json", write replace
file write `fh' "{" _n `""knots": {"'
local first 1
foreach K in 1 2 3 4 5 7 {
    quietly npregress series earnings hours, spline knots(`K')
    * e(matknots) holds the knots of hours rescaled to [0, 1]
    matrix M = e(matknots)
    if !`first' file write `fh' ", "
    local first 0
    file write `fh' `""`K'": ["'
    forvalues j = 1/`K' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (`lo' + `span' * M[1, `j'])
    }
    file write `fh' "]"
}
file write `fh' "}," _n

* 3 knots: mean fitted value and margins at 1000, 2000, 3000 hours
quietly npregress series earnings hours, spline knots(3)
predict double yhat
quietly summarize yhat
file write `fh' `""k3_mean_fit": "' %24.16e (r(mean)) "," _n
quietly margins, at(hours = (1000(1000)3000))
matrix T = r(table)
file write `fh' `""k3_margins": ["'
forvalues j = 1/3 {
    if `j' > 1 file write `fh' ", "
    file write `fh' %24.16e (T[1, `j'])
}
file write `fh' "]," _n `""k3_margins_se": ["'
forvalues j = 1/3 {
    if `j' > 1 file write `fh' ", "
    file write `fh' %24.16e (T[2, `j'])
}
file write `fh' "]," _n

* cross-validation: the iteration log holds the mean squared leave-one-out
* error of each knot count Stata tried (it tries 1, then 3, and stops)
quietly npregress series earnings hours, spline criterion(cv)
matrix L = e(ilog)
file write `fh' `""cv_knots": "' (e(knots)) "," _n `""cv_ilog": ["'
file write `fh' %24.16e (L[1, 1]) ", " %24.16e (L[1, 2]) "]" _n "}" _n
file close `fh'
