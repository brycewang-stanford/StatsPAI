* Stata 18 reference for sp.ps_select: SSC psestimate (Alvaro Carril), the
* Imbens-Rubin (2015, ch. 13) stepwise propensity-score specification.
* psestimate goes into a private ado directory, never into PLUS:
*   mkdir -p ~/.statspai-ado-pc-epi
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_ps_select_Stata.do
* Writes ps_select_Stata.json: per case the selected linear and second-order
* terms in order of entry (the column names of the final logit), its
* log-likelihood, e(b) and the square roots of the diagonal of e(V), at 17
* significant digits.
clear all
set type double
adopath ++ "~/.statspai-ado-pc-epi"
net set ado "~/.statspai-ado-pc-epi"
capture which psestimate
if _rc ssc install psestimate
which psestimate
import delimited using "ps_select_data.csv", clear case(preserve)

tempname fh
file open `fh' using "ps_select_Stata.json", write replace text
file write `fh' "{" _n
file write `fh' `"  "meta": {"stata": "`c(stata_version)'", "psestimate": "1.5.3 25nov2016", "n": `=_N'},"' _n

program define onecase
    args fh name last
    local names : colnames e(b)
    file write `fh' `"  "`name'": {"' _n
    file write `fh' `"    "colnames": "`names'","' _n
    file write `fh' "    " `""ll": "' %24.16e (e(ll)) "," _n
    file write `fh' "    " `""N": "' %12.0f (e(N)) "," _n
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local k = colsof(`b')
    file write `fh' `"    "b": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (`b'[1, `j'])
    }
    file write `fh' "]," _n
    file write `fh' `"    "se": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (sqrt(`V'[`j', `j']))
    }
    file write `fh' "]" _n
    file write `fh' "  }," _n
end

* The same final specification refitted to a tighter stopping rule:
* psestimate has no tolerance option, and with earnings in dollars the
* default rule leaves the coefficients about 1e-6 short.
program define tightcase
    args fh name
    local rhs : colnames e(b)
    local rhs : subinstr local rhs "_cons" ""
    quietly logit treat `rhs', tolerance(1e-13) ltolerance(0) nrtolerance(1e-13)
    onecase `fh' `name'_tight
end

psestimate treat re74 re75 u74 u75, totry(age educ black hispanic married nodegree)
onecase `fh' basic4
tightcase `fh' basic4
psestimate treat, totry(age educ black hispanic married nodegree re74 re75 u74 u75)
onecase `fh' nobasic
tightcase `fh' nobasic
psestimate treat re75, totry(age educ black hispanic married nodegree re74) clinear(2) cquadratic(4)
onecase `fh' thresholds
tightcase `fh' thresholds
psestimate treat re74 re75, totry(age educ black hispanic married nodegree u74 u75) noquad
onecase `fh' noquad
tightcase `fh' noquad
file write `fh' `"  "end": true"' _n
file write `fh' "}" _n
file close `fh'
