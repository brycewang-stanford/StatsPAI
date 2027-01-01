* Stata xtevent (SSC v3.1.0) on the command lines of
* xtevent_translation_Stata_cases.csv, for the Stata translator and for
* sp.xtevent(subset=). xtevent is installed into the gitignored _ado_xtevent/.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_xtevent_translation_Stata.do
version 18
clear all
set more off
local fix "tests/reference_parity/_fixtures"
local ado "`fix'/_ado_xtevent"
capture mkdir "`ado'"
adopath ++ "`ado'"
capture which xtevent
if _rc {
    net set ado "`ado'"
    ssc install xtevent, replace
    net set ado PLUS
}
which xtevent
import delimited using "`fix'/xtevent_translation_Stata_cases.csv", clear ///
    delimiters("|") varnames(1) stringcols(_all) bindquotes(nobind)
local cases = _N
forvalues i = 1/`cases' {
    local case`i' = case[`i']
    local data`i' = data[`i']
    local prepare`i' = prepare[`i']
    local command`i' = command[`i']
}
tempname fh
file open `fh' using "`fix'/xtevent_translation_Stata.csv", write replace
file write `fh' "case,term,b,se" _n
forvalues i = 1/`cases' {
    import delimited using "`fix'/xtevent_`data`i''.csv", clear asdouble
    xtset id t
    `prepare`i''
    di as txt "CASE `case`i''"
    capture noisily `command`i''
    local rc = _rc
    file write `fh' "`case`i'',rc,`rc',0" _n
    if `rc' continue
    matrix b = e(b)
    matrix V = e(V)
    local names : colnames b
    local omit `"`e(komit)'"'
    file write `fh' "`case`i'',N," %9.0f (e(N)) ",0" _n
    forvalues j = 1/`=colsof(b)' {
        local term : word `j' of `names'
        if substr("`term'", 1, 5) != "_k_eq" & !inlist("`term'", "x", "z", "_ttrend") continue
        file write `fh' "`case`i'',`term'," %24.16e (b[1, `j']) "," ///
            %24.16e (sqrt(V[`j', `j'])) _n
    }
}
file close `fh'
