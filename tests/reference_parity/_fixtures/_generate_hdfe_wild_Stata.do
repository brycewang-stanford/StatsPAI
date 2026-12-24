* Stata boottest (Roodman et al. 2019) reference for sp.hdfe_ols(wild=True).
* areg with i.year as regressors, unit effects absorbed, clusters of units:
* the year effect is not nested in the cluster.  Rademacher weights with
* reps above 2^12 enumerate every sign vector, so the p-value is exact.
*   python tests/reference_parity/_fixtures/_generate_hdfe_wild_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_hdfe_wild_Stata.do
version 18
clear all
* boottest reports a point inside the last bracket of its own search, whose
* p-value is a step function here; ptolerance() does not move it. The two
* crossings of 5% are therefore located by bisecting boottest's own p-value
* (lo_x, hi_x): p > .05 at the inner end, p <= .05 at the outer one.
capture program drop crossing
program define crossing, rclass
    args v o i
    local outer = `o'
    local inner = `i'
    qui boottest `v' = `outer', reps(10000) weight(rademacher) nograph noci
    assert r(p) <= .05
    qui boottest `v' = `inner', reps(10000) weight(rademacher) nograph noci
    assert r(p) > .05
    forvalues k = 1/50 {
        local mid = (`outer' + `inner') / 2
        qui boottest `v' = `mid', reps(10000) weight(rademacher) nograph noci
        if r(p) > .05 local inner = `mid'
        else local outer = `mid'
    }
    return scalar x = (`outer' + `inner') / 2
end
import delimited using "tests/reference_parity/_fixtures/hdfe_wild_panel.csv", clear asdouble
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/hdfe_wild_Stata.json", write replace
file write `fh' "{" _n
local first 1
foreach spec in one two {
    if "`spec'" == "one" local rhs d
    if "`spec'" == "two" local rhs d x2
    qui areg y `rhs' i.year, absorb(unit) cluster(cl)
    foreach v of local rhs {
        qui boottest `v', reps(10000) weight(rademacher) nograph
        local p = r(p)
        local reps = r(reps)
        matrix C = r(CI)
        local w = .02 * (C[1,2] - C[1,1])
        crossing `v' `=C[1,1] - `w'' `=C[1,1] + `w''
        local lox = r(x)
        crossing `v' `=C[1,2] + `w'' `=C[1,2] - `w''
        local hix = r(x)
        if !`first' file write `fh' "," _n
        local first 0
        file write `fh' `"  "`spec'_`v'": {"p": "' %25.17f (`p')
        file write `fh' `", "lo": "' %25.17f (C[1,1]) `", "hi": "' %25.17f (C[1,2])
        file write `fh' `", "lo_x": "' %25.17f (`lox') `", "hi_x": "' %25.17f (`hix')
        file write `fh' `", "reps": "' (`reps') "}"
    }
}
file write `fh' _n "}" _n
file close `fh'
