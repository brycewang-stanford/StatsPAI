* Stata boottest (Roodman et al. 2019) WRE bootstrap after ivregress 2sls
* with clustered SEs; 10 clusters, so reps(2000) enumerates all 2^10
* Rademacher sign vectors and the p-value is exact.
*   python tests/reference_parity/_fixtures/_generate_iv_wild_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_iv_wild_Stata.do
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
    qui boottest `v' = `outer', reps(2000) weight(rademacher) nograph noci
    assert r(p) <= .05
    qui boottest `v' = `inner', reps(2000) weight(rademacher) nograph noci
    assert r(p) > .05
    forvalues k = 1/50 {
        local mid = (`outer' + `inner') / 2
        qui boottest `v' = `mid', reps(2000) weight(rademacher) nograph noci
        if r(p) > .05 local inner = `mid'
        else local outer = `mid'
    }
    return scalar x = (`outer' + `inner') / 2
end
import delimited using "tests/reference_parity/_fixtures/iv_wild_data.csv", clear asdouble
qui ivregress 2sls y w (x = z), vce(cluster cl)
qui boottest x, reps(2000) weight(rademacher) nograph
local p = r(p)
local reps = r(reps)
matrix C = r(CI)
local w = .02 * (C[1,2] - C[1,1])
crossing x `=C[1,1] - `w'' `=C[1,1] + `w''
local lox = r(x)
crossing x `=C[1,2] + `w'' `=C[1,2] - `w''
local hix = r(x)
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/iv_wild_Stata.json", write replace
file write `fh' "{" `""p": "' %25.17f (`p') `", "lo": "' %25.17f (C[1,1])
file write `fh' `", "hi": "' %25.17f (C[1,2])
file write `fh' `", "lo_x": "' %25.17f (`lox') `", "hi_x": "' %25.17f (`hix') `", "reps": "' (`reps') "}" _n
file close `fh'
