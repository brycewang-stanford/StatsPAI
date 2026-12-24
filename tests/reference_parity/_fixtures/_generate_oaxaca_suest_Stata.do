* Reference values for sp.oaxaca(vce='suest'), read by
* tests/reference_parity/test_w5_causes_parity.py.
* Run from the repository root:
*   stata-mp -q -b do tests/reference_parity/_fixtures/_generate_oaxaca_suest_Stata.do
* Needs from SSC: oaxaca.
version 18
clear all
set processors 1
set type double
import delimited using "src/statspai/datasets/data/card_1995.csv", clear asdouble
tempname h
file open `h' using "tests/reference_parity/_fixtures/oaxaca_suest_Stata.csv", write text replace
file write `h' "case,name,b,se" _n
capture program drop dump
program define dump
    args h case
    matrix B = e(b)
    matrix V = e(V)
    local names : colfullnames B
    local j = 0
    foreach c of local names {
        local ++j
        file write `h' "`case',`c'," %24.17e (B[1,`j']) "," %24.17e (sqrt(V[`j',`j'])) _n
    }
end
local X educ exper expersq south smsa
foreach means in fixed "" {
    local tag = cond("`means'" == "", "stochastic", "fixed")
    oaxaca lwage `X', by(black) omega vce(robust) `means'
    dump `h' pooled_`tag'
    oaxaca lwage `X', by(black) weight(1) vce(robust) suest `means'
    dump `h' a_`tag'
    oaxaca lwage `X', by(black) weight(0) vce(robust) suest `means'
    dump `h' b_`tag'
}
file close `h'
