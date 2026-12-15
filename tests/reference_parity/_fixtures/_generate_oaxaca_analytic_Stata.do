* Stata 18 MP reference numbers for
* tests/reference_parity/test_oaxaca_analytic_parity.py.
* Jann's oaxaca with its default vce(analytic): classical OLS covariance
* of the group regressions. One "tag,kind,name,value" row per number.
* Run from the repository root:
*   stata-mp -q -b do tests/reference_parity/_fixtures/_generate_oaxaca_analytic_Stata.do
* Needs from SSC: oaxaca (run as a black box).
version 18
clear all
set more off
set type double

cap program drop dumpe
program define dumpe
    args tag
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = colsof(`b')
    forvalues i = 1/`k' {
        local nm : word `i' of `names'
        file write fh "`tag',b,`nm'," %24.17e (`b'[1,`i']) _n
        file write fh "`tag',se,`nm'," %24.17e (sqrt(`V'[`i',`i'])) _n
    }
end

file open fh using "tests/reference_parity/_fixtures/oaxaca_analytic_Stata.csv", write replace
file write fh "tag,kind,name,value" _n

import delimited using "src/statspai/datasets/data/card_1995.csv", clear asdouble
local X educ exper expersq south smsa
local wc = 2307/3010

* covariate means treated as estimated (the oaxaca default)
oaxaca lwage `X', by(black) weight(1) detail
dumpe ref0
oaxaca lwage `X', by(black) weight(0) detail
dumpe ref1
oaxaca lwage `X', by(black) weight(0.5) detail
dumpe reimers
oaxaca lwage `X', by(black) weight(`wc') detail
dumpe cotton
oaxaca lwage `X', by(black)
dumpe threefold

* covariate means held fixed
oaxaca lwage `X', by(black) weight(1) detail fixed
dumpe ref0_fixed
oaxaca lwage `X', by(black) weight(`wc') detail fixed
dumpe cotton_fixed
oaxaca lwage `X', by(black) fixed
dumpe threefold_fixed

file close fh
