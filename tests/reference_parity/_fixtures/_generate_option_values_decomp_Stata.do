* ---------------------------------------------------------------------------
* Decompositions: option values (test_option_values_decomp_parity.py)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_decomp_Stata.do
* SSC oaxaca_rif / rifhdreg (package rif) and oaxaca, as black boxes.
* ---------------------------------------------------------------------------
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_decomp_Stata.csv", write replace
file write `h' "key,pos,name,b" _n
global H `h'

program put
    args key
    tempname b
    matrix `b' = e(b)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',`k',"`nm'","' %24.16g (`b'[1,`k']) _n
    }
end

* ---- reweighted RIF decomposition of a positive outcome
import delimited using "`fx'/decomp_cps.csv", clear asdouble
generate double wage = exp(log_wage / 2)
local x education experience tenure
local k = 0
* variance of logs: rif(logvar) is another statistic, around ln(mean)
generate double lwage = ln(wage)
foreach rif in "std" "var" "entropy(0)" "entropy(1)" "atkin(1)" "gini" "mean" {
    local ++k
    forvalues g = 0/1 {
        local y = cond("`rif'" == "var", "lwage", "wage")
        quietly oaxaca_rif `y' `x', by(female) rif(`rif') rwlogit(`x') wgt(`g') nose
        put `=word("std log_var theil_l theil_t atkinson gini mean", `k')'_wgt`g'
    }
}

* ---- two-factor decomposition of a rate: composition and rates of cells
generate cell = 1 + (education > 12) + (education > 15)
tabulate cell, generate(c)
generate high = log_wage > 2.5
forvalues w = 0/1 {
    quietly oaxaca high c2 c3, by(female) weight(`w') nodetail
    put cells_w`w'
}
quietly oaxaca high c2 c3, by(female) weight(0.5) nodetail
put cells_half
file close `h'
