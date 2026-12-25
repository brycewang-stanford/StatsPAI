* ---------------------------------------------------------------------------
* lasso linear: length and early stop of the grid
* (test_option_values_selection_parity.py)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_selection_Stata.do
* ---------------------------------------------------------------------------
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_selection_Stata.csv", write replace
file write `h' "key,name,value" _n
import delimited using "`fx'/stata_lasso_a.csv", clear asdouble
local k = 0
foreach o in "grid(30)" "grid(30, ratio(0.01))" "stop(0.01)" "stop(0)" "grid(12) stop(0.001)" {
    local ++k
    quietly lasso linear y x*, selection(bic) `o' tolerance(1e-13)
    file write `h' "bic`k',lambda," %24.16g (e(lambda_sel)) _n
    file write `h' "bic`k',bic_min," %24.16g (e(bic_min)) _n
    tempname b
    matrix `b' = e(b)
    local names : colnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        file write `h' "bic`k',b:`nm'," %24.16g (`b'[1,`j']) _n
    }
    quietly lasso linear y x*, selection(none) `o' tolerance(1e-13)
    quietly lassoknots, alllambdas
    matrix K = r(table)
    file write `h' "bic`k',grid," %24.16g (K[`=rowsof(K)',1]) _n
    file write `h' "bic`k',last," %24.16g (K[`=rowsof(K)',2]) _n
}
file close `h'
