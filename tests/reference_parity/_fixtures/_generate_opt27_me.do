* Reference numbers for test_opt27_me_Stata_parity.py: ordered outcomes with an
* offset and crossed factors. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_me.do
version 18
clear all
set type double
local fx "tests/reference_parity/_fixtures"
import delimited "`fx'/opt27_me.csv", clear asdouble
tempname h
file open `h' using "`fx'/opt27_me_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
program put
    args h key
    file write `h' "`key',ll," %21.16g (e(ll)) "," %9.0f (e(N)) _n
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local j = 0
    foreach n of local names {
        local ++j
        file write `h' "`key',`n'," %21.16g (`b'[1,`j']) "," %21.16g (sqrt(`V'[`j',`j'])) _n
    }
end
local tight "nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-14)"
foreach c in meologit meoprobit {
    `c' yor x z, offset(lexp) || id:, intmethod(mcaghermite) intpoints(30) `tight'
    put `h' `c'_offset
}
* meoprobit with these crossed factors does not converge in Stata 18
meologit yor x z, offset(lexp) || _all: R.rater || id:, intmethod(laplace) `tight'
put `h' meologit_crossed
menbreg ynb x z, offset(lexp) || id:, intmethod(mcaghermite) intpoints(30) `tight'
put `h' menbreg_offset
meglm yga x z, family(gamma) offset(lexp) || id:, intmethod(mcaghermite) intpoints(30) `tight'
put `h' megamma_offset
mixed yli x z || id:, ml residuals(independent, by(arm)) `tight'
put `h' mixed_ml
mixed yli x z || id:, reml residuals(independent, by(arm)) `tight'
put `h' mixed_reml
mixed yli x z || id:, ml residuals(independent, by(arm)) vce(cluster state) `tight'
put `h' mixed_cluster
mixed yli x z || id: x, ml covariance(unstructured) vce(cluster state) `tight'
put `h' mixed_slope_cluster
file close `h'
