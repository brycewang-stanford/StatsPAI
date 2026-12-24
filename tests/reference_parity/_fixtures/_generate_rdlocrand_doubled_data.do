* The data of _generate_rdlocrand_doubled_Stata.do and _generate_rdlocrand_abs_R.R:
* a skewed outcome with ties, so that the two two-sided p-values differ.
* Run from tests/reference_parity/_fixtures:
*   stata-mp -b do _generate_rdlocrand_doubled_data.do
version 18
clear
set seed 5
set obs 60
gen x = (_n-30.5)/10
gen d = x >= 0
gen double y = round(rexponential(1),.2) + .3*d
gen double w = round(rexponential(1)^2,.1)
export delimited using rdlocrand_doubled_data.csv, replace datafmt
