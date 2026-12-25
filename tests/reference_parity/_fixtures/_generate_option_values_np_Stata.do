* npregress(gradient_bandwidth = "cv"): the bandwidth of the derivative that
* Stata selects by default (test_option_values_np_Stata_parity.py). Stata 18.
*   cd tests/reference_parity/_fixtures; stata-mp -b do _generate_option_values_np_Stata.do
version 18
clear all
set processors 2
import delimited using np_kernel_data.csv, asdouble clear
tempname h
file open `h' using option_values_np_Stata.csv, write replace
file write `h' "tag|mean|effect|criterion" _n
* on b alone the cross-validated regression is the straight line: not used
npregress kernel y a, kernel(gaussian) tolerance(1e-13) ltolerance(1e-15) iterate(1000)
matrix B = e(bwidth)
matrix E = e(ilog_effect)
scalar last = .
forvalues j = 1/`=colsof(E)' {
    if !missing(E[1,`j']) & E[1,`j'] != 0 scalar last = E[1,`j']
}
file write `h' "a|" %21.0g (B[1,1]) "|" %21.0g (B[1,2]) "|" %21.0g (last) _n
npregress kernel y a b, kernel(gaussian) tolerance(1e-13) ltolerance(1e-15) iterate(1000)
matrix B = e(bwidth)
matrix E = e(ilog_effect)
scalar last = .
forvalues j = 1/`=colsof(E)' {
    if !missing(E[1,`j']) & E[1,`j'] != 0 scalar last = E[1,`j']
}
file write `h' "ab_a|" %21.0g (B[1,1]) "|" %21.0g (B[1,3]) "|" %21.0g (last) _n
file write `h' "ab_b|" %21.0g (B[1,2]) "|" %21.0g (B[1,4]) "|" %21.0g (last) _n
file close `h'
