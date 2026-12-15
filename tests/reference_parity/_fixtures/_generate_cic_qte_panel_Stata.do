* Stata 18 MP reference for tests/reference_parity/test_cic_qte_parity.py
* (cic from SSC, run as a black box). Data: see cic_qte_panel.csv (see test_cic_qte_parity.py).
* Run from the repository root:
*   stata-mp -q -b do tests/reference_parity/_fixtures/_generate_cic_qte_panel_Stata.do
version 18
clear all
set type double
import delimited using "tests/reference_parity/_fixtures/cic_qte_panel.csv", clear asdouble
gen byte post = (t == 2)
cic all y treat post, at(10(10)90) vce(none)
matrix B = e(b)
file open fh using "tests/reference_parity/_fixtures/cic_qte_panel_Stata.csv", write replace
file write fh "name,value" _n
file write fh "discrete_ci:mean," %24.17e (B[1, "discrete_ci:mean"]) _n
forvalues q = 10(10)90 {
    file write fh "discrete_ci:q`q'," %24.17e (B[1, "discrete_ci:q`q'"]) _n
}
file close fh
