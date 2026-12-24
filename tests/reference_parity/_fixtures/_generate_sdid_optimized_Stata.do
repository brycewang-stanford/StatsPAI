* Stata sdid 2.0.2 (SSC), covariates by the "optimized" method, with and
* without its default standardisation of the covariates. Data:
* sdid_optimized_covariates.csv (test_sdid_optimized_covariates.py::df).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_sdid_optimized_Stata.do
version 18
clear all
set processors 1
set type double
import delimited "tests/reference_parity/_fixtures/sdid_optimized_covariates.csv", clear asdouble
file open fh using "tests/reference_parity/_fixtures/sdid_optimized_Stata.csv", write text replace
file write fh "covariates,scaling,estimate" _n
foreach c in "x" "x x2" {
    sdid packspercapita sid year treated, vce(noinference) covariates(`c')
    file write fh "`c',zscore," %21.15e (e(ATT)) _n
    sdid packspercapita sid year treated, vce(noinference) covariates(`c') unstandardized
    file write fh "`c',none," %21.15e (e(ATT)) _n
}
file close fh
