* Stata side of the comparison of sp.machado_mata with mmsel (SSC, 1 Feb
* 2012). Plan and margins: test_machado_mata_mmsel_equivalence.py (written
* before this was run).
*   do _generate_mmsel_seed_Stata.do <private ado directory> <empty scratch directory>
* run from tests/reference_parity/_fixtures. mmsel writes its working files
* into the current directory, so it runs in the scratch directory.
* Each repetition simulates 5,000 draws; logs/gaps.dta keeps one row per
* repetition: overall, explained and unexplained gap at 5, 10, ..., 95%.
version 18
clear all
set more off
args ados scratch
adopath ++ "`ados'"
set type double
import delimited using dq_wage.csv, clear asdouble
local here "`c(pwd)'"
quietly cd "`scratch'"
gen pid = _n
gen male = 1 - female
set seed 20261220
quietly mmsel log_wage educ exper tenure, group(male) group1 filename(study) reps(400)
use logs/gaps.dta, clear
quietly cd "`here'"
assert _N == 400
tempname h
file open `h' using mmsel_seed_Stata.csv, write replace
file write `h' "term,tau,mean,sd,reps" _n
foreach t in ovgap expgap unexpgap {
    forvalues i = 1/19 {
        quietly summarize `t'`i'
        file write `h' "`t'," %4.2f (`i'*0.05) "," %21.17g (r(mean)) "," %21.17g (r(sd)) ",400" _n
    }
}
file close `h'
