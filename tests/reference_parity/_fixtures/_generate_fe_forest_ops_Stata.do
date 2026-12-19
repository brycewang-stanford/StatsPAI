* Stata side of test_fe_forest_ops_parity.py (pre-trend regression only).
*
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_fe_forest_ops_Stata.do
*
* Reads fe_forest_ops.csv, writes fe_forest_ops_Stata.txt (name,coef,se).
* xtreg, fe with period dummies and unit-clustered standard errors on the
* untreated cells: Stata's own count of parameters for the small-sample
* factor (unit effects nested in the clusters are not counted, the constant
* is). Official Stata only, no community package.
version 18
set type double
import delimited "fe_forest_ops.csv", clear
keep if d == 0
gen rel = time - cohort if cohort > 0
foreach g in hi lo {
    forvalues k = 1/2 {
        gen `g'_m`k' = (grp == "`g'") & (rel == -`k') & !missing(rel)
    }
}
xtset unit time
xtreg y hi_m1 hi_m2 lo_m1 lo_m2 i.time, fe vce(cluster unit)
tempname fh
file open `fh' using "fe_forest_ops_Stata.txt", write replace text
file write `fh' "name,coef,se" _n
foreach v in hi_m1 hi_m2 lo_m1 lo_m2 {
    file write `fh' "`v'," %21.17g (_b[`v']) "," %21.17g (_se[`v']) _n
}
file write `fh' "N," %21.17g (e(N)) "," %21.17g (e(N_clust)) _n
file write `fh' "stata_version," %21.17g (c(stata_version)) ",0" _n
file close `fh'
