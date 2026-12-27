* Stata rdrobust 11.1.3 (21 December 2026) on the Senate data with covariates.
* Run in this folder: stata-mp -b do _generate_rd_release_414_Stata.do [ado dir]
* net install rdrobust, from(https://raw.githubusercontent.com/rdpackages/rdrobust/main/stata)
version 18
set processors 2
set more off
args plus
if "`plus'" != "" sysdir set PLUS "`plus'"
which rdrobust
import delimited rd_senate_covs.csv, clear case(preserve) asdouble
tempname f
file open `f' using rd_release_414_Stata.csv, write replace text
file write `f' "id,h,b,coef_cl,coef_bc,se_cl,se_rb" _n
foreach v in nn hc1 hc2 cr1 cr2 {
    foreach c in auto h5b50 h50b20 covs p2uni {
        local vce = cond(inlist("`v'","cr1","cr2"), "vce(`v' state_id)", "vce(`v')")
        local o ""
        if "`c'" == "h5b50" local o "h(5) b(50)"
        if "`c'" == "h50b20" local o "h(50) b(20)"
        if "`c'" == "covs" local o "covs(class termshouse termssenate)"
        if "`c'" == "p2uni" local o "p(2) kernel(uniform)"
        quietly rdrobust y x, `vce' `o'
        file write `f' "`v'_`c'"
        foreach s in h_l b_l tau_cl tau_bc se_tau_cl se_tau_rb {
            file write `f' "," %24.17g (e(`s'))
        }
        file write `f' _n
    }
}
file close `f'
