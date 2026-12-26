* Stata references for sp.panel(method="mle"): xtreg, mle on panel_ec_data.csv.
* Run in this folder:  stata-mp -b do _generate_panel_mle_stata.do
* The regressor zs is close to irrelevant, so its small coefficient shows an
* error of the variance ratio that large coefficients hide. The fits are
* continued from their own estimates until nothing changes.
clear all
set more off
file open out using "panel_mle_stata.txt", write text replace
file write out "sample term b se" _n
foreach s in balanced unbalanced holes {
    import delimited using "panel_ec_data.csv", clear asdouble
    if "`s'" == "unbalanced" keep if keep == 1
    if "`s'" == "holes" keep if holes == 1
    generate double zs = mod(id * 7 + t * 5, 11) / 10
    xtset id t
    quietly xtreg y x1 x2 w zs, mle
    matrix b0 = e(b)
    quietly xtreg y x1 x2 w zs, mle from(b0) tolerance(1e-12) ltolerance(1e-15) nonrtolerance iterate(200)
    foreach v in x1 x2 w zs _cons {
        file write out "`s' `v' " %24.0g (_b[`v']) " " %24.0g (_se[`v']) _n
    }
    foreach v in sigma_u sigma_e {
        file write out "`s' `v' " %24.0g (_b[/`v']) " " %24.0g (_se[/`v']) _n
    }
    file write out "`s' ll " %24.0g (e(ll)) " ." _n
}
file close out
