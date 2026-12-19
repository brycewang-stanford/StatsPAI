* =====================================================================
*  The two-way fixed-effects coefficient of sp.twfe_decomposition in Stata:
*  standard error clustered by unit, p-value and interval from t(G - 1).
*
*  Two samples of tests/r_parity/data/16_bjs.csv (mpdta, 500 counties,
*  2003-2007): all counties, and the 24 counties kept by the rule below,
*  where t(23) and the normal are far apart.
*
*  Run from this directory:
*     stata-mp -b do _generate_twfe_decomposition_se_Stata.do
*  Environment: Stata 18 MP, official xtreg.
* =====================================================================
version 18
clear all
set more off
set type double

tempname out
file open `out' using "twfe_decomposition_se_Stata.json", write replace
file write `out' "{" _n `" "_meta": {"Stata": "`c(stata_version)'", "command": "xtreg lemp D i.year, fe vce(cluster countyreal)"}"'
foreach s in all few {
    import delimited using "../../r_parity/data/16_bjs.csv", clear asdouble
    if "`s'" == "few" {
        egen rank = group(countyreal)
        keep if mod(rank, 21) == 5
    }
    capture confirm string variable first_treat
    if !_rc {
        replace first_treat = "" if inlist(first_treat, "NA", "Inf", "inf")
        destring first_treat, replace
    }
    gen byte D = first_treat > 0 & !missing(first_treat) & year >= first_treat
    xtset countyreal year
    xtreg lemp D i.year, fe vce(cluster countyreal)
    matrix T = r(table)
    file write `out' "," _n `" "`s'": {"n": "' %9.0f (e(N)) `", "n_clusters": "' %9.0f (e(N_clust))
    foreach r in b se t pvalue ll ul df {
        local v = T[rownumb(T, "`r'"), colnumb(T, "D")]
        file write `out' `", "`r'": "' %24.16e (`v')
    }
    file write `out' "}"
}
file write `out' _n "}" _n
file close `out'
