* Reference for sp.pretrends_test: the joint test that the pre-treatment
* event-study coefficients are zero.
*
*   A. Two-way fixed-effects event study (sp.event_study) on
*      event_study_grid.csv: reghdfe on event-time dummies, clustered on the
*      unit, then -testparm- on the leads. Stata reports F(K, G - 1).
*      Cases: staggered adoption, window (-4, 4), reference -1;
*             the same, leads -3 and -2 only (sp.pretrends_test(window=));
*             one adoption date, window (-3, 5), a covariate;
*             staggered, reference -2, unit weights.
*   B. sp.did_imputation(pretrends=3) on Track A module 05's CSV:
*      did_imputation (Borusyak, SSC) reports e(pre_F), e(pre_p), e(pre_df)
*      from its auxiliary regression on the untreated observations.
*
* Relative time outside the window is binned into the endpoints, as
* sp.event_study documents; never-treated units have no dummy.
*
* Run from the repository root with Stata 18:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_pretrends_test_Stata.do
version 18
set type double
clear all

tempname fh
file open `fh' using "tests/reference_parity/_fixtures/pretrends_test_Stata.json", ///
    write replace text
file write `fh' "{" _n

capture program drop one_case
program define one_case
    args fh key lo hi ref cov wt single tested
    import delimited "tests/reference_parity/_fixtures/event_study_grid.csv", clear asdouble
    if "`single'" == "1" keep if g == 0 | g == 7
    gen rel = time - g if g > 0
    replace rel = `lo' if rel < `lo' & g > 0
    replace rel = `hi' if rel > `hi' & g > 0
    local dums
    forvalues k = `lo'/`hi' {
        if `k' == `ref' continue
        local nm = cond(`k' < 0, "d_m" + string(-`k'), "d_p" + string(`k'))
        gen `nm' = (rel == `k') & g > 0
        local dums `dums' `nm'
    }
    local covs
    if "`cov'" != "none" local covs `cov'
    if "`wt'" == "none" {
        reghdfe y `dums' `covs', absorb(unit time) vce(cluster unit)
    }
    else {
        reghdfe y `dums' `covs' [aw = `wt'], absorb(unit time) vce(cluster unit)
    }
    testparm `tested'
    file write `fh' `"  "`key'": {"F": "' %24.16e (r(F)) `", "p": "' %24.16e (r(p)) ///
        `", "df": "' (r(df)) `", "df_r": "' (r(df_r)) `", "N": "' (e(N)) ///
        `", "tested": "`tested'"}, "' _n
end

one_case `fh' "stag_w4_ref1"        -4 4 -1 none none 0 "d_m4 d_m3 d_m2"
one_case `fh' "stag_w4_ref1_win32"  -4 4 -1 none none 0 "d_m3 d_m2"
one_case `fh' "single_w35_ref1_x"   -3 5 -1 x    none 1 "d_m3 d_m2"
one_case `fh' "stag_w4_ref2_w"      -4 4 -2 none w    0 "d_m4 d_m3 d_m1"

import delimited "tests/r_parity/data/05_sunab.csv", clear asdouble
replace first_treat = . if first_treat == 0
did_imputation lemp countyreal year first_treat, horizons(0/3) pretrends(3) ///
    autosample tol(1e-12) maxit(100000)
ereturn list
file write `fh' `"  "bjs_mpdta_pre3": {"F": "' %24.16e (e(pre_F)) `", "p": "' %24.16e (e(pre_p)) ///
    `", "df": "' (e(pre_df)) "}," _n

cap noi which reghdfe
cap noi which did_imputation
file write `fh' `"  "_meta": {"stata_version": "`c(stata_version)'", "reghdfe": "6.13.1 10Jan2026", "did_imputation": "November 22, 2023"}"' _n
file write `fh' "}" _n
file close `fh'
