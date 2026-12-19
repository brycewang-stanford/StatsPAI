* Reference for sp.didregress (default aggregation) and its two
* postestimation tests: Stata 18 -didregress- / -xtdidregress-,
* -estat ptrends-, -estat granger- on didregress_mpdta.csv
* (_generate_didregress_mpdta_data.py).
*
* Two samples: the never-treated counties with the 2006 cohort (one
* treatment date, so the tests are available), and all cohorts (staggered).
* Each with and without the covariate x, as repeated cross-sections
* (didregress) and as a panel (xtdidregress).
*
* -estat ptrends- fits the linear-trend model on raw years, which are
* nearly collinear with the treatment dummy; its F carries about 3e-6 of
* conditioning error. The same model with time centred at the last
* pre-treatment year (areg below) is written out as ptrends_F_centred.
*
* Run from the repository root with Stata 18:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_didregress_mpdta_Stata.do
version 18
set type double
clear all

tempname fh
file open `fh' using "tests/reference_parity/_fixtures/didregress_mpdta_Stata.json", ///
    write replace text
file write `fh' "{" _n

capture program drop one_fit
program define one_fit
    args fh key sample cmd covs
    import delimited "tests/reference_parity/_fixtures/didregress_mpdta.csv", clear asdouble
    if "`sample'" == "two_group" keep if first_treat == 0 | first_treat == 2006
    if "`covs'" == "none" local covs
    if "`cmd'" == "xtdidregress" xtset countyreal year
    `cmd' (lemp `covs') (d), group(countyreal) time(year)
    matrix T = r(table)
    file write `fh' `"  "`key'": {"atet": "' %24.16e (T[1, 1]) `", "se": "' %24.16e (T[2, 1]) ///
        `", "p": "' %24.16e (T[4, 1]) `", "ll": "' %24.16e (T[5, 1]) `", "ul": "' %24.16e (T[6, 1]) ///
        `", "df": "' (T[7, 1]) `", "N": "' (e(N))
    if "`sample'" == "two_group" {
        estat ptrends
        file write `fh' `", "ptrends_F": "' %24.16e (r(F)) `", "ptrends_p": "' %24.16e (r(p)) ///
            `", "ptrends_df_r": "' (r(df_r))
        estat granger
        file write `fh' `", "granger_F": "' %24.16e (r(F)) `", "granger_p": "' %24.16e (r(p)) ///
            `", "granger_df": "' (r(df)) `", "granger_df_r": "' (r(df_r))
        * the linear-trend model (ATET dummy plus a pre and a post trend for
        * the treated) with time centred at the last pre-period
        gen byte treated = first_treat == 2006
        gen byte pre = year < 2006
        gen double tc = year - 2005
        gen double tr_pre = treated * pre * tc
        gen double tr_post = treated * (1 - pre) * tc
        if "`cmd'" == "xtdidregress" {
            xtreg lemp d tr_pre tr_post `covs' i.year, fe vce(cluster countyreal)
        }
        else {
            areg lemp d tr_pre tr_post `covs' i.year, absorb(countyreal) vce(cluster countyreal)
        }
        test tr_pre
        file write `fh' `", "ptrends_F_centred": "' %24.16e (r(F))
    }
    file write `fh' "}," _n
end

foreach sample in two_group staggered {
    foreach cmd in didregress xtdidregress {
        foreach covs in none x {
            one_fit `fh' "`sample'|`cmd'|`covs'" `sample' `cmd' `covs'
        }
    }
}
file write `fh' `"  "_meta": {"stata_version": "`c(stata_version)'", "born": "`c(born_date)'"}"' _n
file write `fh' "}" _n
file close `fh'
