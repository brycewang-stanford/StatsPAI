* Stata references for sp.assign_portfolios / sp.portfolio_sort.
*   stata-mp -b do _generate_portfolio_sort_Stata.do     (from this directory)
* xtile (official) forms the groups, newey (official) the standard errors.
* portfolio is st0697 (Zhu and Yang, Stata Journal 22(4), 2022):
*   net install st0697, from(http://www.stata-journal.com/software/sj22-4)
version 18
clear all
set type double
tempname out
import delimited using portfolio_sort_data.csv, clear asdouble
foreach k in 3 5 7 10 {
    gen byte q`k' = .
    gen byte p`k' = .
    quietly forvalues m = 1/60 {
        xtile t = signal if month == `m', nq(`k')
        replace q`k' = t if month == `m'
        drop t
        xtile t = price if month == `m', nq(`k')
        replace p`k' = t if month == `m'
        drop t
    }
}
preserve
keep id month q* p3 p5 p7 p10
export delimited using portfolio_sort_Stata_groups.csv, replace
restore
file open `out' using portfolio_sort_Stata.csv, write replace
file write `out' "quantity,value" _n
program define put
    args handle name value
    file write `handle' "`name'," %24.17g (`value') _n
end
foreach w in ew vw {
    preserve
    gen double wt = cond("`w'" == "vw", size, 1)
    gen double wr = wt * ret
    collapse (sum) wr wt (first) mkt smb, by(month q10)
    gen double r = wr / wt
    keep month q10 r mkt smb
    reshape wide r, i(month) j(q10)
    gen double hl = r10 - r1
    tsset month
    foreach v in r1 r5 hl {
        newey `v', lag(6)
        put `out' "`w'_`v'_mean" _b[_cons]
        put `out' "`w'_`v'_se" _se[_cons]
        put `out' "`w'_`v'_p" 2*ttail(e(df_r),abs(_b[_cons]/_se[_cons]))
        newey `v' mkt smb, lag(6)
        put `out' "`w'_`v'_alpha" _b[_cons]
        put `out' "`w'_`v'_alpha_se" _se[_cons]
        put `out' "`w'_`v'_b_mkt" _b[mkt]
    }
    restore
}
file close `out'
