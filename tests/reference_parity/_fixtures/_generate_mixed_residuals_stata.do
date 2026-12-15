* Stata reference for tests/reference_parity/test_mixed_residuals_parity.py.
* Reads mixed_residuals_data.csv, writes mixed_residuals_Stata.json:
* e(ll), e(b), e(V) diagonal and the _diparm-transformed variance parameters
* (estat sd is not used; the transformations are Stata's own r(table) rows).
* Run from this directory (Stata 18): stata-mp -b do _generate_mixed_residuals_stata.do
version 18
clear all
set more off
set processors 2
set type double
import delimited using "mixed_residuals_data.csv", clear asdouble
global TIGHT "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
tempname fh
file open `fh' using "mixed_residuals_Stata.json", write replace text
global FH `fh'
file write $FH "{"  _n `""_stata_version": "`c(stata_version)'""'

capture program drop dump
program define dump
    syntax , spec(string)
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = colsof(`b')
    file write $FH "," _n `""`spec'": {"ll": "' %23.16e (e(ll)) `", "converged": "' (e(converged)) `", "cmd": "`e(cmdline)'", "b": {"'
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        local sep = cond(`j' < `k', ", ", "")
        file write $FH `""`nm'": "' %23.16e (`b'[1,`j']) "`sep'"
    }
    file write $FH `"}, "se": {"'
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        local sep = cond(`j' < `k', ", ", "")
        file write $FH `""`nm'": "' %23.16e (sqrt(`V'[`j',`j'])) "`sep'"
    }
    file write $FH "}"
    * Kenward-Roger: degrees of freedom and adjusted standard errors
    if "`e(dfmethod)'" == "kroger" {
        tempname D Vd
        matrix `D' = e(df)
        matrix `Vd' = e(V_df)
        file write $FH `", "df": {"'
        forvalues j = 1/3 {
            local nm : word `j' of `names'
            local sep = cond(`j' < 3, ", ", "")
            file write $FH `""`nm'": "' %23.16e (`D'[1,`j']) "`sep'"
        }
        file write $FH `"}, "se_df": {"'
        forvalues j = 1/3 {
            local nm : word `j' of `names'
            local sep = cond(`j' < 3, ", ", "")
            file write $FH `""`nm'": "' %23.16e (sqrt(`Vd'[`j',`j'])) "`sep'"
        }
        file write $FH "}"
    }
    file write $FH "}"
end

capture program drop runfit
program define runfit
    gettoken spec 0 : 0
    display _n(2) "=== `spec': `0'"
    `0' $TIGHT
    dump, spec(`spec')
end

runfit ar2     mixed y x t || id:, mle residuals(ar 2, t(t))
runfit ar2_reml mixed y x t || id:, reml residuals(ar 2, t(t))
runfit ar3m    mixed y x t || id:, noconstant mle residuals(ar 3, t(t))
* every group with at least p + 1 rows (see the test for why)
bysort id (t): gen nobs = _N
runfit ar3_n4  mixed y x t if nobs >= 4 || id:, noconstant mle residuals(ar 3, t(t))
runfit ma1     mixed yma x t || id:, mle residuals(ma 1, t(t))
runfit ma2     mixed yma x t || id:, mle residuals(ma 2, t(t))
runfit ma2_by  mixed yma x t || id:, noconstant mle residuals(ma 2, t(t) by(g))
runfit band0   mixed y x t || id:, noconstant mle residuals(banded 0, t(t))
runfit band2   mixed yma x t || id:, noconstant mle residuals(banded 2, t(t))
runfit band1_by mixed yma x t || id:, noconstant mle residuals(banded 1, t(t) by(g))
runfit toep2   mixed yma x t || id:, noconstant mle residuals(toeplitz 2, t(t))
runfit toep2_by mixed yma x t || id:, noconstant mle residuals(toeplitz 2, t(t) by(g))
runfit toepall mixed y x t || id:, noconstant mle residuals(toeplitz, t(t))
runfit expo    mixed y x t || id:, noconstant mle residuals(exponential, t(tm))
runfit expo_re mixed y x t || id:, mle residuals(exponential, t(tm))
runfit expo_by mixed y x t || id:, noconstant mle residuals(exponential, t(tm) by(g))
* cluster-robust covariance with residual structures
runfit ar1_rob mixed y x t || id:, mle residuals(ar 1, t(t)) vce(robust)
runfit ex_rob  mixed y x t || id:, noconstant mle residuals(exchangeable) vce(robust)
runfit un_rob  mixed y x t || id:, noconstant mle residuals(unstructured, t(t)) vce(robust)
runfit by_rob  mixed y x t || id: t, covariance(unstructured) mle residuals(independent, by(g)) vce(robust)
runfit ma1_rob mixed yma x t || id:, noconstant mle residuals(ma 1, t(t)) vce(robust)
gen sch = ceil(id/4)
runfit ar1_clu mixed y x t || id:, mle residuals(ar 1, t(t)) vce(cluster sch)
runfit nest_rob mixed y x t || sch: || id:, mle vce(robust)
runfit nest_slope_rob mixed y x t || sch: || id: t, covariance(independent) mle vce(robust)
* Kenward-Roger degrees of freedom with residual structures
runfit ar2_kr  mixed yma x t || id:, noconstant reml residuals(ar 2, t(t)) dfmethod(kroger)
runfit ma1_kr  mixed yma x t || id:, noconstant reml residuals(ma 1, t(t)) dfmethod(kroger)
runfit toep2_kr mixed yma x t || id:, noconstant reml residuals(toeplitz 2, t(t)) dfmethod(kroger)
* (under the tight rules this one iterates without end on rounding noise)
global TIGHT "nrtolerance(1e-9)"
runfit band1_kr mixed yma x t || id:, noconstant reml residuals(banded 1, t(t)) dfmethod(kroger)
global TIGHT "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
runfit expo_kr mixed yma x t || id:, noconstant reml residuals(exponential, t(tm)) dfmethod(kroger)
file write $FH _n "}" _n
file close $FH
