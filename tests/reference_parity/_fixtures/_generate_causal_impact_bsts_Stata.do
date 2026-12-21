* sp.causal_impact(method = "bsts") against Stata causalimpact (SSC,
* Distribution-Date 20260805), 2026-12-22. The protocol and the margins are
* in _generate_causal_impact_bsts_py.py and were written before either side
* was run. The ado is run as a black box; install it in a scratch PLUS:
*
*   sysdir set PLUS <scratch>/plus
*   ssc install causalimpact
*   stata-mp -b do _generate_causal_impact_bsts_Stata.do
*
* Writes ci_bsts_<case>_Stata.csv (20 seeds, niter 10000, burn-in 0.1 niter,
* the command's default) and ci_bsts_screen_Stata.csv (one run at the
* defaults, seed 1). sigma_obs and sigma_level are reported by the command
* in the units of y; they are divided here by the pre-period sd of y.
* (A first run on 2026-12-22 subtracted the macro `t' instead of the names
* t and y from the covariate list, so it regressed y on t and y; it was
* discarded before any comparison and rerun with the same seeds.)
version 18
args plus tag seed0
if "`plus'" != "" sysdir set PLUS "`plus'"
if "`seed0'" == "" local seed0 1000
local here "`c(pwd)'"
local K 20

foreach case in ll reg2 ss6 {
    if "`case'" == "ll" local t0 61
    else local t0 71
    import delimited using "`here'/ci_bsts_`case'.csv", clear asdouble
    tsset t
    local n = _N
    local pre1 = `t0' - 1
    quietly summarize y if t <= `pre1'
    local sdy = r(sd)
    unab cov : *
    local notcov t y
    local cov : list cov - notcov
    tempname pf
    postfile `pf' long seed str20 name double(mean sd) ///
        using "`here'/ci_bsts_`case'`tag'_Stata.dta", replace
    forvalues k = 1/`K' {
        local s = `seed0' + 100000 * `k'
        quietly causalimpact y `cov', pre(1 `pre1') post(`t0' `n') ///
            niter(10000) seed(`s') nodots notable
        matrix S = e(summary)
        post `pf' (`s') ("abs_effect") (S[1, 6]) (S[1, 9])
        post `pf' (`s') ("abs_effect_lower") (S[1, 7]) (.)
        post `pf' (`s') ("abs_effect_upper") (S[1, 8]) (.)
        post `pf' (`s') ("rel_effect") (S[1, 10]) (S[1, 13])
        post `pf' (`s') ("p") (S[1, 15]) (.)
        post `pf' (`s') ("sigma_obs") (e(sigma_obs) / `sdy') (.)
        post `pf' (`s') ("sigma_level") (e(sigma_level) / `sdy') (.)
        if "`cov'" != "" {
            matrix B = e(b)
            matrix V = e(V)
            matrix I = e(inclusion)
            local j 0
            foreach v of local cov {
                local ++j
                post `pf' (`s') ("beta[`v']") (B[1, `j']) (sqrt(V[`j', `j']))
                if "`case'" == "ss6" post `pf' (`s') ("pip[`v']") (I[`j', 1]) (.)
            }
        }
    }
    postclose `pf'
    use "`here'/ci_bsts_`case'`tag'_Stata.dta", clear
    format mean sd %24.17g
    export delimited using "`here'/ci_bsts_`case'`tag'_Stata.csv", replace datafmt
    erase "`here'/ci_bsts_`case'`tag'_Stata.dta"
}

* ---- S screen: the defaults (niter 1000), seed 1 ------------------------------
tempname ps
postfile `ps' str6 case str20 name double value ///
    using "`here'/ci_bsts_screen_Stata.dta", replace
foreach case in ll reg2 ss6 {
    if "`case'" == "ll" local t0 61
    else local t0 71
    import delimited using "`here'/ci_bsts_`case'.csv", clear asdouble
    tsset t
    local n = _N
    local pre1 = `t0' - 1
    unab cov : *
    local notcov t y
    local cov : list cov - notcov
    quietly causalimpact y `cov', pre(1 `pre1') post(`t0' `n') seed(1) ///
        nodots notable
    matrix S = e(summary)
    local cn : colnames S
    local j 0
    foreach c of local cn {
        local ++j
        post `ps' ("`case'") ("`c'") (S[1, `j'])
    }
}
postclose `ps'
use "`here'/ci_bsts_screen_Stata.dta", clear
format value %24.17g
export delimited using "`here'/ci_bsts_screen_Stata.csv", replace datafmt
erase "`here'/ci_bsts_screen_Stata.dta"
