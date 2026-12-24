* Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) with its nonabsorbing()
* option, and the controls, ylags, dylags and absorb options, on lp_did_nonabsorbing_*.csv.
* Reference for sp.lp_did(controls=, y_lags=, dy_lags=, absorb=).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_covariates_Stata.do
version 18
clear all
set type double

capture program drop lpd_write
program define lpd_write
    args fh panel spec
    matrix R = e(results)
    matrix P = e(pooled_results)
    local names : rownames R
    local n = rowsof(R)
    forvalues i = 1/`n' {
        local nm : word `i' of `names'
        if "`nm'" == "pre1" continue
        if substr("`nm'", 1, 3) == "pre" local h = -real(substr("`nm'", 4, .))
        else local h = real(substr("`nm'", 4, .))
        file write `fh' "," _n `"  {"panel": "`panel'", "spec": "`spec'", "kind": "event", "h": `h', "estimate": "' ///
            %24.16e (R[`i', 1]) `", "se": "' %24.16e (R[`i', 2]) `", "p": "' (cond(missing(R[`i', 4]), "null", string(R[`i', 4], "%24.16e"))) ///
            `", "lo": "' (cond(missing(R[`i', 5]), "null", string(R[`i', 5], "%24.16e"))) `", "hi": "' (cond(missing(R[`i', 6]), "null", string(R[`i', 6], "%24.16e"))) `", "n": "' %12.0f (R[`i', 7]) "}"
    }
    local i = 1
    foreach nm in pre post {
        file write `fh' "," _n `"  {"panel": "`panel'", "spec": "`spec'", "kind": "pooled_`nm'", "h": null, "estimate": "' ///
            %24.16e (P[`i', 1]) `", "se": "' %24.16e (P[`i', 2]) `", "p": "' (cond(missing(P[`i', 4]), "null", string(P[`i', 4], "%24.16e"))) ///
            `", "lo": "' (cond(missing(P[`i', 5]), "null", string(P[`i', 5], "%24.16e"))) `", "hi": "' (cond(missing(P[`i', 6]), "null", string(P[`i', 6], "%24.16e"))) `", "n": "' %12.0f (P[`i', 7]) "}"
        local ++i
    }
end

tempname fh
file open `fh' using "tests/reference_parity/_fixtures/lp_did_covariates_Stata.json", write replace
file write `fh' "[" _n `"  {"panel": "meta", "spec": "lpdid 1.0.2, Stata 18", "kind": "meta", "h": null, "estimate": null, "se": null, "n": null}"'

foreach panel in panel gaps_clean {
    import delimited using "tests/reference_parity/_fixtures/lp_did_nonabsorbing_`panel'.csv", clear asdouble
    bysort unit (time): gen byte entered = sum(d) > 0
    gen double x = mod(unit * 7, 11) / 11 + time * mod(unit, 3) / 30
    gen byte region = mod(unit, 4)
    gen byte size = mod(unit, 3)
    xtset unit time
    local base "lpdid y, unit(unit) time(time) pre_window(4) post_window(6) nograph"
    foreach mode in stab4 first absorbing {
        if "`mode'" == "stab4" local m "treat(d) nonabsorbing(4)"
        if "`mode'" == "first" local m "treat(d) nonabsorbing(, firsttreat notyet)"
        if "`mode'" == "absorbing" local m "treat(entered)"
        if "`mode'" == "absorbing" & "`panel'" != "panel" continue
        quietly `base' `m' controls(x)
        lpd_write `fh' `panel' `mode'_x
        quietly `base' `m' ylags(2)
        lpd_write `fh' `panel' `mode'_ylags2
        quietly `base' `m' dylags(2)
        lpd_write `fh' `panel' `mode'_dylags2
        quietly `base' `m' absorb(region)
        lpd_write `fh' `panel' `mode'_absorb
        quietly `base' `m' absorb(region size) controls(x) ylags(1)
        lpd_write `fh' `panel' `mode'_all
        capture noisily quietly `base' `m' ylags(2) rw
        if _rc == 0 lpd_write `fh' `panel' `mode'_rw_ylags2
        else di "RC `mode' rw ylags " _rc
        capture noisily quietly `base' `m' absorb(region) rw
        if _rc == 0 lpd_write `fh' `panel' `mode'_rw_absorb
        else di "RC `mode' rw absorb " _rc
        capture noisily quietly `base' `m' absorb(region) controls(x) rw
        if _rc == 0 lpd_write `fh' `panel' `mode'_rw_absorb_x
        else di "RC `mode' rw absorb x " _rc
        if "`mode'" == "stab4" {
            quietly `base' `m' ylags(2) pmd(2)
            lpd_write `fh' `panel' `mode'_pmd2_ylags2
        }
    }
}
file write `fh' _n "]" _n
file close `fh'
