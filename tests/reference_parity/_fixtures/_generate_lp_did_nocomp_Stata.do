* Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) with its nonabsorbing()
* option, and the nocomp option, on panels written by the two data generators.
* Reference for sp.lp_did(fixed_sample=True).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_nocomp_Stata.do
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
            %24.16e (R[`i', 1]) `", "se": "' %24.16e (R[`i', 2]) `", "p": "' %24.16e (R[`i', 4]) ///
            `", "lo": "' %24.16e (R[`i', 5]) `", "hi": "' %24.16e (R[`i', 6]) `", "n": "' %12.0f (R[`i', 7]) "}"
    }
    local i = 1
    foreach nm in pre post {
        file write `fh' "," _n `"  {"panel": "`panel'", "spec": "`spec'", "kind": "pooled_`nm'", "h": null, "estimate": "' ///
            %24.16e (P[`i', 1]) `", "se": "' %24.16e (P[`i', 2]) `", "p": "' %24.16e (P[`i', 4]) ///
            `", "lo": "' %24.16e (P[`i', 5]) `", "hi": "' %24.16e (P[`i', 6]) `", "n": "' %12.0f (P[`i', 7]) "}"
        local ++i
    }
end

tempname fh
file open `fh' using "tests/reference_parity/_fixtures/lp_did_nocomp_Stata.json", write replace
file write `fh' "[" _n `"  {"panel": "meta", "spec": "lpdid 1.0.2, Stata 18", "kind": "meta", "h": null, "estimate": null, "se": null, "n": null}"'

foreach panel in nonabsorbing_panel nonabsorbing_gaps_clean one_off_panel one_off_gaps {
    import delimited using "tests/reference_parity/_fixtures/lp_did_`panel'.csv", clear asdouble
    bysort unit (time): gen byte entered = sum(d) > 0
    xtset unit time
    local base "lpdid y, unit(unit) time(time) pre_window(4) post_window(6) nograph nocomp"
    local o = cond(strpos("`panel'", "one_off"), "oneoff", "")
    quietly `base' treat(d) nonabsorbing(4, `o')
    lpd_write `fh' `panel' stab4
    quietly `base' treat(d) nonabsorbing(4, notyet `o')
    lpd_write `fh' `panel' stab4_notyet
    quietly `base' treat(d) nonabsorbing(, firsttreat notyet `o')
    lpd_write `fh' `panel' first_notyet
    quietly `base' treat(d) nonabsorbing(, firsttreat `o') nevertreated
    lpd_write `fh' `panel' first_never
    if "`o'" == "" {
        quietly `base' treat(d) nonabsorbing(4, firsttreat)
        lpd_write `fh' `panel' stab4_first
        quietly `base' treat(entered)
        lpd_write `fh' `panel' absorbing
        quietly `base' treat(entered) nevertreated
        lpd_write `fh' `panel' absorbing_never
    }
}
file write `fh' _n "]" _n
file close `fh'
