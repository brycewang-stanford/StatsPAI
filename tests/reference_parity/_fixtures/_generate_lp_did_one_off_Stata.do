* Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) with its nonabsorbing()
* option, and the oneoff suboption, on the panels of _generate_lp_did_one_off_data.py.
* Reference for sp.lp_did(one_off=True).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_one_off_Stata.do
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
file open `fh' using "tests/reference_parity/_fixtures/lp_did_one_off_Stata.json", write replace
file write `fh' "[" _n `"  {"panel": "meta", "spec": "lpdid 1.0.2, Stata 18", "kind": "meta", "h": null, "estimate": null, "se": null, "n": null}"'

foreach panel in panel gaps {
    import delimited using "tests/reference_parity/_fixtures/lp_did_one_off_`panel'.csv", clear asdouble
    xtset unit time
    local base "lpdid y, unit(unit) time(time) treat(d) pre_window(4) post_window(6) nograph"
    quietly `base' nonabsorbing(4, oneoff)
    lpd_write `fh' `panel' stab4
    quietly `base' nonabsorbing(2, oneoff)
    lpd_write `fh' `panel' stab2
    quietly `base' nonabsorbing(4, notyet oneoff)
    lpd_write `fh' `panel' stab4_notyet
    quietly `base' nonabsorbing(, firsttreat notyet oneoff)
    lpd_write `fh' `panel' first_notyet
    quietly `base' nonabsorbing(4, firsttreat oneoff)
    lpd_write `fh' `panel' stab4_first
    quietly `base' nonabsorbing(4, oneoff) nevertreated
    lpd_write `fh' `panel' stab4_never
    quietly `base' nonabsorbing(, firsttreat oneoff) nevertreated
    lpd_write `fh' `panel' first_never
}
file write `fh' _n "]" _n
file close `fh'
