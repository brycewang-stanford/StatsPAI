* Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) with its nonabsorbing()
* option, and the weights, pre_pooled and post_pooled options, on lp_did_nonabsorbing_*.csv.
* Reference for sp.lp_did(weights=, pooled_pre=, pooled_post=).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_weights_Stata.do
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
file open `fh' using "tests/reference_parity/_fixtures/lp_did_weights_Stata.json", write replace
file write `fh' "[" _n `"  {"panel": "meta", "spec": "lpdid 1.0.2, Stata 18", "kind": "meta", "h": null, "estimate": null, "se": null, "n": null}"'

foreach panel in panel gaps_clean {
    import delimited using "tests/reference_parity/_fixtures/lp_did_nonabsorbing_`panel'.csv", clear asdouble
    gen double x = mod(unit * 7, 11) / 11 + time * mod(unit, 3) / 30
    gen double w = 1 + mod(unit * 5 + time * 3, 7) / 2
    xtset unit time
    local base "lpdid y, unit(unit) time(time) pre_window(4) post_window(6) nograph"
    foreach mode in stab4 first {
        if "`mode'" == "stab4" local m "treat(d) nonabsorbing(4)"
        if "`mode'" == "first" local m "treat(d) nonabsorbing(, firsttreat notyet)"
        quietly `base' `m' weights(w)
        lpd_write `fh' `panel' `mode'_w
        quietly `base' `m' weights(w) controls(x)
        lpd_write `fh' `panel' `mode'_w_x
        quietly `base' `m' weights(w) rw
        lpd_write `fh' `panel' `mode'_w_rw
        quietly `base' `m' weights(w) rw controls(x)
        lpd_write `fh' `panel' `mode'_w_rw_x
        quietly `base' `m' post_pooled(1 4) pre_pooled(3 4)
        lpd_write `fh' `panel' `mode'_pool14
        quietly `base' `m' post_pooled(3) pre_pooled(3)
        lpd_write `fh' `panel' `mode'_pool3
    }
}
file write `fh' _n "]" _n
file close `fh'
