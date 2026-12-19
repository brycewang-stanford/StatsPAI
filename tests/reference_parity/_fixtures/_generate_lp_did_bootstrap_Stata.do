* Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) with its nonabsorbing()
* option, and the bootstrap option (boottest), units 1-72 of lp_did_nonabsorbing_panel.csv:
* 12 clusters, so boottest enumerates the 2^12 Rademacher draws.
* Reference for sp.lp_did(n_boot=).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_bootstrap_Stata.do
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
            %24.16e (R[`i', 1]) `", "p": "' %12.4f (R[`i', 4]) `", "lo": "' %24.16e (R[`i', 5]) `", "hi": "' %24.16e (R[`i', 6]) `", "n": "' %12.0f (R[`i', 7]) "}"
    }
    local i = 1
    foreach nm in pre post {
        file write `fh' "," _n `"  {"panel": "`panel'", "spec": "`spec'", "kind": "pooled_`nm'", "h": null, "estimate": "' ///
            %24.16e (P[`i', 1]) `", "p": "' %12.4f (P[`i', 4]) `", "lo": "' %24.16e (P[`i', 5]) `", "hi": "' %24.16e (P[`i', 6]) `", "n": "' %12.0f (P[`i', 7]) "}"
        local ++i
    }
end

tempname fh
file open `fh' using "tests/reference_parity/_fixtures/lp_did_bootstrap_Stata.json", write replace
file write `fh' "[" _n `"  {"panel": "meta", "spec": "lpdid 1.0.2, Stata 18", "kind": "meta", "h": null, "estimate": null, "se": null, "n": null}"'

import delimited using "tests/reference_parity/_fixtures/lp_did_nonabsorbing_panel.csv", clear asdouble
keep if unit <= 72
gen double w = 1 + mod(unit * 5 + time * 3, 7) / 2
xtset unit time
local base "lpdid y, unit(unit) time(time) treat(d) pre_window(3) post_window(3) nograph cluster(st) bootstrap(9999) seed(1)"
quietly `base' nonabsorbing(4)
lpd_write `fh' panel stab4
quietly `base' nonabsorbing(, firsttreat notyet)
lpd_write `fh' panel first
quietly `base' nonabsorbing(4) rw
lpd_write `fh' panel stab4_rw
quietly `base' nonabsorbing(4) weights(w)
lpd_write `fh' panel stab4_w
quietly `base' nonabsorbing(4) ylags(2)
lpd_write `fh' panel stab4_ylags2
file write `fh' _n "]" _n
file close `fh'
