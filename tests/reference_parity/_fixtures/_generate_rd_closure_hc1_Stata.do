* HC1 standard errors of the kernel-weighted local-linear fits behind
* sp.kink_unified, sp.rd_multi_score, sp.rd_interference and the CDF part of
* sp.rd_distribution, against Stata 18 `regress [aw = kernel], vce(robust)`.
* Fixed bandwidths only (the default bandwidth is an R type-7 IQR). The
* thresholds of the CDF part are Stata's own percentiles of y: with 1,500
* distinct values they fall between the same two order statistics as the
* type-7 quantiles StatsPAI uses, so the indicators 1{y <= y_q} are the same.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rd_closure_hc1_Stata.do
version 18
clear all
set type double
import delimited using "tests/reference_parity/_fixtures/rd_closure.csv", clear asdouble
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/rd_closure_hc1_Stata.json", write replace
file write `fh' "{" _n

* ---- kink_unified, h = 0.4
gen double w = max(0, 1 - abs(x) / 0.4)
gen double t = x >= 0
gen double tx = t * x
qui regress y x t tx [aw = w] if w > 0, vce(robust)
file write `fh' `"  "kink_h04": {"n": `e(N)', "jump": "' %24.16e (_b[t]) `", "se_jump": "' %24.16e (_se[t]) ///
    `", "kink": "' %24.16e (_b[tx]) `", "se_kink": "' %24.16e (_se[tx]) "}," _n

* ---- rd_interference, h = 0.5
replace w = max(0, 1 - abs(x) / 0.5)
qui regress y x t tx [aw = w] if w > 0, vce(robust)
file write `fh' `"  "interference_direct": {"n": `e(N)', "effect": "' %24.16e (_b[t]) `", "se": "' %24.16e (_se[t]) "}," _n
gen double wn = max(0, 1 - abs(xn) / 0.5)
gen double tn = xn >= 0
gen double tnx = tn * xn
qui regress y xn tn tnx [aw = wn] if wn > 0, vce(robust)
file write `fh' `"  "interference_spillover": {"n": `e(N)', "effect": "' %24.16e (_b[tn]) `", "se": "' %24.16e (_se[tn]) "}," _n

* ---- rd_multi_score, h = 0.5
gen double dmin = min(x, x2)
gen double wm = max(0, 1 - abs(dmin) / 0.5)
gen double tm = dmin >= 0
gen double tmx = tm * x
gen double tmx2 = tm * x2
qui regress y2 x x2 tm tmx tmx2 [aw = wm] if wm > 0, vce(robust)
file write `fh' `"  "multi_score_h05": {"n": `e(N)', "effect": "' %24.16e (_b[tm]) `", "se": "' %24.16e (_se[tm]) "}," _n

* ---- rd_distribution CDF jumps: triangular h = 0.5, Epanechnikov h = 0.4
gen double we = 0.75 * max(0, 1 - (x / 0.4)^2)
_pctile y, percentiles(10 25 50 75 90)
forvalues j = 1/5 {
    local q`j' = r(r`j')
}
foreach cfg in "h05 w" "epa we" {
    tokenize `cfg'
    file write `fh' `"  "dist_`1'": ["'
    forvalues j = 1/5 {
        cap drop ind
        gen double ind = y <= `q`j''
        qui regress ind x t tx [aw = `2'] if `2' > 0, vce(robust)
        if `j' > 1 file write `fh' ", "
        file write `fh' `"{"n": `e(N)', "jump": "' %24.16e (_b[t]) `", "se_jump": "' %24.16e (_se[t]) "}"
    }
    file write `fh' "]," _n
}
file write `fh' `"  "_meta": {"generated_by": "_generate_rd_closure_hc1_Stata.do", "data": "rd_closure.csv", "stata": "`c(stata_version)'", "edition": "`c(edition_real)'"}"' _n "}" _n
file close `fh'
