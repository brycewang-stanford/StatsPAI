* sp.rdit against Stata 18: local polynomial in time with kernel weights,
* Newey-West errors (`newey`) and week-clustered errors (`regress`).
* `newey` carries the factor n / (n - k); StatsPAI and R's
* sandwich::NeweyWest(adjust = FALSE) do not, so the test divides it out.
*   python tests/reference_parity/_fixtures/_generate_rd_closure_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rdit_closure_Stata.do
version 18
clear all
set type double
import delimited using "tests/reference_parity/_fixtures/rd_closure_time.csv", clear asdouble
gen double x = t - 200.5
gen double D = x >= 0
gen double Dx = D * x
gen double x2 = x^2
gen double Dx2 = D * x2
gen long g = floor((t - 1) / 7)
gen long tid = t
tsset tid
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/rdit_closure_Stata.json", write replace
file write `fh' "{" _n
local first = 1
foreach spec in "tri_p1 120 1 tri 0" "uni_p1 120 1 uni 0" "tri_p2 150 2 tri 0" "tri_donut 120 1 tri 3" {
    tokenize `spec'
    local key `1'
    local h `2'
    local p `3'
    local kern `4'
    local donut `5'
    cap drop w
    if "`kern'" == "tri" gen double w = max(0, 1 - abs(x) / `h')
    else gen double w = 0.5
    local rhs x D Dx
    if `p' == 2 local rhs x x2 D Dx Dx2
    local cond abs(x) <= `h' & abs(x) > `donut' & w > 0
    qui count if `cond'
    local n = r(N)
    local lag = max(1, floor(4 * (`n' / 100)^(2 / 9)))
    qui newey y `rhs' [aw = w] if `cond', lag(`lag') force
    local tau = _b[D]
    local se_nw = _se[D]
    local k = e(df_m) + 1
    qui regress y `rhs' [aw = w] if `cond', vce(cluster g)
    local se_cl = _se[D]
    local ng = e(N_clust)
    if !`first' file write `fh' "," _n
    local first = 0
    file write `fh' `"  "`key'": {"h": `h', "p": `p', "donut": `donut', "n": `n', "lag": `lag', "k": `k', "n_clusters": `ng', "' ///
        `""tau": "' %24.16e (`tau') `", "se_newey": "' %24.16e (`se_nw') `", "se_cluster": "' %24.16e (`se_cl') "}"
}
file write `fh' "," _n `"  "_meta": {"generated_by": "_generate_rdit_closure_Stata.do", "data": "rd_closure_time.csv", "stata": "`c(stata_version)'", "edition": "`c(edition_real)'"}"' _n "}" _n
file close `fh'
