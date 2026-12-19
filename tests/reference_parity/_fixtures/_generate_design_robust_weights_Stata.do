* =====================================================================
*  Implicit weights of the two-way fixed-effects event study, for
*  sp.design_robust_event_study(...).model_info["weights"].
*
*  eventstudyweights (SSC, Liyang Sun) regresses the indicator of each
*  (cohort, relative time) cell on the event-time dummies of the
*  specification and the fixed effects. The coefficient on dummy k is the
*  weight that beta_k puts on the effect of that cell (Sun and Abraham
*  2021). The command is run as a black box.
*
*  Data: design_robust_es_data.csv and the three samples of
*  _generate_design_robust_es_R.R (balanced, rows removed at random, six
*  consecutive periods per unit), with one unreported dummy for relative
*  times above the last lag.
*
*  Run from this directory:
*     stata-mp -b do _generate_design_robust_weights_Stata.do
*  eventstudyweights and hdfe come from a private ado directory:
*     sysdir set PLUS "~/.statspai-ado-r2-didrd"
*     ssc install eventstudyweights
*     ssc install hdfe
*
*  Environment: Stata 18 MP, eventstudyweights 0.2 (29jul2021).
* =====================================================================
version 18
clear all
set more off
set type double
sysdir set PLUS "~/.statspai-ado-r2-didrd"

tempname out
file open `out' using "design_robust_weights_Stata.json", write replace
file write `out' "{" _n `" "_meta": {"Stata": "`c(stata_version)'", "command": "eventstudyweights 0.2 (29jul2021)"},"' _n ///
    `" "cases": {"' _n

local first 1
foreach spec in "balanced 4 4" "balanced 2 2" "unbalanced 3 3" "rotating 2 2" {
    tokenize `spec'
    local sample `1'
    local leads `2'
    local lags `3'
    import delimited using "design_robust_es_data.csv", clear asdouble
    if "`sample'" == "unbalanced" keep if keep == 1
    if "`sample'" == "rotating" {
        gen start = mod(id * 7, 5) + 1
        keep if t >= start & t < start + 6
    }
    gen cohort = g if g > 0
    gen rel = t - cohort
    local dummies
    local names
    forvalues k = -`leads'/`lags' {
        if `k' != -1 {
            local s = cond(`k' < 0, "m" + string(-`k'), "p" + string(`k'))
            gen byte e_`s' = rel == `k'
            local dummies `dummies' e_`s'
            local names `names' `k'
        }
    }
    gen byte e_bin = rel > `lags' & !missing(rel)
    quietly eventstudyweights `dummies' e_bin, absorb(i.id i.t) ///
        cohort(cohort) rel_time(rel)
    matrix W = e(weights)
    if !`first' file write `out' "," _n
    local first 0
    file write `out' `"  "`sample'_`leads'_`lags'": {"sample": "`sample'", "leads": `leads', "lags": `lags', "n": "' %9.0f (_N) `", "rows": ["' _n
    * columns of W: cohort, rel_time, then one per dummy in the order given
    local R = rowsof(W)
    local C = colsof(W)
    local K : word count `names'
    forvalues i = 1/`R' {
        file write `out' "    [" %9.0f (W[`i', 1]) ", " %9.0f (W[`i', 2])
        forvalues j = 3/`=`K' + 2' {
            file write `out' ", " %24.16e (W[`i', `j'])
        }
        file write `out' "]" (cond(`i' < `R', ",", "")) _n
    }
    local clist : subinstr local names " " ", ", all
    file write `out' `"   ], "coefficients": [`clist'], "n_columns": `C'}"'
}
file write `out' _n " }" _n "}" _n
file close `out'
