* Nested synthetic control on four simulated panels, Stata `synth` (SSC),
* with the search repeated from three starting points (allopt).
* Run from the repository root; writes _fixtures/synth_nested_v_Stata.csv.
version 16
set more off
tempname h
postfile `h' panel rmspe unit weight using synth_nested_v_tmp, replace double
foreach k in 0 2 6 10 {
    import delimited using "tests/reference_parity/_fixtures/synth_nested_v.csv", clear asdouble
    keep if panel == `k'
    drop panel
    tsset unit time
    quietly synth y x1 x2 x3 x4 x5 x6, trunit(1) trperiod(15) nested allopt
    matrix W = e(W_weights)
    local r = el(e(RMSPE), 1, 1)
    forvalues i = 1/`=rowsof(W)' {
        post `h' (`k') (`r') (W[`i', 1]) (W[`i', 2])
    }
}
postclose `h'
use synth_nested_v_tmp, clear
format rmspe weight %21.17g
export delimited using "tests/reference_parity/_fixtures/synth_nested_v_Stata.csv", replace datafmt
erase synth_nested_v_tmp.dta
