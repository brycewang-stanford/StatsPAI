* Stata did_multiplegt_dyn on panels with holes, as a black box. Reference for
* sp.did_multiplegt_dyn(parity="stata"). Run from tests/reference_parity/_fixtures:
*   stata-mp -q -b do _generate_dcdh_holes_Stata.do
version 18
set processors 2
tempname H
file open `H' using dcdh_holes_Stata.csv, write replace
file write `H' "panel,name,b,se,n_switchers" _n
forvalues s = 1/3 {
    import delimited using dcdh_holes.csv, clear asdouble
    keep if panel == `s'
    qui did_multiplegt_dyn y g t d, effects(2) placebo(2) graph_off
    matrix b = e(b)
    matrix V = e(V)
    local names : colnames b
    local k = 1
    foreach n of local names {
        local ns = .
        if substr("`n'", 1, 7) == "Effect_" local ns = e(N_switchers_effect_`=substr("`n'", 8, .)')
        file write `H' "`s',`n'," %21.16g (b[1,`k']) "," ///
            %21.16g (sqrt(V[`k',`k'])) "," (`ns') _n
        local ++k
    }
}
file close `H'
