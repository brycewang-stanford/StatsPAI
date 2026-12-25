* Reference numbers for tests/reference_parity/test_tebalance_match_parity.py:
* tebalance summarize after teffects nnmatch and psmatch. Stata 18 MP.
* The matching weights are built from the matched rows that teffects reports:
* one for a unit that is matched, plus 1/(number of its matches) for every use as
* a match (only the latter for the controls of the ATET).
* Run in this folder: stata-mp -b do _generate_tebalance_match_Stata.do
version 18
set processors 2
file open out using tebalance_match_Stata.csv, write replace text
file write out "case,row,col,value" _n
foreach case in psm_atet3 psm_ate2 nn_atet1 nn_ate4 {
    import delimited using matching_balance_data.csv, clear asdouble
    gen double dose_y = x1 + x2^2 + t + b
    local est = cond(strpos("`case'", "atet"), "atet", "ate")
    local k = substr("`case'", -1, 1)
    if substr("`case'", 1, 3) == "psm" ///
        teffects psmatch (dose_y) (t x1 x2 x3 b), `est' nneighbor(`k') generate(m)
    else teffects nnmatch (dose_y x1 x2 x3 b) (t), `est' nneighbor(`k') generate(m)
    tebalance summarize
    matrix T = r(table)
    forvalues i = 1/4 {
        forvalues j = 1/4 {
            file write out "`case',`i',`j'," %21.16g (T[`i',`j']) _n
        }
    }
    quietly ds m*
    local vars `r(varlist)'
    egen byte n_match = rownonmiss(`vars')
    if "`est'" == "atet" replace n_match = 0 if t == 0
    mata: M = st_data(., tokens("`vars'")); nm = st_data(., "n_match"); t = st_data(., "t")
    mata: w = nm :> 0
    mata: for (i = 1; i <= rows(M); i++) for (j = 1; j <= nm[i]; j++) w[M[i, j]] = w[M[i, j]] + 1/nm[i]
    mata: st_store(., st_addvar("double", "w"), w)
    forvalues i = 1/`=_N' {
        file write out "`case',`i',w," %21.16g (w[`i']) _n
    }
}
file close out
