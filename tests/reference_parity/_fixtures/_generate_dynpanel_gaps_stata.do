* Dynamic panel GMM on a panel with absent unit-periods (rows that are not
* there), before and after -tsfill-. Stata 18; xtabond2 from SSC.
* Run in this directory: stata-mp -b do _generate_dynpanel_gaps_stata.do
version 18
tempname h
postfile `h' int filled str12 spec str12 term double(b se n) using dynpanel_gaps_tmp, replace
forvalues f = 0/1 {
    import delimited using dynpanel_gaps.csv, clear asdouble case(preserve)
    xtset id t
    if `f' tsfill
    local c1 "xtabond y x1, lags(1)"
    local c2 "xtabond y x1, lags(1) vce(robust)"
    local c3 "xtabond y x1, lags(1) twostep"
    local c4 "xtabond y x1, lags(1) noconstant"
    local c5 "xtdpdsys y x1, lags(1)"
    local c6 "xtabond2 y L.y x1, gmm(L.y) iv(x1) noleveleq"
    local c7 "xtabond2 y L.y x1, gmm(L.y) iv(x1) h(2)"
    local n1 "ab"
    local n2 "ab_robust"
    local n3 "ab_twostep"
    local n4 "ab_nocons"
    local n5 "sys"
    local n6 "ab2"
    local n7 "sys2"
    forvalues k = 1/7 {
        `c`k''
        matrix B = e(b)
        matrix V = e(V)
        local names : colnames B
        forvalues j = 1/`=colsof(B)' {
            local w : word `j' of `names'
            post `h' (`f') ("`n`k''") ("`w'") (B[1,`j']) (sqrt(V[`j',`j'])) (e(N))
        }
    }
}
postclose `h'
use dynpanel_gaps_tmp, clear
format b se %21.17g
export delimited using dynpanel_gaps_stata.csv, replace datafmt
erase dynpanel_gaps_tmp.dta
