* estat pretrend and estat attgt after csdid 1.81 and csdid2 1.3
* (Stata 18 MP), for the command lines of csdid2_Stata_cases.csv on
* csdid2_panel.csv.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_csdid_estat_Stata.do
* pretrend: r(chi2), r(df), r(pchi2) and the return code, over all cells and
* over windows. csdid2 keeps the chi2 of an earlier call in a scalar and shows
* it again when a window holds no cell, so the scalars are dropped first.
* attgt: the cells of csdid2 inside two windows (csdid ignores window() there).
version 18
clear all
set type double
local dir "tests/reference_parity/_fixtures"
file open F using "`dir'/csdid_estat_Stata.csv", write replace
file write F "case,lo,hi,rc,chi2,df,p" _n
file open A using "`dir'/csdid_estat_attgt_Stata.csv", write replace
file write A "case,lo,hi,term,b,se" _n

program define onetest
    args name lo hi
    capture scalar drop _all
    capture return clear
    if "`lo'" == "" capture qui estat pretrend
    else capture qui estat pretrend, window(`lo' `hi')
    local rc = _rc
    file write F "`name',`lo',`hi',`rc'," %24.16e (r(chi2)) "," (r(df)) "," %24.16e (r(pchi2)) _n
end

program define onelist
    args name lo hi
    qui estat attgt, window(`lo' `hi')
    matrix b = r(b)
    matrix V = r(V)
    local terms : colfullnames b
    forvalues j = 1/`=colsof(b)' {
        local term : word `j' of `terms'
        file write A "`name',`lo',`hi',`term'," %24.16e (b[1, `j']) "," %24.16e (sqrt(V[`j', `j'])) _n
    }
end

file open C using "`dir'/csdid2_Stata_cases.csv", read
file read C line
file read C line
while r(eof) == 0 {
    gettoken name line : line, parse("|")
    gettoken bar line : line, parse("|")
    gettoken sample line : line, parse("|")
    gettoken bar command : line, parse("|")
    qui import delimited using "`dir'/csdid2_panel.csv", clear asdouble
    if "`sample'" == "unbal" qui keep if held == 1
    if "`sample'" == "nonever" qui drop if g == 0
    qui `command'
    onetest `name'
    foreach w in "-1 -1" "-2 -2" "-3 -2" "-4 -1" "-8 -5" "-3 2" "5 7" {
        onetest `name' `w'
    }
    if word("`command'", 1) == "csdid2" {
        onelist `name' -1 1
        onelist `name' -5 0
    }
    file read C line
}
file close C
file close F
file close A
