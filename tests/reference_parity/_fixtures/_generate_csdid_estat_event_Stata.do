* estat event, window() after csdid 1.81 and csdid2 1.3 (Stata 18 MP), for the
* command lines of csdid2_Stata_cases.csv on csdid2_panel.csv.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_csdid_estat_event_Stata.do
* The terms are written as Stata labels them. After csdid, long2 the labels are
* one period away from window(), which is what the fixture is there to show.
version 18
clear all
set type double
local dir "tests/reference_parity/_fixtures"
file open A using "`dir'/csdid_estat_event_Stata.csv", write replace
file write A "case,lo,hi,term,b,se" _n

program define onelist
    args name lo hi
    qui estat event, window(`lo' `hi')
    matrix b = r(b)
    matrix V = r(V)
    local terms : colnames b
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
    onelist `name' -3 2
    onelist `name' -2 1
    file read C line
}
file close C
file close A
