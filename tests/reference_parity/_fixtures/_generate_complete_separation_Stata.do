* Which designs Stata 18 refuses with r(2000), "predicts data perfectly".
* Input: complete_separation.csv (40 rows). Output: complete_separation_Stata.csv
* with the return code, the sentence Stata prints, e(N) and e(ll).
* Run in this folder: stata-mp -b do _generate_complete_separation_Stata.do
version 18
clear all
set more off
set linesize 200
import delimited "complete_separation.csv", asdouble
tempname out in
tempfile one
file open `out' using "complete_separation_Stata.csv", write replace
file write `out' "model;spec;asis;weight;rc;sentence;N;ll" _n
foreach model in logit probit cloglog {
    foreach job in "y x" "y z x" "yr x z" "y d z" "y3 three z" "y3 i.three z" "y c.x#c.x z" ///
        "y xq z" "yl u v" "yw x z" "yw x z|w" "y x z|asis" {
        gettoken spec opt : job, parse("|")
        local opt = subinstr("`opt'", "|", "", 1)
        local wt = cond("`opt'" == "w", "[iweight=w]", "")
        local asis = cond("`opt'" == "asis", ", asis", "")
        capture log close one
        quietly log using "`one'", text replace name(one)
        capture noisily `model' `spec' `wt' `asis'
        local rc = _rc
        quietly log close one
        local N = cond(`rc', ., e(N))
        local ll : display %21.15g cond(`rc', ., e(ll))
        local said
        file open `in' using "`one'", read
        file read `in' line
        while r(eof) == 0 {
            local line = strtrim(`"`line'"')
            if strpos(`"`line'"', "outcome = ") == 1 & strpos(`"`line'"', "predicts data perfectly") local said `"`line'"'
            file read `in' line
        }
        file close `in'
        file write `out' `"`model';`spec';`=("`opt'"=="asis")';`=("`opt'"=="w")';`rc';`said';`N';`=strtrim("`ll'")'"' _n
    }
}
file close `out'
