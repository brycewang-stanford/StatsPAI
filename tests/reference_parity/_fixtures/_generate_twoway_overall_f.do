* e(F) of regress with two-way clusters on twoway_negative_variance.csv: the
* Wald test of all slopes on the two-way covariance, missing where that has
* not full rank or where there are more slopes than G - 1.
* Stata 18. Run in this directory: stata-mp -b do _generate_twoway_overall_f.do
version 18
set type double
tempname h
postfile `h' str1 case int model double(F p) using twoway_overall_f_tmp, replace
foreach case in a b c {
    import delimited using twoway_negative_variance.csv, clear asdouble
    keep if case == "`case'"
    gen x2 = x * b
    gen z2 = z * b
    gen x3 = x^2
    gen w = 1 + x^2
    local m1 "x, nocons"
    local m2 "x,"
    local m3 "x b,"
    local m4 "x b, nocons"
    local m5 "x b z x2,"
    local m6 "x b z x2 z2,"
    local m7 "x b z x2 z2 x3,"
    local m8 "x b [aw=w],"
    forvalues j = 1/8 {
        regress y `m`j'' vce(cluster g t)
        post `h' ("`case'") (`j') (e(F)) (Ftail(e(df_m), e(df_r), e(F)))
    }
}
postclose `h'
use twoway_overall_f_tmp, clear
format F p %24.17g
export delimited using twoway_overall_f_Stata.csv, replace datafmt
erase twoway_overall_f_tmp.dta
