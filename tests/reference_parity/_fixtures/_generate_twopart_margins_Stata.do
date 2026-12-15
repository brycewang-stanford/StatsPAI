* Reference values for tests/reference_parity/test_twopart_margins_parity.py
* margins after zip / zinb; a hurdle written as one likelihood in mlexp.
* Stata 18. Run from this folder: do _generate_twopart_margins_Stata.do
* Reads the ldv_margins_*.csv files of _generate_ldv_margins_data.py and
* writes twopart_margins_Stata.csv ("|"-separated: tag|...|estimate|standard error).
version 18
clear all
set more off
file open out using "twopart_margins_Stata.csv", write text replace
set linesize 250
set type double
import delimited using ldv_margins_counts.csv, asdouble clear
foreach m in zip zinb {
    `m' y x i.f i.g, inflate(z x i.f) nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    foreach p in "n" "ir" "xb" "pr" "pr(0)" "pr(2)" "pr(1,3)" "pr(4,.)" {
        quietly margins, predict(`p')
        matrix b = r(b)
        matrix V = r(V)
        file write out "R|`m'|`p'|pred||" %20.15g (b[1,1]) "|" %20.15g (sqrt(V[1,1])) _n
        quietly margins, predict(`p') dydx(x z f)
        matrix b = r(b)
        matrix V = r(V)
        local names : colnames b
        forvalues j = 1/`=colsof(b)' {
            file write out "R|`m'|`p'|dydx|`: word `j' of `names''|" %20.15g (b[1,`j']) "|" %20.15g (sqrt(V[`j',`j'])) _n
        }
    }
}
set linesize 250
set type double
import delimited using ldv_margins_counts.csv, asdouble clear
generate double g2 = g==2
generate double g3 = g==3
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
local mu "exp({c:})"
* Poisson: from(separate fits)
mlexp (cond(y==0, ln(invlogit(-{z: z x f _cons})), ln(invlogit({z:})) + y*{c: x f g2 g3 _cons} - exp({c:}) - lngamma(y+1) - ln(1-exp(-exp({c:}))))), `opt'
estimates store hp
local ap "(1-exp(-exp(xb(c))))"
local E1 "invlogit(xb(z))*exp(xb(c))/`ap'"
local E2 "exp(xb(c))/`ap'"
local E3 "1-invlogit(xb(z))"
local E4 "invlogit(xb(z))*exp(2*xb(c)-exp(xb(c)))/2/`ap'"
local i 0
foreach p in "n" "cm" "pr(0)" "pr(2)" {
    local ++i
    quietly margins, expression(`E`i'')
    matrix b = r(b)
    matrix V = r(V)
    file write out "R|hurdle_p|`p'|pred||" %20.15g (b[1,1]) "|" %20.15g (sqrt(V[1,1])) _n
    quietly margins, expression(`E`i'') dydx(x z)
    matrix b = r(b)
    matrix V = r(V)
    local names : colnames b
    forvalues j = 1/`=colsof(b)' {
        file write out "R|hurdle_p|`p'|dydx|`: word `j' of `names''|" %20.15g (b[1,`j']) "|" %20.15g (sqrt(V[`j',`j'])) _n
    }
}
local m "exp(-{lna})"
local f0 "(-`m'*ln(1+exp({c:}+{lna})))"
mlexp (cond(y==0, ln(invlogit(-{z: z x f _cons})), ln(invlogit({z:})) + lngamma(y+`m') - lngamma(y+1) - lngamma(`m') - (y+`m')*ln(1+exp({c: x f g2 g3 _cons}+{lna})) + y*({c:}+{lna}) - ln(1-exp(`f0')))), `opt'
matrix list e(b), format(%20.15g)
local m "exp(-_b[/lna])"
local f0 "exp(-`m'*ln(1+exp(xb(c)+_b[/lna])))"
local E1 "invlogit(xb(z))*exp(xb(c))/(1-`f0')"
local E2 "exp(xb(c))/(1-`f0')"
local E3 "1-invlogit(xb(z))"
local E4 "invlogit(xb(z))*exp(lngamma(2+`m')-lngamma(3)-lngamma(`m')-(2+`m')*ln(1+exp(xb(c)+_b[/lna]))+2*(xb(c)+_b[/lna]))/(1-`f0')"
local i 0
foreach p in "n" "cm" "pr(0)" "pr(2)" {
    local ++i
    quietly margins, expression(`E`i'')
    matrix b = r(b)
    matrix V = r(V)
    file write out "R|hurdle_nb|`p'|pred||" %20.15g (b[1,1]) "|" %20.15g (sqrt(V[1,1])) _n
    quietly margins, expression(`E`i'') dydx(x z)
    matrix b = r(b)
    matrix V = r(V)
    local names : colnames b
    forvalues j = 1/`=colsof(b)' {
        file write out "R|hurdle_nb|`p'|dydx|`: word `j' of `names''|" %20.15g (b[1,`j']) "|" %20.15g (sqrt(V[`j',`j'])) _n
    }
}
file close out
