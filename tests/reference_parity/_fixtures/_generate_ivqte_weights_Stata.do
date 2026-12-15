* Data and reference numbers for tests/reference_parity/test_ivqte_parity.py.
* Stata 18 MP, ivqte 2.1.15 (Stata Journal 10-3).
* Run in this folder: stata-mp -b do _generate_ivqte_weights_Stata.do
version 18
set processors 2
set seed 3
clear
set obs 800
gen x = round(rnormal(), .0001)
gen b = runiform() < .5
gen z = runiform() < invlogit(.8*x + .3*b)
gen u = rnormal()
gen d = (-.4 + 1.4*z + .4*x + .8*u > rnormal())
gen y = round(1 + .5*x + .3*b + d*(1 + .4*x) + (1 + .4*d)*u + .3*rnormal(), .0001)
gen dd = runiform() < invlogit(2.5*x + .5*b)
export delimited y d dd z x b using ivqte_weights.csv, replace
import delimited using ivqte_weights.csv, clear asdouble

file open out using ivqte_weights_Stata.csv, write replace text
file write out "spec,tau,term,value,se" _n
foreach t in 0 .001 .05 .1 {
    ivqte y (dd), quantiles(.1 .25 .5 .75 .9) continuous(x) dummy(b) trim(`t') ///
        generate_w(w, replace)
    local i = 0
    foreach q in .1 .25 .5 .75 .9 {
        local ++i
        file write out "firpo`t',`q',dd," %21.15g (_b[Quantile_`i']) "," _n
    }
    forvalues a = 0/1 {
        summarize w if dd == `a', meanonly
        file write out "firpo`t',,sum`a'," %21.15g (r(sum)) "," _n
    }
}
foreach q in .25 .5 .75 {
    foreach t in .001 .25 {
        ivqte y (d = z), aai quantiles(`q') continuous(x) dummy(b) variance trim(`t')
        foreach v in d x b _cons {
            file write out "aai`t',`q',`v'," %21.15g (_b[`v']) "," ///
                %21.15g (_se[`v']) _n
        }
        file write out "aai`t',`q',compliers," %21.15g (e(compliers)) "," _n
    }
}
file close out
which ivqte
