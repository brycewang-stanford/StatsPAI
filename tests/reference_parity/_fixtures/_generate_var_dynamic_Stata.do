* In-sample dynamic forecasts (fcast compute, dynamic()) and prediction
* standard errors (predict, stdp) after var and vec.
* Run in this folder: stata-mp -b do _generate_var_dynamic_Stata.do
version 18
set processors 2
clear all
set seed 7714
set obs 126
gen t = _n
tsset t
gen double w = rnormal()
gen double s1 = sum(rnormal())
gen double s2 = sum(0.6*rnormal())
gen double a = .4*rnormal()
replace a = .6*a[_n-1] + .8*rnormal() in 2/l
gen double b = .5*rnormal()
replace b = .4*b[_n-1] + .3*a[_n-1] + .2*w + .7*rnormal() in 2/l
gen double p = s1 + .5*rnormal() + 2
gen double q = .5*s1 + s2 + .4*a
gen double r = s1 - .5*s2 + .6*rnormal()
format w a b p q r %21.17g
export delimited t w a b p q r using var_dynamic_data.csv, replace datafmt
* the estimation sample is t <= 120; rows after it hold the values of w
tempname fh
file open `fh' using var_dynamic_Stata.csv, write replace text
file write `fh' "model,stat,variable,t,value" _n
program define put
    args fh model stat var expr from to
    forvalues i = `from'/`to' {
        file write `fh' "`model',`stat',`var',`i'," %21.17g (`expr'[`i']) _n
    }
end
var a b if t <= 120, lags(1/2)
foreach v in a b {
    predict double s_`v', stdp equation(`v')
    put `fh' var stdp `v' s_`v' 3 12
}
fcast compute f_, step(10) dynamic(96)
foreach v in a b {
    put `fh' var fc `v' f_`v' 96 105
}
* inside the sample Stata gives no standard errors; those past it are the same
* function of the horizon
fcast compute g_, step(5)
foreach v in a b {
    put `fh' var fcend `v' g_`v' 121 125
    put `fh' var se `v' g_`v'_se 121 125
}
drop g_*
drop f_* s_*
var a b if t <= 120, lags(1/2) exog(w)
foreach v in a b {
    predict double s_`v', stdp equation(`v')
    put `fh' varx stdp `v' s_`v' 3 12
}
fcast compute f_, step(8) dynamic(116) nose
foreach v in a b {
    put `fh' varx fc `v' f_`v' 116 123
}
drop f_* s_*
foreach trend in constant rtrend rconstant {
    vec p q r if t <= 120, lags(3) rank(1) trend(`trend')
    foreach v in p q r {
        predict double s_`v', stdp equation(D_`v')
        put `fh' vec_`trend' stdp `v' s_`v' 4 12
        predict double l_`v', levels equation(D_`v')
        put `fh' vec_`trend' levels `v' l_`v' 4 8
    }
    predict double ce, ce equation(_ce1)
    put `fh' vec_`trend' ce _ce1 ce 4 12
    fcast compute f_, step(10) dynamic(100)
    foreach v in p q r {
        put `fh' vec_`trend' fc `v' f_`v' 100 109
    }
    fcast compute g_, step(5)
    foreach v in p q r {
        put `fh' vec_`trend' fcend `v' g_`v' 121 125
        put `fh' vec_`trend' se `v' g_`v'_se 121 125
    }
    drop g_*
    drop f_* s_* l_* ce
}
file close `fh'
