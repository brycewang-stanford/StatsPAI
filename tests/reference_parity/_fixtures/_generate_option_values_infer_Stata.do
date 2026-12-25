* Stata 18 references of test_option_values_infer_R_parity.py for options that
* R has no counterpart of. Data: option_values_infer.csv.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_option_values_infer_Stata.do
version 18
clear all
set more off
import delimited using option_values_infer.csv, clear asdouble
tempname fh
file open `fh' using option_values_infer_Stata.csv, write replace
file write `fh' "key,b,se" _n

* sp.tebalance(reference=): teffects ipw, control() and tebalance summarize
gen byte a3 = 1 + (z1 > -0.4) + (z1 > 0.5)
gen byte b2 = z2 > 0
forvalues r = 1/3 {
    teffects ipw (y) (a3 x1 x2), control(`r') tolerance(1e-12)
    tebalance summarize
    matrix T = r(table)
    local rn : rownames T
    local re : roweq T
    forvalues i = 1/`=rowsof(T)' {
        file write `fh' "te_a3_`r'_`: word `i' of `re''_`: word `i' of `rn''_sd," %23.16e (T[`i',1]) "," %23.16e (T[`i',2]) _n
        file write `fh' "te_a3_`r'_`: word `i' of `re''_`: word `i' of `rn''_vr," %23.16e (T[`i',3]) "," %23.16e (T[`i',4]) _n
    }
}
forvalues r = 0/1 {
    teffects ipw (y) (b2 x1 x2), control(`r') tolerance(1e-12)
    tebalance summarize
    matrix T = r(table)
    foreach x in 1 2 {
        file write `fh' "te_b2_`r'_x`x'_sd," %23.16e (T[`x',1]) "," %23.16e (T[`x',2]) _n
        file write `fh' "te_b2_`r'_x`x'_vr," %23.16e (T[`x',3]) "," %23.16e (T[`x',4]) _n
    }
}

* sp.power_onecorrelation(alternative="less"), sp.power_rct(sigma=)
foreach n in 30 85 {
    power onecorrelation 0.4 0.1, n(`n') onesided
    file write `fh' "corr_less_`n'," %23.16e (r(power)) ",." _n
}
power onecorrelation 0.4 0.1, power(0.85) onesided
file write `fh' "corr_less_N," %23.16e (r(N)) ",." _n
foreach s in 0.5 3 {
    power twomeans 0 1.1, n(80) sd(`s') knownsds
    file write `fh' "rct_`=string(`s')'," %23.16e (r(power)) ",." _n
    power twomeans 0 1.1, n1(30) n2(50) sd(`s') knownsds
    file write `fh' "rct_unequal_`=string(`s')'," %23.16e (r(power)) ",." _n
}
file close `fh'
