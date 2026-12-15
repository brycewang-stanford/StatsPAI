* Random-effects ML with the error variance depending on covariates:
*   y_it = x_it'b + u_i + e_it, u ~ N(0, s_u^2), ln sd(e_it) = g0 + z'g
* Reference for sp.mixed(residual_covariates=) in
* tests/reference_parity/test_mixed_residuals_parity.py: Stata's -ml- (method
* d0, our own evaluator, closed-form group likelihood) and, with the variance
* equation constant only, -xtreg, mle-.
* Reads mixed_residuals_data.csv, writes mixed_hetero_Stata.json.
* Run from this directory (Stata 18): stata-mp -b do _generate_mixed_hetero_stata.do
version 18
clear all
set more off
set processors 2
set type double
import delimited using "mixed_residuals_data.csv", clear asdouble
sort id t

capture program drop rehet_d0
program define rehet_d0
    args todo b lnf
    tempvar xb lns w r Sw Swr Sll last
    tempname lnsu t2
    mleval `xb' = `b', eq(1)
    mleval `lns' = `b', eq(2)
    mleval `lnsu' = `b', eq(3) scalar
    scalar `t2' = exp(2*`lnsu')
    quietly {
        gen double `w' = exp(-2*`lns') if $ML_samp
        gen double `r' = $ML_y1 - `xb' if $ML_samp
        by id: gen double `Sw' = sum(`w') if $ML_samp
        by id: gen double `Swr' = sum(`w'*`r') if $ML_samp
        by id: gen double `Sll' = sum(-0.5*ln(2*_pi) - `lns' - 0.5*`w'*`r'^2) if $ML_samp
        by id: gen byte `last' = _n == _N if $ML_samp
    }
    mlsum `lnf' = `Sll' - 0.5*ln(1 + `t2'*`Sw') ///
        + 0.5*`t2'*`Swr'^2/(1 + `t2'*`Sw') if `last'
end

tempname fh
file open `fh' using "mixed_hetero_Stata.json", write replace text
global FH `fh'
file write $FH "{"  _n `""_stata_version": "`c(stata_version)'""'
capture program drop dump
program define dump
    syntax , spec(string)
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = colsof(`b')
    file write $FH "," _n `""`spec'": {"ll": "' %23.16e (e(ll)) `", "cmd": "`e(cmd)'""'
    foreach w in b se {
        file write $FH `", "`w'": {"'
        forvalues j = 1/`k' {
            local nm : word `j' of `names'
            local sep = cond(`j' < `k', ", ", "")
            if "`w'" == "b"  file write $FH `""`nm'": "' %23.16e (`b'[1,`j']) "`sep'"
            if "`w'" == "se" file write $FH `""`nm'": "' %23.16e (sqrt(`V'[`j',`j'])) "`sep'"
        }
        file write $FH "}"
    }
    file write $FH "}"
end

xtreg yhet x t, i(id) mle tolerance(1e-12) ltolerance(1e-14)
dump, spec(xtreg_mle)
matrix b0 = (_b[yhet:x], _b[yhet:t], _b[yhet:_cons], 0, 0, ln(e(sigma_e)), ln(e(sigma_u)))
ml model d0 rehet_d0 (xb: yhet = x t) (lnsd: = z g) /lnsu
ml init b0, copy
ml maximize, tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-14)
dump, spec(het)
matrix b1 = (_b[xb:x], _b[xb:t], _b[xb:_cons], ln(0.6), ln(0.6))
ml model d0 rehet_d0 (xb: yhet = x t) (lnsd: ) /lnsu
ml init b1, copy
ml maximize, tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-14)
dump, spec(const)
file write $FH _n "}" _n
file close $FH
