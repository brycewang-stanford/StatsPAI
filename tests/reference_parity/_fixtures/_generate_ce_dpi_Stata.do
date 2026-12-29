* Stata references for sp.lpbwselect_ce_dpi and for bwselect='ce-dpi' of
* sp.lprobust: lpbwselect and lprobust 1.0.0 (nprobust), run as black boxes.
*   cd tests/reference_parity/_fixtures && stata-mp -b do _generate_ce_dpi_Stata.do
* Writes ce_dpi_Stata.csv, ce_dpi_lprobust_Stata.csv and ce_dpi_did_had_Stata.csv. The option interior is
* left out: with ce-dpi it stops with Mata error 3001 in version 1.0.0.
version 18
clear all
set type double
import delimited using "ce_dpi_data.csv", clear asdouble varnames(1) bindquote(strict)
encode g, gen(gid)
encode gm, gen(gmid)
gen double ev = .
local i 0
foreach v in 0 .05 .7 1 2 {
    local ++i
    qui replace ev = `v' in `i'
}
tempname fh
file open `fh' using "ce_dpi_Stata.csv", write replace text
file write `fh' "case,eval,h,b,h_mse" _n
capture program drop cedpi
program define cedpi
    args fh case y x opts
    qui lpbwselect `y' `x', eval(ev) bwselect(ce-dpi) `opts'
    matrix A = e(bws)
    qui lpbwselect `y' `x', eval(ev) bwselect(mse-dpi) `opts'
    matrix M = e(bws)
    forvalues j = 1/5 {
        file write `fh' "`case'," %24.17g (A[`j',1]) "," %24.17g (A[`j',2]) "," ///
            %24.17g (A[`j',3]) "," %24.17g (M[`j',2]) _n
    }
end
foreach k in epa tri uni gau {
    foreach o in "1 0" "3 0" "2 1" "3 2" {
        tokenize `o'
        cedpi `fh' "`k' `1' `2' FALSE nn" y x "kernel(`k') p(`1') deriv(`2')"
    }
}
foreach v in hc0 hc1 hc2 hc3 {
    foreach p in 1 3 {
        cedpi `fh' "epa `p' 0 FALSE `v'" y x "p(`p') vce(`v')"
    }
}
foreach v in cr1 cr2 cr3 {
    foreach p in 1 3 {
        cedpi `fh' "epa `p' 0 FALSE `v'" y x "p(`p') vce(`v' gid)"
    }
}
cedpi `fh' nnmatch5 y x "vce(nn 5)"
cedpi `fh' bwregul0 y x "bwregul(0)"
cedpi `fh' bwcheck90 y x "bwcheck(90)"
cedpi `fh' ties y xt
* x between 0 and 0.01, where the tolerance of the line search is coarse.
gen double xs = x / 200
gen double evkeep = ev
qui replace ev = ev / 200
foreach k in epa tri uni gau {
    foreach o in "1 0" "3 0" "2 1" {
        tokenize `o'
        cedpi `fh' "small `k' `1' `2' FALSE nn" y xs "kernel(`k') p(`1') deriv(`2')"
    }
}
foreach v in hc1 hc2 hc3 {
    cedpi `fh' "small epa 1 0 FALSE `v'" y xs "vce(`v')"
}
cedpi `fh' "small epa 1 0 FALSE cr1" y xs "vce(cr1 gid)"
qui replace ev = evkeep
drop evkeep xs
* lpbwselect stops with Mata error 3301 when the outcome has missing values,
* whatever the selector, so the rows are dropped first.
foreach c in missing missing_cluster {
    preserve
    drop ev
    drop if missing(ym)
    if "`c'" == "missing_cluster" drop if missing(gmid)
    gen double ev = .
    local i 0
    foreach v in 0 .05 .7 1 2 {
        local ++i
        qui replace ev = `v' in `i'
    }
    if "`c'" == "missing" cedpi `fh' missing ym x
    else cedpi `fh' missing_cluster ym x "vce(cr1 gmid)"
    restore
}
file close `fh'

file open `fh' using "ce_dpi_lprobust_Stata.csv", write replace text
file write `fh' "case,eval,h,b,N,tau_us,tau_bc,se_us,se_rb" _n
foreach c in default triangular p2d1 {
    if "`c'" == "default" local opts ""
    if "`c'" == "triangular" local opts "kernel(tri)"
    if "`c'" == "p2d1" local opts "p(2) deriv(1)"
    qui lprobust y x, eval(ev) bwselect(ce-dpi) `opts'
    matrix R = e(Result)
    forvalues j = 1/5 {
        file write `fh' "`c'"
        forvalues m = 1/8 {
            file write `fh' "," %24.17g (R[`j',`m'])
        }
        file write `fh' _n
    }
}
file close `fh'

* did_had with doses divided by 50, and with 40 groups (kernel "few").
import delimited using "../../stata_parity/option_parity/data_87_did_had.csv", clear asdouble varnames(1)
gen double dose = d
qui replace d = d / 50
file open `fh' using "ce_dpi_did_had_Stata.csv", write replace text
file write `fh' "kernel,horizon,estimate,se,ci_lo,ci_hi,bw,n_in_bw" _n
foreach k in epa tri gau few {
    local kernel `k'
    if "`k'" == "few" {
        qui keep if g > 200 & g <= 240
        qui replace d = dose
        local kernel epa
    }
    did_had y g t d, effects(3) placebo(2) graph_off _no_updates bw_method(ce-dpi) kernel(`kernel')
    matrix H = e(estimates)
    local names : rownames H
    local j 0
    foreach r of local names {
        local ++j
        file write `fh' "`k',`r'," %24.17g (H[`j',1]) "," %24.17g (H[`j',2]) "," %24.17g (H[`j',3]) "," ///
            %24.17g (H[`j',4]) "," %24.17g (H[`j',6]) "," %24.17g (H[`j',7]) _n
    }
}
file close `fh'
