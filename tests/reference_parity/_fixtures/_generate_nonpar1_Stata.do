* Stata 18 MP references for sp.lowess, sp.histogram and sp.lprobust (grid):
* lowess, twoway__histogram_gen and nprobust's lprobust on nonpar1_smooth.csv.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_nonpar1_Stata.do
* Writes nonpar1_Stata.csv, one number per line: family, case, name, row, value.
* nprobust comes from the authors' repository
*   net install nprobust, from(https://raw.githubusercontent.com/nppackages/nprobust/master/stata)
* into a private ado directory (never PLUS); it is run as a black box.
version 18.0
clear all
set more off
set type double
adopath ++ "~/.statspai-ado-pc-nonpar1"
tempname h
file open `h' using nonpar1_Stata.csv, write replace
file write `h' "family,case,name,row,value" _n

capture program drop putvar
program putvar
    args h family case v
    forvalues i = 1/`=_N' {
        if !missing(`v'[`i']) {
            file write `h' "`family',`case',`v',`=row[`i']'," %24.17g (`v'[`i']) _n
        }
    }
end
capture program drop putmat
program putmat
    args h family case name M
    local r = rowsof(`M')
    local c = colsof(`M')
    forvalues i = 1/`r' {
        forvalues j = 1/`c' {
            file write `h' "`family',`case',`name'_`j',`i'," %24.17g (`M'[`i',`j']) _n
        }
    }
end

import delimited using nonpar1_smooth.csv, clear case(preserve) asdouble
gen long row = _n - 1

* ---- lowess ---------------------------------------------------------------
* Rows tied in x get different smoothed values, by their position in the
* sorted data. sort x row fixes that position (the order of the rows), and
* lowess's own "sort x" is then a no-op.
lowess y x2, nograph gen(fit)
putvar `h' lowess default fit
drop fit
lowess y x2, nograph bwidth(0.3) gen(fit)
putvar `h' lowess bw03 fit
drop fit
lowess y x2, nograph mean gen(fit)
putvar `h' lowess mean fit
drop fit
lowess y x2, nograph noweight bwidth(0.4) gen(fit)
putvar `h' lowess noweight_bw04 fit
drop fit
lowess y x2, nograph mean noweight bwidth(0.1) gen(fit)
putvar `h' lowess mean_noweight_bw01 fit
drop fit
lowess b x2, nograph bwidth(0.5) logit gen(fit)
putvar `h' lowess logit_bw05 fit
drop fit
lowess b x2, nograph bwidth(0.5) adjust gen(fit)
putvar `h' lowess adjust_bw05 fit
drop fit
* bwidth(1) is silently replaced by the default 0.8 (the output equals
* -lowess y x2, adjust-); kept to record that.
lowess y x2, nograph bwidth(1) adjust gen(fit)
putvar `h' lowess adjust_bw1 fit
drop fit
lowess y x2, nograph bwidth(0.99) gen(fit)
putvar `h' lowess bw099 fit
drop fit
sort x row
lowess y x, nograph bwidth(0.3) gen(fit)
putvar `h' lowess ties_bw03 fit
drop fit
lowess y x, nograph mean bwidth(0.2) gen(fit)
putvar `h' lowess ties_mean_bw02 fit
drop fit
sort row

* ---- histogram ------------------------------------------------------------
* twoway__histogram_gen is the engine of -histogram-: heights and bin
* midpoints, one row per bin with at least one observation. With start()
* it adds a row with a missing height at the start value, not a bin: left out.
local hc1 "g, density"
local hc2 "g, frequency"
local hc3 "y, density"
local hc4 "x, density"
local hc5 "g, density bin(12)"
local hc6 "g, frequency bin(12)"
local hc7 "g, density width(3.5) start(0)"
local hc8 "x, frequency width(2.5) start(0)"
local hc9 "y in 1/100, density"
local hc10 "x2, frequency bin(7)"
forvalues s = 1/10 {
    capture drop hh hm
    twoway__histogram_gen `hc`s'' gen(hh hm)
    file write `h' "histogram,c`s',n,0," %24.17g (r(N)) _n
    file write `h' "histogram,c`s',bin,0," %24.17g (r(bin)) _n
    file write `h' "histogram,c`s',width,0," %24.17g (r(width)) _n
    file write `h' "histogram,c`s',start,0," %24.17g (r(start)) _n
    forvalues i = 1/`=_N' {
        if !missing(hh[`i']) {
            file write `h' "histogram,c`s',height,`i'," %24.17g (hh[`i']) _n
            file write `h' "histogram,c`s',mid,`i'," %24.17g (hm[`i']) _n
        }
    }
}

* ---- lprobust on a grid ---------------------------------------------------
local lc1 "eval(c) covgrid"
local lc2 "eval(c) covgrid bwselect(mse-dpi)"
local lc3 "eval(c) covgrid bwselect(mse-rot)"
local lc4 "eval(c) covgrid bwselect(imse-rot)"
local lc5 "eval(c) covgrid bwselect(ce-rot)"
local lc6 "eval(c) covgrid h(1.2)"
local lc7 "eval(c) covgrid h(1.2) b(1.9)"
local lc8 "eval(c) covgrid h(1.2) rho(0.6)"
local lc9 "eval(c) covgrid h(1.5) p(2) deriv(1)"
local lc10 "eval(c) covgrid kernel(tri)"
local lc11 "eval(c) covgrid kernel(uni) h(1.1)"
local lc12 "eval(c) covgrid h(1.2) vce(nn 5)"
local lc13 "eval(c) covgrid h(1.2) level(90)"
local lc14 "neval(7) covgrid"
local lc15 "eval(c) covgrid bwselect(mse-dpi) bwcheck(150)"
forvalues s = 1/15 {
    capture noisily lprobust y x2, `lc`s''
    if _rc {
        file write `h' "lprobust,c`s',rc,0," %24.17g (_rc) _n
        continue
    }
    matrix R = e(Result)
    putmat `h' lprobust c`s' result R
    matrix C = e(cov_us)
    putmat `h' lprobust c`s' cov_us C
    matrix C = e(cov_rb)
    putmat `h' lprobust c`s' cov_rb C
}
file close `h'

* versions
file open `h' using nonpar1_Stata_versions.txt, write replace
file write `h' "Stata `c(stata_version)' `c(edition_real)' (born `c(born_date)'); nprobust lprobust.ado 1.0.0 2026-05-17" _n
file close `h'
which lprobust
