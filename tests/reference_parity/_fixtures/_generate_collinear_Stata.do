* Collinear regressors in xtregar, xtpcse, xtpoisson, xtrc, xtmg, xtdcce2 and
* spivregress: which column each command omits, and what it reports.
* Run from the repository root, after _generate_collinear_data.py:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_collinear_Stata.do
* Writes tests/reference_parity/_fixtures/collinear_Stata.csv, one row per
* coefficient. An omitted column has b = se = 0. xtmg (1.0.1) and xtdcce2
* (4.7) come from SSC, see _generate_panel_het_Stata.do.
version 18
clear all
set type double
adopath ++ "~/.statspai-ado-pc-panel"
local F "tests/reference_parity/_fixtures"

tempfile out
tempname H
postfile `H' str8 sample str100 call str24 term double(b se N rank df_r df_m chi2 chi2_c df_c rho) using `out'

capture program drop rec
program define rec
    args H sample
    gettoken H 0 : 0
    gettoken sample call : 0
    local call = strtrim(`"`call'"')
    ereturn clear
    quietly `call'
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colnames `b'
    local k = colsof(`b')
    local rk = .
    capture local rk = e(rank)
    forvalues j = 1/`k' {
        local a : word `j' of `names'
        local a = subinstr("`a'", "o.", "", 1)
        post `H' ("`sample'") (`"`call'"') ("`a'") (`b'[1,`j']) (sqrt(`V'[`j',`j'])) ///
            (e(N)) (e(rank)) (e(df_r)) (e(df_m)) (e(chi2)) (e(chi2_c)) (e(df_chi2c)) (e(rho_ar))
    }
end

import delimited using "`F'/collinear_panel.csv", clear asdouble
* xtregar demeans a byte variable in single precision (its results for g1-g3
* move in the seventh digit), so every column is made double first
recast double _all
xtset id t
* the default tolerances leave the seventh digit open
local tight "tolerance(1e-10) ltolerance(1e-14) nrtolerance(1e-14)"
foreach s in all unb {
    if "`s'" == "unb" keep if unb
    foreach v in "x1 x2" "x1 dd x2" "dd x1 x2" "x1 x2 s" "x1 g1 g2 g3" "x1 z x2 dd c" {
        rec `H' `s' xtregar y `v', re
        rec `H' `s' xtregar y `v', fe
        rec `H' `s' xtpoisson cnt `v', re `tight'
        rec `H' `s' xtrc y `v'
    }
    foreach v in "x1 w x2" "w x1 x2" "x1 w5 x2" "w5 x1 x2" {
        rec `H' `s' xtregar y `v', fe
        rec `H' `s' xtrc y `v'
    }
    foreach v in "x1 x2" "x1 dd x2" {
        rec `H' `s' xtregar y `v', re rhotype(theil)
        rec `H' `s' xtregar y `v', fe rhotype(nagar)
        rec `H' `s' xtpoisson cnt `v', re exposure(expo) `tight'
    }
    rec `H' `s' xtregar y x1 first x2, fe rhof(0)
    * nothing varies within panels, so rho comes from the demeaned y alone
    rec `H' `s' xtregar y z, re
    rec `H' `s' xtregar y z c, re
    foreach v in "x1 x2" "x1 dd x2" "x1 x2 big" "x1 c x2" {
        foreach o in "hetonly" "independent nmk" "pairwise nmk" "corr(ar1) pairwise" ///
            "corr(psar1) pairwise nmk" "noconstant pairwise" {
            rec `H' `s' xtpcse y `v', `o'
        }
    }
    foreach v in "x1 x2" "x1 dd x2" "x1 x2 big" "x1 c x2" "x1 z x2" "x1 w x2" "x1 w5 x2" {
        rec `H' `s' xtmg y `v'
        * the trend of xtmg is calendar time, that of sp.xtmg (and plm) counts
        * rows: the same without gaps
        if "`s'" == "all" rec `H' `s' xtmg y `v', trend
    }
    foreach v in "x1 x2" "x1 z x2" "x1 w x2" "x1 w5 x2" {
        rec `H' `s' xtmg y `v', cce
    }
    foreach v in "x1 x2" "x1 dd x2" "dd x1 x2" "x1 x2 s" "x1 z x2" "x1 w x2" "w x1 x2" ///
        "x1 p x2" "p x1 x2" "x1 q x2" {
        rec `H' `s' xtdcce2 y `v', cr(y `v') pooled(`v') nocd
    }
    * theil and nagar count the regressors that vary within panels
    foreach v in "z x1 x2" "x1 z x2 dd c" "x1 w x2" "dm df x1" "z" {
        foreach r in theil nagar {
            rec `H' `s' xtregar y `v', re rhotype(`r')
        }
    }
    * two candidates of the same size: the choice is rounding error
    foreach v in "dm df x1 x2" "x1 g1 g2 g3" {
        foreach o in "hetonly" "corr(ar1) hetonly" "corr(psar1) independent" {
            rec `H' `s' xtpcse y `v', `o'
        }
    }
    * the reference for the powers of the year itself, of which Stata omits one
    foreach v in "x1 u1 u2" "x1 u1 u2 u3" {
        rec `H' `s' xtpcse y `v', hetonly
        rec `H' `s' xtpcse y `v', corr(ar1) pairwise
        rec `H' `s' xtregar y `v', re
        rec `H' `s' xtregar y `v', fe
        rec `H' `s' xtpoisson cnt `v', re `tight'
        rec `H' `s' xtrc y `v'
        rec `H' `s' xtmg y `v'
    }
}

import delimited using "`F'/collinear_W.csv", clear asdouble
mata: B = st_data(., .)
import delimited using "`F'/collinear_spatial.csv", clear asdouble
mata: id = st_data(., "sid")
spset sid
spmatrix spfrommata Wr = B id, normalize(row) replace
spmatrix spfrommata Ws = B id, normalize(spectral) replace
foreach W in Wr Ws {
    foreach v in "x1 x2 (d=z1 z2)" "x1 dd x2 (d=z1 z2)" "dd x1 x2 (d=z1 z2)" ///
        "x1 x2 s (d=z1 z2)" "x1 c x2 (d=z1 z2)" "x1 g1 g2 g3 (d=z1 z2)" ///
        "x1 x2 (d=z1 zz z2)" "x1 x2 (d=z1 dd z2)" "x1 x2 (d d2=z1 z2)" ///
        "x1 x2 (d dx=z1 z2)" "x1 x2 (d dd=z1 z2)" "x1 x1 (d=z1 z2)" ///
        "x1 x2 (d=z1 x1)" "x1 x2 (d=z1 z1)" "x1 x2 (d d=z1 z2)" ///
        "x1 u1 u2 (d=z1 z2)" "x1 u1 u2 u3 (d=z1 z2)" {
        rec `H' `W' spivregress y `v', gs2sls dvarlag(`W') heteroskedastic
    }
}
postclose `H'
use `out', clear
format b se chi2 chi2_c rho %24.16e
export delimited using "`F'/collinear_Stata.csv", replace datafmt
