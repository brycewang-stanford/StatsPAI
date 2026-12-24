* Second side (Stata) of sp.bayes_mixlogit, 2026-12-24, line s2:
* bayesmixedlogit (Baker, SSC; needs amcmc, SSC) on dec22_mixlogit.csv, twenty
* seeds 1000 + 100000 k, 15,000 iterations of which 1,000 are burned in (4,000
* left the mean of a variance with a run-to-run sd of a quarter of the
* posterior sd, too noisy for the margins, whatever our side).
*   stata-mp -b do .../_generate_side_s2_mixlogit_Stata.do 1 3   (4 6 ...)
args from to
clear all
set processors 1
set type double
version 18
global FX tests/reference_parity/_fixtures
local how = cond(`from' == 1, "replace", "append")
file open s2h using $FX/side_s2_mixlogit_Stata.csv, write `how'
if `from' == 1 file write s2h "seed,name,mean,sd" _n
import delimited using $FX/dec22_mixlogit.csv, clear asdouble
tempfile sim
forvalues k = `from'/`to' {
    local seed = 1000 + 100000*`k'
    set seed `seed'
    quietly bayesmixedlogit choice, group(case) identifier(person) rand(price feat) ///
        draws(15000) burn(1000) saving("`sim'") replace
    preserve
    use "`sim'", clear
    foreach v in price feat var_price cov_pricefeat var_feat {
        quietly summarize `v'
        file write s2h "`seed',`v'," %21.17g (r(mean)) "," %21.17g (r(sd)) _n
    }
    restore
}
file close s2h
