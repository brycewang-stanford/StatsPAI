* Choice models: base alternatives, alternative-specific constants and
* variances that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_choice_Stata.do
* Reads b7_rank.csv and option_gaps_ldv.csv, which earlier comparisons wrote.
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_choice_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

program put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    file write $H "`key',ll," %24.16g (e(ll)) "," _n
end
program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end
local tight tolerance(1e-11) ltolerance(1e-15) nrtolerance(1e-14)

import delimited using "`fx'/b7_rank.csv", clear asdouble
* rologit has no option for constants or case variables: they are written out
levelsof alt, local(alts)
foreach j of local alts {
    gen d`j' = alt == `j'
    gen r`j' = region*d`j'
}
fit ro_base1 rologit rank a c d2 d3 d4 d5 r2 r3 r4 r5, group(id) `tight'
fit ro_base3 rologit rank a c d1 d2 d4 d5 r1 r2 r4 r5, group(id) `tight'
fit ro_noconst rologit rank a c r2 r3 r4 r5, group(id) `tight'
fit ro_robust rologit rank a c d2 d3 d4 d5 r2 r3 r4 r5, group(id) vce(robust) `tight'
fit ro_cluster rologit rank a c d1 d3 d4 d5, group(id) vce(cluster region) `tight'

import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
* with 0 as the base slogit stops without converging
foreach b in 1 2 {
    foreach v in oim robust {
        fit sl_`b'_`v' slogit cat x1 x2, baseoutcome(`b') vce(`v') nrtolerance(1e-10)
    }
}
file close `h'
