* Reference numbers for test_scope_decomposition_parity.py.
* Run in a scratch folder that holds scope_dec_data.csv. Needs from SSC:
* oaxaca 4.1.1 (Jann) and rif (Rios-Avila; rifhdreg 2.55), both run as black
* boxes. rif may sit in a private folder: adopath ++ folder/r, folder/_.
version 18
set processors 2
clear all
set type double
capture confirm file "../ado/r/rifhdreg.ado"
if _rc == 0 {
    adopath + "../ado"
}
import delimited using scope_dec_data.csv, clear asdouble case(preserve)
tempname h
file open `h' using scope_dec_Stata.csv, write replace
file write `h' "case,name,b,se,p,lo,hi" _n
program define wr
    args h case
    matrix T = r(table)
    local cn : colfullnames T
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case'," _char(34) "`c'" _char(34)
        foreach r in 1 2 4 5 6 {
            file write `h' "," %24.17g (T[`r',`j'])
        }
        file write `h' _n
    }
end
local X educ exper urban
quietly count if g == 0
local wc = r(N)/_N
foreach v in analytic robust {
    foreach m in stochastic fixed {
        local mo = cond("`m'" == "fixed", "fixed", "")
        foreach r in ref0 ref1 reimers cotton {
            local w = cond("`r'"=="ref0", 1, cond("`r'"=="ref1", 0, cond("`r'"=="reimers", .5, `wc')))
            oaxaca y `X', by(g) weight(`w') detail vce(`v') `mo'
            wr `h' oaxaca.`r'.`m'.`v'
        }
        oaxaca y `X', by(g) vce(`v') `mo'
        wr `h' oaxaca.threefold.`m'.`v'
    }
}
oaxaca y `X', by(g) weight(1) detail vce(robust) fixed level(90)
wr `h' oaxaca90.ref0.fixed.robust
oaxaca y `X', by(g) omega detail vce(robust) fixed
wr `h' oaxaca.pooled.fixed.robust
* RIF regressions, classical OLS standard errors (rifhdreg's default)
generate double lnw = ln(wage)
rifhdreg y `X', rif(mean)
wr `h' rif.mean
rifhdreg y `X', rif(var)
wr `h' rif.variance
rifhdreg y `X', rif(std)
wr `h' rif.std
rifhdreg lnw `X', rif(var)
wr `h' rif.log_var
rifhdreg wage `X', rif(gini)
wr `h' rif.gini
rifhdreg wage `X', rif(entropy(1))
wr `h' rif.theil_t
rifhdreg wage `X', rif(entropy(0))
wr `h' rif.theil_l
rifhdreg wage `X', rif(atkin(1))
wr `h' rif.atkinson
foreach q in 10 25 50 90 {
    rifhdreg y `X', rif(q(`q'))
    wr `h' rif.q`q'
    quietly summarize y
    local bw = 1.06*r(sd)*_N^(-.2)
    rifhdreg y `X', rif(q(`q') bw(`bw'))
    wr `h' rif.q`q'.bw106
}
rifhdreg y `X', rif(iqr(25 75))
wr `h' rif.iqr
file close `h'
