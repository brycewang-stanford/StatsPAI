* Stata 18 reference for the me* family: Laplace, and Stata's default
* integration rule intmethod(mvaghermite), two-level random intercepts.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_me.do
* Data: glmm_multilevel_data.csv. Writes parts_m1_me_Stata.csv
* (fit,parameter,b,se; parameter "ll" carries the log likelihood).
version 18
set more off
set type double
local fix "tests/reference_parity/_fixtures"
capture file close fh
file open fh using "`fix'/parts_m1_me_Stata.csv", write replace text
file write fh "fit,parameter,b,se" _n
import delimited "`fix'/glmm_multilevel_data.csv", clear asdouble
global TIGHT "tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-11) iterate(200)"
capture program drop fitone
program define fitone
    args key cmd y opts
    `cmd' `y' x grp || cl:, `opts' $TIGHT
    file write fh "`key',ll," %23.16e (e(ll)) ",." _n
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local k = colsof(b)
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        file write fh "`key',`nm'," %23.16e (b[1,`j']) "," %23.16e (sqrt(V[`j',`j'])) _n
    }
end
foreach m in "meprobit ybin" "mecloglog ybin" "mepoisson ycnt" "meoprobit yord" {
    tokenize `m'
    fitone `1'.laplace `1' `2' "intmethod(laplace)"
    fitone `1'.mv7 `1' `2' ""
    fitone `1'.mv3 `1' `2' "intpoints(3)"
}
fitone melogit.mv7 melogit ybin ""
fitone meologit.mv7 meologit yord ""
fitone menbreg.mv7 menbreg ynb ""
fitone megamma.mv7 "meglm" ygam "family(gamma) link(log)"
file close fh
