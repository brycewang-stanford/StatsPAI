* Stata 18 reference for sp.ps_blocks: SSC psreg (Bazzoli, De Poli and
* Piazzalunga), blocking on the propensity score by the algorithm of
* Imbens (2015). psreg goes into a private ado directory, never into PLUS:
*   mkdir -p ~/.statspai-ado-pc-epi
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_ps_blocks_Stata.do
* Writes ps_blocks_Stata.csv: one row per unit (file order) with the block
* psreg assigns under option ate (blocks split at the median of all units)
* for six propensity models, and the propensity score of each model from
* logit / probit + predict double (17 significant digits).
clear all
set type double
adopath ++ "~/.statspai-ado-pc-epi"
net set ado "~/.statspai-ado-pc-epi"
capture which psreg
if _rc ssc install psreg
which psreg
import delimited using "ps_select_data.csv", clear case(preserve)
gen long row = _n

local m1 age educ black hispanic married nodegree re74 re75
local m2 age educ black
local m3 re74 re75 married u74
local m4 age educ black hispanic married nodegree re74 re75 u74 u75
local m5 black married re75
local m6 age educ nodegree hispanic

forvalues j = 1/6 {
    local link logit
    if inlist(`j', 3, 6) local link probit
    if "`link'" == "logit" psreg re78 treat `m`j'', logit ate quietly
    else psreg re78 treat `m`j'', ate quietly
    display "CASE `j' `link' blocks = " r(blocks)
    gen int block`j' = _blockgroup
    quietly `link' treat `m`j''
    predict double ps`j', pr
    tab block`j' treat
}
sort row
format ps* %24.16e
keep row block* ps*
order row block* ps*
export delimited using "ps_blocks_Stata.csv", replace
