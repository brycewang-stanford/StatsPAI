* tests/stata_parity/30_oaxaca.do
*
* Module 30: Blinder-Oaxaca decomposition (threefold).
*   StatsPAI:  sp.oaxaca_blinder
*   R:         oaxaca::oaxaca (R = 100 bootstrap)
*   Stata:     oaxaca (Jann's oaxaca, threefold default)
*
* Tolerance: rel < 1e-3 on gap; threefold split.

version 18
clear all

do _common.do
stata_parity_init, module(30_oaxaca)
stata_parity_open, module(30_oaxaca)

import delimited "${STATA_PARITY_DATA}/30_oaxaca.csv", clear case(preserve)

* oaxaca syntax: oaxaca depvar varlist, by(group_indicator) [pooled|reference|...]
* Default = threefold decomposition.
oaxaca log_wage educ exper, by(female)

local n = e(N)
matrix B = e(b)

* oaxaca's e(b) layout (threefold default): equation:column.
*   overall:group_1, overall:group_2 (mean log_wage in each group)
*   overall:difference, overall:endowments, overall:coefficients, overall:interaction
local gap         = B[1, "overall:difference"]
local explained   = B[1, "overall:endowments"]
local unexplained = B[1, "overall:coefficients"]
local interaction = B[1, "overall:interaction"]
local explained_twofold = `explained' + `interaction'
local mean_y_1    = B[1, "overall:group_1"]
local mean_y_2    = B[1, "overall:group_2"]

matrix V = e(V)
local se_explained   = sqrt(V["overall:endowments",   "overall:endowments"])
local se_unexplained = sqrt(V["overall:coefficients", "overall:coefficients"])

stata_parity_row, stat(gap)         est(`gap') nob(`n')
stata_parity_row, stat(explained_twofold) est(`explained_twofold') nob(`n')
stata_parity_row, stat(explained_threefold_endowments) est(`explained') std(`se_explained') nob(`n')
stata_parity_row, stat(interaction_threefold) est(`interaction') nob(`n')
stata_parity_row, stat(unexplained) est(`unexplained') std(`se_unexplained') nob(`n')
* oaxaca::oaxaca labels group A as group 1 (female==0 in our DGP), group B as group 2 (female==1).
stata_parity_row, stat(mean_y_a) est(`mean_y_1') nob(`n')
stata_parity_row, stat(mean_y_b) est(`mean_y_2') nob(`n')

* The SE convention StatsPAI uses: HC1 group regressions with the covariate
* means held fixed. The default run above uses classical regressions and
* treats the means as random (paper.bib: jann2008blinder), which is the whole of its SE gap.
quietly oaxaca log_wage educ exper, by(female) vce(robust) fixed
matrix BF = e(b)
matrix VF = e(V)
foreach comp in endowments coefficients interaction {
    local bc = BF[1, "overall:`comp'"]
    local sc = sqrt(VF["overall:`comp'", "overall:`comp'"])
    stata_parity_row, stat(`comp'_hc1_fixed) est(`bc') std(`sc') nob(`n')
}

* Twofold per-variable explained terms with group 1's coefficients as the
* reference, (X1 - X2)_k * b1_k: the split sp.decompose('oaxaca') reports.
* Under vce(robust) fixed the SEs are StatsPAI's default convention; the
* default run (classical regressions, stochastic means) is what
* sp.oaxaca(vce='analytic', means='stochastic') computes.
quietly oaxaca log_wage educ exper, by(female) weight(1) detail vce(robust) fixed
matrix BD = e(b)
matrix VD = e(V)
quietly oaxaca log_wage educ exper, by(female) weight(1) detail
matrix BS = e(b)
matrix VS = e(V)
foreach v in educ exper {
    local bd = BD[1, "explained:`v'"]
    local sd = sqrt(VD["explained:`v'", "explained:`v'"])
    stata_parity_row, stat(explained_twofold_`v') est(`bd') std(`sd') nob(`n')
    local bs = BS[1, "explained:`v'"]
    local ss = sqrt(VS["explained:`v'", "explained:`v'"])
    stata_parity_row, stat(explained_twofold_`v'_analytic_stochastic) est(`bs') std(`ss') nob(`n')
}

stata_parity_extra, key(decomposition) val(threefold)
stata_parity_extra, key(stata_command) val("oaxaca log_wage educ exper, by(female) [vce(robust) fixed] [weight(1) detail]")

stata_parity_close, module(30_oaxaca)
