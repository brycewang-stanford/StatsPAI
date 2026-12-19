* tests/stata_parity/11_psm.do
*
* Module 11: PSM 1:1 NN with replacement (NSW-DW replica).
*   StatsPAI:  sp.psm
*   R:         MatchIt::matchit(method="nearest", distance="glm", replace=TRUE)
*   Stata:     teffects psmatch (Stata built-in, with replacement by default);
*              psmatch2 (SSC) for the Abadie-Imbens (2006) SE row
*
* Tolerance: rel < 1e-6 on ATT; SE rows are diagnostics because
* matching packages use different variance conventions.

version 18
clear all

do _common.do
stata_parity_init, module(11_psm)
stata_parity_open, module(11_psm)

import delimited "${STATA_PARITY_DATA}/11_psm.csv", clear case(preserve)

teffects psmatch (re78) (treat age education black hispanic married re74 re75, logit), atet nneighbor(1)

local n = e(N)
local att = _b[r1vs0.treat]
local se  = _se[r1vs0.treat]

stata_parity_row, stat(att_psm) est(`att') nob(`n')
stata_parity_row, stat(se_teffects_ai) est(`se') nob(`n')

* StatsPAI's default SE for nearest-neighbour matching: the Abadie-Imbens
* (2006) heteroskedasticity-consistent sample-ATT standard error. psmatch2
* (SSC, Leuven & Sianesi) reports it under ai(1); `ties` uses every tied
* control, sp.psm's rule. The matched ATT is the same number as teffects'.
preserve
psmatch2 treat age education black hispanic married re74 re75, ///
    outcome(re78) logit neighbor(1) ai(1) ties
local se_ai2006 = r(seatt)
local att_psmatch2 = r(att)
restore
stata_parity_row, stat(se_abadie_imbens) est(`se_ai2006') nob(`n')
stata_parity_extra_num, key(att_psmatch2_ai1_ties) val(`att_psmatch2')

count if treat == 1
local n_treated = r(N)
count if treat == 0
local n_control = r(N)

stata_parity_row, stat(n_treated) est(`n_treated') nob(`n')
stata_parity_row, stat(n_control_full) est(`n_control') nob(`n')

stata_parity_extra, key(distance) val(logit)
stata_parity_extra, key(method)   val(nearest)
stata_parity_extra, key(replace)  val(TRUE)
stata_parity_extra, key(ratio)    val(1)
stata_parity_extra, key(se_reference) val("att_psm compares point estimates only; se_teffects_ai is Stata teffects psmatch Abadie-Imbens robust inference.")
stata_parity_extra, key(stata_command) val("teffects psmatch (re78) (treat ..., logit), atet nneighbor(1); psmatch2 treat ..., outcome(re78) logit neighbor(1) ai(1) ties")

stata_parity_close, module(11_psm)
