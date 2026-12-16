* tests/stata_parity/74_cic.do
*
* Module 74: Athey--Imbens (2006) Changes-in-Changes.
*   StatsPAI:  sp.cic
*   R:         qte::cic (2.1.0; CiC() in 2.0.0)
*   Stata:     cic (Kranker's port of the Athey--Imbens Matlab)  <-- this file
*
* Estimator choice. `cic` implements four estimators; the one that is
* like-for-like with qte::CiC is `discrete_ci` -- the discrete-support CIC
* estimator under conditional independence. `continuous` is the
* continuous-outcome formula and lands ~1% away on every row, so choosing it
* would grade a different estimand. This was measured, not assumed:
*
*     estimator      ATT        q10        q50
*     ------------------------------------------------
*     qte::CiC 2.0.0 1.9093840  2.0151497  1.6790716
*     qte::cic 2.1.0 1.9116044  2.0151497  1.6790716
*     StatsPAI       1.9116044  2.0151497  1.6790716
*     discrete_ci    1.9116044  2.0151497  1.6892037
*     continuous     1.8891203  2.0044213  1.6856684
*
* Result (2026-12-15): under `discrete_ci` the ATT and eight of the nine
* deciles agree with StatsPAI at machine precision. Two rows have differed
* between the references, each by one order statistic of floating-point
* rounding:
*
*   cic_ATT -- qte 2.0.0's CiC was 1.2e-3 away. With n00 = n01 = 312 the
*              counterfactual rank k / 312 * 312 lands above k for 18 of
*              the 288 treated units and it took the next order statistic;
*              cic and StatsPAI (integer arithmetic) do not. qte 2.1.0
*              fixed this, and the R golden (2026-12-16) agrees at 4e-15.
*   qte_50  -- this side is 6.0e-3 away. cic accumulates the empirical CDF
*              as a running sum of 1/288, which reaches 0.4999999999999987
*              at the 144th outcome, so the median takes the 145th; exact
*              arithmetic (StatsPAI, qte) gives the 144th. Registered
*              in compare.py::STATA_HEADLINE_GAP_EXCEPTIONS.
*
* Standard errors are not compared: the R side takes point estimates, this runs
* vce(none), and StatsPAI's come from its own bootstrap.
*
* Tolerance: rel < 1e-6 on the eight joined quantile rows.

version 18
clear all

do _common.do
stata_parity_init, module(74_cic)
stata_parity_open, module(74_cic)

import delimited "${STATA_PARITY_DATA}/74_cic.csv", clear case(preserve)
count
local n = r(N)

* qte::CiC takes t / tmin1 = 2 / 1 on the raw coding; cic takes a 0/1 post
* indicator. Same four (group x time) cells either way.
gen byte post = (t == 2)

cic all y treat post, at(10(10)90) vce(none)

matrix B = e(b)

stata_parity_row, stat(cic_ATT) est(`=B[1, "discrete_ci:mean"]') nob(`n')
forvalues q = 10(10)90 {
    stata_parity_row, stat("qte_`q'") est(`=B[1, "discrete_ci:q`q'"]') nob(`n')
}

* Record the continuous-estimator column too, so the estimator choice above
* is auditable from the committed artifact rather than only from this
* comment. These names do not exist on the Python side, so compare.py never
* joins them.
stata_parity_extra_num, key(continuous_mean) val(`=B[1, "continuous:mean"]')
stata_parity_extra_num, key(continuous_q50)  val(`=B[1, "continuous:q50"]')

stata_parity_extra, key(stata_command) val("cic all y treat post, at(10(10)90) vce(none)")
stata_parity_extra, key(estimator) val("discrete_ci -- the discrete-support CIC under conditional independence, the like-for-like counterpart of qte::CiC")
stata_parity_extra, key(headline_gap) val("qte_50 rel 6.0e-3: cic's running-sum ECDF reaches 0.4999999999999987 at the 144th of 288 outcomes, so its median is the 145th order statistic; the ATT and the other eight deciles agree with StatsPAI at machine precision")
stata_parity_extra, key(se_convention) val("vce(none) here and se=FALSE in R; StatsPAI's SEs are bootstrap, so no SE row is joined")
stata_parity_extra, key(stata_bridge_status) val("materialized 2026-08-06 with licensed Stata 18")

stata_parity_close, module(74_cic)
