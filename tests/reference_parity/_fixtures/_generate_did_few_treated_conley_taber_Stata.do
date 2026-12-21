* Reference values for tests/reference_parity/test_did_few_treated_conley_taber_Stata.py
* Stata 18 MP. Runs Conley and Taber's own replication do-file ga_ew.do
* (Georgia HOPE scholarship, Table 1 column A of their notes.pdf) as a black
* box, downloaded with its data from the authors' page
*     https://users.ssc.wisc.edu/~taber2/DD/diffdiff.html
* (files ga_ew.do and reg.raw.txt, fetched 2026-12-22). Nothing of the
* authors' code is copied into StatsPAI or this repository.
* Run from this folder:
*     do _generate_did_few_treated_conley_taber_Stata.do
* Writes
*   did_few_treated_ct_panel.csv  state x year first-stage effects (beta),
*                                 the policy indicator (hope), 504 rows
*   did_few_treated_ct_Stata.csv  the 41 control-state placebo draws (asim)
*                                 and the DiD coefficient (alpha) of ga_ew.do
clear all
set more off
local fixdir "`c(pwd)'"
local work "`c(tmpdir)'/statspai_conley_taber"
capture mkdir "`work'"
cd "`work'"
copy "https://users.ssc.wisc.edu/~taber2/DD/ga_ew.do" ga_ew.do, replace
copy "https://users.ssc.wisc.edu/~taber2/DD/reg.raw.txt" reg.raw, replace
* ga_ew.do ends with an incomplete display line (r(198)) after it has
* printed the coefficient and both intervals; everything needed is in memory.
capture noisily do ga_ew.do
preserve
keep if !missing(asim)
keep asim alpha
rename asim* asim
format asim alpha %21.0g
cd "`fixdir'"
export delimited using did_few_treated_ct_Stata.csv, replace datafmt
restore
keep if !missing(state)
keep state year hope beta
sort state year
format beta hope %21.0g
export delimited using did_few_treated_ct_panel.csv, replace datafmt
