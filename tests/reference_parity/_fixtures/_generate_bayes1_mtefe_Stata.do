* PRTE weights of Stata mtefe (SSC, Andresen) for a uniform shift of the
* propensity score (2026-12-20, package bayes1).
*
* Reads bayes1_mte.csv (written by _generate_bayes1_data.py). Writes
*   bayes1_mtefe_Stata_p.csv   the probit propensity scores mtefe works with
*   bayes1_mtefe_Stata_w.csv   e(support) and e(weightsprte) for the policies
*                              p + 0.1 and p - 0.1
*   bayes1_mtefe_Stata_meta.txt  versions
* Run from this directory with a private ado directory:
*   stata-mp -b do _generate_bayes1_mtefe_Stata.do
* (ssc install mtefe into ~/.statspai-ado-pc-bayes1; never into PLUS.)
* mtefe is run as a black box.

clear all
adopath ++ "~/.statspai-ado-pc-bayes1"
set type double
import delimited using bayes1_mte.csv, clear
probit d x z
predict double p, pr
gen double p_up = p + 0.1
gen double p_down = p - 0.1

mtefe y x (d = z), polynomial(1) prte(p_up)
matrix S = e(support)
matrix WU = e(weightsprte)
mtefe y x (d = z), polynomial(1) prte(p_down)
matrix WD = e(weightsprte)

preserve
keep p
format p %21.17g
export delimited using bayes1_mtefe_Stata_p.csv, replace datafmt
restore

preserve
clear
svmat double S
svmat double WU
svmat double WD
rename (S1 WU1 WD1) (support w_up w_down)
format support w_up w_down %21.17g
export delimited using bayes1_mtefe_Stata_w.csv, replace datafmt
restore

file open fh using bayes1_mtefe_Stata_meta.txt, write replace
file write fh "Stata `c(stata_version)' `c(edition_real)' (born `c(born_date)')" _n
file write fh "mtefe: *! mtefe 20190513 (first line of mtefe.ado as installed from SSC on 2026-12-20)" _n
file close fh
