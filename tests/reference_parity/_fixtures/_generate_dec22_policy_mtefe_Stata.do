* Marginal PRTE weights of Stata mtefe (SSC, Andresen) for
* sp.policy_weight_marginal(propensity=...) (2026-12-22).
*
* Reads bayes1_mte.csv (written by _generate_bayes1_data.py). Writes
*   dec22_policy_mtefe_Stata_p.csv  probit and logit propensity scores of
*                                   the first stage d ~ x + z
*   dec22_policy_mtefe_Stata_w.csv  e(support) and e(weightsmprte1),
*                                   e(weightsmprte2), e(weightsmprte3)
*                                   after link(probit) and link(logit)
*   dec22_policy_mtefe_Stata_meta.txt  versions
* Run from this directory with the private ado directory of the bayes1
* round (mtefe 20190513 from SSC, never in PLUS):
*   stata-mp -b do _generate_dec22_policy_mtefe_Stata.do
* mtefe is run as a black box; only its stored results are read.

clear all
adopath ++ "~/.statspai-ado-pc-bayes1"
set type double
import delimited using bayes1_mte.csv, clear

mtefe y x (d = z), polynomial(1) link(probit) noplot
matrix S = e(support)
matrix P1 = e(weightsmprte1)
matrix P2 = e(weightsmprte2)
matrix P3 = e(weightsmprte3)
mtefe y x (d = z), polynomial(1) link(logit) noplot
matrix S_L = e(support)
matrix L1 = e(weightsmprte1)
matrix L2 = e(weightsmprte2)
matrix L3 = e(weightsmprte3)
* the two fits share the support (checked by the test)

probit d x z
predict double p_probit, pr
logit d x z
predict double p_logit, pr

preserve
keep p_probit p_logit
format p_probit p_logit %21.17g
export delimited using dec22_policy_mtefe_Stata_p.csv, replace datafmt
restore

preserve
clear
svmat double S
svmat double S_L
svmat double P1
svmat double P2
svmat double P3
svmat double L1
svmat double L2
svmat double L3
rename (S1 S_L1 P11 P21 P31 L11 L21 L31) (support support_logit m1_probit m2_probit m3_probit m1_logit m2_logit m3_logit)
format * %21.17g
export delimited using dec22_policy_mtefe_Stata_w.csv, replace datafmt
restore

file open fh using dec22_policy_mtefe_Stata_meta.txt, write replace
file write fh "Stata `c(stata_version)' `c(edition_real)' (born `c(born_date)')" _n
file write fh "mtefe: *! mtefe 20190513 (first line of mtefe.ado in ~/.statspai-ado-pc-bayes1, installed from SSC on 2026-12-20)" _n
file close fh
