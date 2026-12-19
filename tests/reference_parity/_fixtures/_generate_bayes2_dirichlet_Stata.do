* Stata reference for sp.dirichlet_mle (parity round 2026-12-20, package
* bayes2): dirifit (Buis, Cox and Jenkins, SSC) on the committed
* compositions, without weights and with frequency weights.
*   stata-mp -b do _generate_bayes2_dirichlet_Stata.do
* dirifit is installed in a private ado directory, never in PLUS:
*   net set ado "~/.statspai-ado-pc-bayes2"; ssc install dirifit
clear all
set type double
version 18
adopath ++ "~/.statspai-ado-pc-bayes2"
import delimited "bayes2_dirichlet_comp.csv", clear asdouble
tempname fh
file open `fh' using "bayes2_dirichlet_Stata.csv", write replace
file write `fh' "case,k,ln_alpha,se_ln_alpha,ll,n,stata_version,dirifit" _n
foreach case in unweighted weighted {
    if "`case'" == "unweighted" {
        quietly dirifit s1 s2 s3 s4, tolerance(1e-13) ltolerance(1e-15) nrtolerance(1e-13)
    }
    else {
        quietly dirifit s1 s2 s3 s4 [fweight = w], tolerance(1e-13) ltolerance(1e-15) nrtolerance(1e-13)
    }
    matrix b = e(b)
    matrix V = e(V)
    forvalues k = 1/4 {
        file write `fh' "`case',`k'," %21.17g (b[1, `k']) "," %21.17g (sqrt(V[`k', `k'])) "," %21.17g (e(ll)) "," %9.0f (e(N)) ",`c(stata_version)',1.1.1" _n
    }
}
file close `fh'
