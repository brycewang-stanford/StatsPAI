* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_mhbounds_parity.py
*
* Requires: Stata 18 and rmhbounds (Litwok; SSC, distribution date 20200704)
*           installed in a private ado directory:
*               net set ado "~/.statspai-ado-pc-iv1"
*               ssc install rmhbounds
* Run:      stata-mp -b do _generate_mhbounds_Stata.do   (from this directory)
*
* Reads mhbounds_data.csv and mhbounds_pairs.csv (written by
* _generate_mhbounds_data.py); writes mhbounds_Stata.txt, one line per case
* and Gamma: case gamma Q_mh+ Q_mh- p_mh+ p_mh-, from the matrix `outmat`
* the command leaves behind.
* ---------------------------------------------------------------------------
version 18
clear all
set type double
adopath ++ "~/.statspai-ado-pc-iv1"

capture file close fh
file open fh using "mhbounds_Stata.txt", write replace text
file write fh "# stata_version `c(stata_version)'; rmhbounds from SSC, distribution date 20200704" _n
file write fh "# case gamma Q_mh_plus Q_mh_minus p_mh_plus p_mh_minus" _n

capture program drop dump
program define dump
    args name
    local rows = rowsof(outmat)
    forvalues i = 1/`rows' {
        file write fh "`name'"
        forvalues j = 1/5 {
            file write fh " " %25.17e (outmat[`i',`j'])
        }
        file write fh _n
    }
end

import delimited using "mhbounds_data.csv", clear asdouble
local G 1.25 1.5 2 3
quietly rmhbounds y, gamma(`G') treated(d) weight(one) support(sup) stratum(s)
dump strata
quietly rmhbounds y, gamma(`G') treated(d) weight(w) support(sup) stratum(s)
dump strata_w
quietly rmhbounds y, gamma(`G') treated(d) weight(one) support(sup)
dump pooled
quietly rmhbounds y, gamma(`G') treated(d) weight(one) support(sup2) stratum(s)
dump strata_sup2
quietly rmhbounds y, gamma(`G') treated(d) weight(w2) support(sup) stratum(s)
dump strata_w2
quietly rmhbounds yy, gamma(`G') treated(d) weight(one) support(sup) stratum(s)
dump strata_yy

import delimited using "mhbounds_pairs.csv", clear asdouble
gen byte one = 1
quietly rmhbounds y, gamma(`G') treated(d) weight(one) support(one) stratum(pair)
dump pairs

file close fh
