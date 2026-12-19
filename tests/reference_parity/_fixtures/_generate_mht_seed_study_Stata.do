* ---------------------------------------------------------------------------
* Seed-replication study for sp.romano_wolf and sp.westfall_young
* (tests/reference_parity/test_mht_seed_equivalence.py).
*
* The adjusted p-values of rwolf (Clarke, SSC, 3.1.0) and wyoung (Reif, SSC,
* 2.0) are Monte Carlo estimates. One run says little; this file repeats
* each command under 20 seeds spaced 100,000 apart and writes every run.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_mht_seed_study_Stata.do rw_iid
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_mht_seed_study_Stata.do rw_cluster
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_mht_seed_study_Stata.do wy_strata
*
* (from the repository root; about 20 minutes each). Output:
* mht_seed_study_<study>_Stata.txt, one line per seed and outcome:
*   seed outcome unadjusted_p resample_p adjusted_p      (%23.16e)
* For wyoung the middle column is its Bonferroni p-value (it reports no
* single-hypothesis resampling p-value).
*
* rwolf and wyoung are installed into a private ado directory outside the
* repository (~/.statspai-ado-pc-inference) and run as black boxes.
* ---------------------------------------------------------------------------
version 18
args study
clear all
set more off
set type double
adopath ++ "~/.statspai-ado-pc-inference"
local fix "tests/reference_parity/_fixtures"
tempname fh M
file open `fh' using "`fix'/mht_seed_study_`study'_Stata.txt", write replace
forvalues k = 1/20 {
    local seed = 100000 * `k' + 7
    if "`study'" == "rw_iid" {
        import delimited using "`fix'/inference_dec20.csv", clear asdouble
        rwolf y y2 w, indepvar(d) controls(x) reps(1000) seed(`seed') nodots vce(robust)
        matrix `M' = e(RW)
    }
    else if "`study'" == "rw_cluster" {
        import delimited using "`fix'/inference_dec20.csv", clear asdouble
        rwolf y y2 w, indepvar(dc) controls(x) reps(1000) seed(`seed') nodots cluster(g) vce(cluster g)
        matrix `M' = e(RW)
    }
    else if "`study'" == "wy_strata" {
        import delimited using "`fix'/wyoung_strata.csv", clear asdouble
        wyoung y1 y2 y3, cmd(regress OUTCOMEVAR treat x i.stratum, robust) familyp(treat) permute(treat) strata(stratum) reps(1000) seed(`seed')
        matrix `M' = r(table)
        matrix `M' = (`M'[1..3, 3], `M'[1..3, 5], `M'[1..3, 4])
    }
    else {
        display as error "unknown study `study'"
        exit 198
    }
    forvalues i = 1/3 {
        file write `fh' "`seed' `i' " %23.16e (`M'[`i',1]) " " %23.16e (`M'[`i',2]) " " %23.16e (`M'[`i',3]) _n
    }
}
file close `fh'
