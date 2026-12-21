* Full-precision reference for sp.power_rd: Stata rdpower 3.0 without data
* (Cattaneo, Titiunik and Vazquez-Bare; rdpackages/rdpower).
*
* `rdpower` is a wrapper that calls the r-class program `rdpow` and does not
* pass its r() on, so a run without data leaves nothing to read (the reason
* only a three-decimal printed table was compared before 2026-12-22).
* `rdpow` itself, called with the same options, stores r(se_rbc) and
* r(power_rbc) in double precision; this file records them.
*
* rdpower was installed into a private ado directory, never the user's PLUS:
*   sysdir set PLUS "~/.statspai-ado-pc-design2"
*   net install rdpower, from("https://raw.githubusercontent.com/rdpackages/rdpower/master/stata") replace
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_power_rd_Stata.do
*
* Specs: tau alpha N_l N_h_l N_r N_h_r V_l V_r h_l h_r sampsi_l sampsi_r
* bias_l bias_r.
*   map_*  the conventional power of sp.power_rd: n = 2 m observations,
*          nsamples(m m m m) sampsi(m m), variance(V V) with
*          V = sigma^2 C_K / f, samph(h h). Kernel, sigma and f of each are
*          in test_power_rd_parity.py.
*   rbc_*  rdpower's robust bias-corrected power from user-supplied
*          variances, sample sizes and bandwidths, asymmetric across the
*          cutoff; with zero and nonzero bias() (the robust power does not
*          use it). Without data rdpow needs both sampsi() and bias() ("not
*          enough information specified to calculate power without data",
*          r(102)).
version 18
clear all
set type double
adopath ++ "~/.statspai-ado-pc-design2"
local F "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`F'/power_rd_Stata.csv", write replace
file write `fh' "id,tau,alpha,N_l,N_h_l,N_r,N_h_r,Vl_rb,Vr_rb,samph_l,samph_r,sampsi_l,sampsi_r,bias_l,bias_r,se_rbc,power_rbc" _n

local s1 "map_tri 0.25 0.05 1000 1000 1000 1000 4.8 4.8 0.5 0.5 1000 1000 0 0"
local s2 "map_uni 0.25 0.05 1000 1000 1000 1000 4 4 0.5 0.5 1000 1000 0 0"
local s3 "map_epa 0.1 0.05 2500 2500 2500 2500 4.497981796596755 4.497981796596755 0.3 0.3 2500 2500 0 0"
local s4 "map_tri_s2 0.6 0.05 150 150 150 150 19.2 19.2 0.5 0.5 150 150 0 0"
local s5 "map_tri_f2 0.3 0.1 400 400 400 400 2.4 2.4 0.2 0.2 400 400 0 0"
local s6 "map_uni_s15 0.4 0.01 800 800 800 800 18 18 0.25 0.25 800 800 0 0"
local s7 "map_epa_s05 0.05 0.05 300 300 300 300 0.899596359319351 0.899596359319351 0.15 0.15 300 300 0 0"
local s8 "map_tri_h1 0.8 0.05 50 50 50 50 4.8 4.8 1 1 50 50 0 0"
local s9 "map_tri_zero 0 0.05 1000 1000 1000 1000 4.8 4.8 0.5 0.5 1000 1000 0 0"
local s10 "map_tri_neg -0.2 0.05 1000 1000 1000 1000 4.8 4.8 0.5 0.5 1000 1000 0 0"
local s11 "rbc_asym 0.25 0.05 1000 400 1000 300 4.8 3 0.5 0.4 500 600 0 0"
local s12 "rbc_bias 0.25 0.05 1000 400 1000 300 4.8 3 0.5 0.4 500 600 0.01 0.02"
local s13 "rbc_large 0.1 0.1 5000 1200 4000 900 10.5 7.25 0.3 0.25 1500 1100 0 0"
local s14 "rbc_neg -0.3 0.05 300 120 250 100 2 2.5 0.2 0.2 200 150 0 0"
local s15 "rbc_size 0 0.05 300 120 250 100 2 2.5 0.2 0.2 200 150 0 0"
local s16 "rbc_a01 0.5 0.01 2000 700 1800 650 25.3 31.7 0.45 0.6 900 850 0 0"
local nspec 16

forvalues i = 1/`nspec' {
    tokenize `s`i''
    local opts "tau(`2') alpha(`3') nsamples(`4' `5' `6' `7') variance(`8' `9') samph(`10' `11')"
    local opts "`opts' sampsi(`12' `13') bias(`14' `15')"
    display "SPEC `1': `opts'"
    rdpow, `opts'
    file write `fh' "`1'"
    foreach k in tau alpha N_l N_h_l N_r N_h_r Vl_rb Vr_rb samph_l samph_r sampsi_l sampsi_r bias_l bias_r se_rbc power_rbc {
        local v : display %21.17g r(`k')
        file write `fh' "," (strtrim("`v'"))
    }
    file write `fh' _n
}
file close `fh'
display "stata " c(stata_version)
