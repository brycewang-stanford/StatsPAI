* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_ldv2_options_parity.py
*
* Stata 18; official commands, plus SSC ivreg2 for the Fuller rows.
* Run from this directory: stata -b do _generate_ldv2_options_Stata.do
* Reads ldv2_options_data.csv, writes ldv2_options_Stata.csv: one row per
* coefficient with r(table)'s b se z pvalue ll ul (95% unless the key ends in
* _l90), the log likelihood, e(N) and the number of clusters.
* The committed copy had Stata's padding blanks removed afterwards, with
*   sed 's/, */,/g; s/ *$//'
* (values unchanged).
* The optimisers are driven to the optimum (nrtolerance), where the
* command's default would stop short of it.
* ---------------------------------------------------------------------------
version 18
clear all
set type double
import delimited using "ldv2_options_data.csv", asdouble clear

capture file close fh
file open fh using "ldv2_options_Stata.csv", write replace text
file write fh "key,term,b,se,z,p,ll,ul,loglik,N,N_clust" _n

capture program drop put
program define put
    args key
    tempname T
    matrix `T' = r(table)
    local names : colfullnames `T'
    local lf = cond(missing(e(ll)), 0, e(ll))
    local nc = cond(missing(e(N_clust)), 0, e(N_clust))
    local k = colsof(`T')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        if `T'[2, `j'] < . & `T'[2, `j'] > 0 {
            file write fh "`key',`nm'"
            foreach r in 1 2 3 4 5 6 {
                file write fh "," %24.16e (`T'[`r', `j'])
            }
            file write fh "," %24.16e (`lf') "," %12.0f (e(N)) "," %9.0f (`nc') _n
        }
    }
end

* <key> "<command, with its comma>": oim, robust, cluster and level(90)
capture program drop four
program define four
    args key cmd
    quietly `cmd'
    put `key'_oim
    quietly `cmd' level(90)
    put `key'_oim_l90
    quietly `cmd' vce(robust)
    put `key'_robust
    quietly `cmd' vce(cluster gc)
    put `key'_cluster
end

local opt "nrtolerance(1e-13) tolerance(1e-12)"

* ---- ordered ---------------------------------------------------------------
four ologit  "ologit yo x1 x2, `opt'"
four oprobit "oprobit yo x1 x2, `opt'"

* ---- multinomial: base by value, Stata's default base, rrr, constraints ----
four mlogit_b1  "mlogit ym x1 x2, baseoutcome(1) `opt'"
four mlogit_b3  "mlogit ym x1 x2, baseoutcome(3) `opt'"
four mlogit_def "mlogit ym x1 x2, `opt'"
four mlogit_rrr "mlogit ym x1 x2, baseoutcome(1) rrr `opt'"
constraint 1 [2]x1 = [3]x1
constraint 2 [3]_cons + [2]_cons = 0.5
four mlogit_cns "mlogit ym x1 x2, baseoutcome(1) constraints(1 2) `opt'"

* ---- conditional logit -----------------------------------------------------
four clogit_one   "clogit choice x1 x2, group(grp) `opt'"
four clogit_multi "clogit yk x1 x2, group(grp) `opt'"
quietly clogit yk x1 x2, group(grp)
file write fh "clogit_multi_dropped,n," (e(N_group_drop)) ",0,0,0,0,0,0," (e(N_drop)) ",0" _n
* one positive per group, the others with none: some groups dropped
gen byte yone = choice * (mod(grp, 6) != 0)
four clogit_drop "clogit yone x1 x2, group(grp) `opt'"
cmset grp alt
four cmclogit "cmclogit choice x1 x2, casevars(inc) basealternative(1) `opt'"
four cmclogit_b3 "cmclogit choice x1 x2, casevars(inc) basealternative(3) `opt'"
four cmclogit_nocons "cmclogit choice x1 x2, noconstant `opt'"

* ---- zero-inflated ---------------------------------------------------------
four zip       "zip yz x1 x2, inflate(z1) `opt'"
four zip_cons  "zip yz x1 x2, inflate(_cons) `opt'"
four zinb      "zinb yzn x1 x2, inflate(z1) `opt'"
four zinb_cons "zinb yzn x1 x2, inflate(_cons) `opt'"

* ---- the two parts of a hurdle model ---------------------------------------
gen byte pos  = yz > 0
gen byte posn = yzn > 0
four hurdle_zero   "logit pos x1 x2, `opt'"
four hurdle_zeron  "logit posn z1, `opt'"
four hurdle_pois   "tpoisson yz x1 x2 if yz > 0, ll(0) `opt'"
four hurdle_nb2    "tnbreg yzn x1 x2 if yzn > 0, ll(0) `opt'"
four hurdle_nb1    "tnbreg yzn x1 x2 if yzn > 0, ll(0) dispersion(constant) `opt'"

* ---- truncated regression --------------------------------------------------
local topt "nrtolerance(1e-11)"
four trunc_left  "truncreg yt x1 x2, ll(0) `topt'"
four trunc_right "truncreg yt x1 x2, ul(2.5) `topt'"
four trunc_both  "truncreg yt x1 x2, ll(0) ul(2.5) `topt'"
quietly truncreg yt x1 x2, ll(0) `topt'
quietly nlcom (ln_sigma: ln(_b[/sigma]))
matrix T = r(table)
file write fh "trunc_left_lnsigma,ln_sigma"
foreach r in 1 2 3 4 5 6 {
    file write fh "," %24.16e (T[`r', 1])
}
file write fh ",0,0,0" _n

* ---- beta regression: four links, constant and modelled precision ----------
* (at nrtolerance(1e-13) its iterations never end; at 1e-11 it stops about
* 2e-9 from the optimum)
local bopt "nrtolerance(1e-11)"
foreach lnk in logit probit cloglog loglog {
    four beta_`lnk'   "betareg yf x1 x2, link(`lnk') `bopt'"
    four beta_`lnk'_z "betareg yf x1 x2, scale(z1) link(`lnk') `bopt'"
}

* ---- bivariate probit ------------------------------------------------------
four bipr "biprobit (b1 = x1) (b2 = x2 z1), `topt'"
foreach v in oim robust "cluster gc" {
    local tag = word("`v'", 1)
    quietly biprobit (b1 = x1) (b2 = x2 z1), `topt' vce(`v')
    quietly nlcom (rho: tanh(_b[/athrho]))
    matrix T = r(table)
    file write fh "bipr_rho_`tag',rho"
    foreach r in 1 2 3 4 5 6 {
        file write fh "," %24.16e (T[`r', 1])
    }
    file write fh ",0,0,0" _n
}

* ---- LIML: just- and over-identified, with and without small ----------------
four liml_over       "ivregress liml yiv x1 (endo = z1 z2 z3),"
four liml_over_small "ivregress liml yiv x1 (endo = z1 z2 z3), small"
four liml_just       "ivregress liml yiv x1 (endo = z1),"
four liml_just_small "ivregress liml yiv x1 (endo = z1), small"
* two endogenous regressors
four liml_two        "ivregress liml yiv x1 (endo x2 = z1 z2 z3),"
four liml_two_small  "ivregress liml yiv x1 (endo x2 = z1 z2 z3), small"
foreach s in "" small {
    foreach a in 1 4 {
        quietly ivreg2 yiv x1 (endo = z1 z2 z3), fuller(`a') `s'
        ereturn display
        put fuller`a'`s'_oim
        quietly ivreg2 yiv x1 (endo = z1 z2 z3), fuller(`a') robust `s'
        ereturn display
        put fuller`a'`s'_robust
        quietly ivreg2 yiv x1 (endo = z1 z2 z3), fuller(`a') cluster(gc) `s'
        ereturn display
        put fuller`a'`s'_cluster
    }
}

* ---- seemingly unrelated regressions ----------------------------------------
constraint 11 [s1]x1 = [s3]x1
constraint 12 [s2]x2 + [s2]z1 = 0.4
local sys "(s1 x1 z1) (s2 x2 z1) (s3 x1 z2 z3)"
local iso "isure tolerance(1e-14) iterate(1000)"
foreach s in "" small {
    foreach k in "" dfk {
        quietly sureg `sys', `s' `k'
        put sur_`s'`k'
        quietly sureg `sys', `s' `k' `iso'
        put isur_`s'`k'
        quietly sureg `sys', `s' `k' constraints(11 12)
        put surc_`s'`k'
        quietly sureg `sys', `s' `k' constraints(11 12) `iso'
        put isurc_`s'`k'
    }
}
quietly sureg `sys', level(90)
put sur_l90
* the Breusch-Pagan statistic of the residual correlation (column b)
local i 0
foreach o in "corr" "corr `iso'" "corr constraints(11 12)" ///
    "corr constraints(11 12) `iso'" {
    local ++i
    quietly sureg `sys', `o'
    file write fh "bp`i',chi2," %24.16e (e(chi2_bp)) ",0,0,0,0,0,0,0,0" _n
}
foreach e in "s1 x1 z1" "s2 x2 z1" "s3 x1 z2 z3" {
    quietly regress `e'
    local dep = word("`e'", 1)
    put ols_`dep'
}

* ---- a regressor that repeats another one: Stata omits it --------------------
gen double dup = 2*x1
local opt "nrtolerance(1e-13) tolerance(1e-12)"
quietly sureg (s1 x1 dup z1) (s2 x2 z1)
put omit_sureg
quietly biprobit (b1 = x1 dup) (b2 = x2), nrtolerance(1e-11)
put omit_biprobit
quietly truncreg yt x1 dup, ll(0) nrtolerance(1e-11)
put omit_truncreg
quietly betareg yf x1 dup, scale(z1) nrtolerance(1e-11)
put omit_betareg
quietly clogit choice x1 dup inc, group(grp) `opt'
put omit_clogit
file close fh
