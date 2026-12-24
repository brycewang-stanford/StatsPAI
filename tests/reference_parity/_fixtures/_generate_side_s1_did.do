* Second-side references for difference-in-differences functions already
* compared with R: sp.sensitivity_rr (honestdid), sp.staggered_sa (staggered),
* sp.aggte_from_influence, sp.cohort_anchored_event_study, sp.harvest_did,
* sp.cluster_staggered_rollout (csdid, csdid_stats), sp.continuous_did
* (reghdfe), sp.did_balance (stddiff).
*
*   python tests/reference_parity/_fixtures/_generate_side_s1_did_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s1_did.do
do tests/reference_parity/_fixtures/_side_s1_common.do
foreach c in csdid staggered reghdfe stddiff {
    capture which `c'
    if _rc ssc install `c'
}
* honestdid: github.com/mcaceresb/stata-honestdid
local fix "$SIDE_FIX"
local top "`c(pwd)'"
jopen "`fix'/side_s1_did_Stata.json"
jstr _stata "`c(stata_version)'"

* --- honestdid: relative magnitudes and smoothness ------------------------
foreach case in es80 es80_e0 corr33 corr42 {
    import delimited using "`fix'/side_s1_did_honest.csv", clear asdouble varnames(1) case(preserve)
    keep if case == "`case'"
    mkmat v1 v2 if what == "n", matrix(n)
    local pre = n[1,1]
    local post = n[1,2]
    local k = `pre' + `post'
    mkmat v1-v`k' if what == "b", matrix(b)
    mkmat v1-v`k' if what == "V", matrix(V)
    mkmat v1-v`post' if what == "l", matrix(l)
    matrix lv = l'
    mkmat v1-v6 if what == "rm", matrix(rm)
    mkmat v1-v5 if what == "sd", matrix(sd)
    * R's grid for relative magnitudes is -20 to 20 standard errors of the
    * target; honestdid's default differs, so its results are kept twice.
    matrix VP = V[`=`pre' + 1'..`k', `=`pre' + 1'..`k']
    matrix q = l * VP * lv
    local r = 20 * sqrt(q[1,1])
    jnum honest_`case'_r `r'
    capture honestdid, numpre(`pre') b(b) vcov(V) l_vec(lv) mvec(rm) delta(rm) method(Conditional)
    mata: st_matrix("CI", HonestEventStudy.CI)
    jmat honest_`case'_rm_default CI
    foreach d in rm sd {
        foreach m in Conditional `=cond("`d'" == "rm", "C-LF", "FLCI")' {
            local key "honest_`case'_`d'_`=cond("`m'" == "C-LF", "CLF", "`m'")'"
            capture honestdid, numpre(`pre') b(b) vcov(V) l_vec(lv) mvec(`d') delta(`d') method(`m') ///
                `=cond("`d'" == "rm", "grid_lb(-`r') grid_ub(`r')", "")'
            if _rc {
                jnum `key'_rc _rc
                continue
            }
            mata: st_matrix("CI", HonestEventStudy.CI)
            jmat `key' CI
        }
    }
}

* --- staggered, sa -----------------------------------------------------------
foreach d in mpdta rollout {
    if "`d'" == "mpdta" {
        import delimited using tests/orig_parity/data/02_mpdta_original.csv, clear asdouble
        rename (countyreal year first_treat lemp) (i t g y)
    }
    else {
        import delimited using "`fix'/staggered_rollout_panel.csv", clear asdouble
        rename (unit time first_treat) (i t g)
    }
    * never treated: a cohort after the last period (missing cohorts are dropped)
    replace g = 9999 if g == 0
    foreach e in simple cohort calendar {
        staggered y, i(i) t(t) g(g) estimand(`e') sa
        jmat stag_`d'_`e' e(results)
    }
    staggered y, i(i) t(t) g(g) estimand(eventstudy) eventTime(0 1) sa
    jmat stag_`d'_eventstudy e(results)
}

* --- csdid: cohort_anchored_event_study --------------------------------------
import delimited using "`fix'/design_robust_es_data.csv", clear asdouble
keep if id <= 48
csdid y, ivar(id) time(t) gvar(g) long2
csdid_estat event, window(-2 2)
jmat anchored_w2_b r(b)
csdid_estat event, window(-5 5)
jstr anchored_w5_names `: colnames r(b)'
jmat anchored_w5_b r(b)

* --- csdid: harvest_did --------------------------------------------------------
import delimited using "`fix'/did_synth_misc_harvest.csv", clear asdouble
csdid y, ivar(id) time(t) gvar(g) long2 notyet
matrix GT = e(gtt)
jmat harvest_gtt GT
matrix V = vecdiag(e(V))
jmat harvest_b e(b)
jmat harvest_v V
csdid_estat event
jstr harvest_names `: colnames r(b)'
jmat harvest_event r(table)

* --- csdid: cluster_staggered_rollout --------------------------------------------
import delimited using "`fix'/cluster_staggered_data.csv", clear asdouble
collapse (mean) y, by(cluster time first_treat)
egen pos = group(cluster)
tempfile means
save `means'
csdid y, ivar(cluster) time(time) gvar(first_treat) long2
csdid_estat event, window(-3 4)
jstr cluster_names `: colnames r(b)'
jmat cluster_event r(table)
matrix E = J(100, 8, .)
quietly forvalues b = 1/100 {
    import delimited using "`fix'/side_s1_did_resamples.csv", clear asdouble
    keep if draw == `b'
    joinby pos using `means'
    csdid y, ivar(new) time(time) gvar(first_treat) long2
    matrix GT = e(gtt)
    matrix B = e(b)
    * equal weight over cohorts at each event time
    forvalues e = -3/4 {
        scalar s = 0
        scalar m = 0
        forvalues r = 1/`=rowsof(GT)' {
            if max(GT[`r',2], GT[`r',3]) - GT[`r',1] == `e' & `e' >= 0 {
                scalar s = s + B[1,`r']
                scalar m = m + 1
            }
            if GT[`r',2] - GT[`r',1] == `e' & `e' < -1 {
                scalar s = s + B[1,`r']
                scalar m = m + 1
            }
        }
        matrix E[`b', `e' + 4] = cond(`e' == -1, 0, s / m)
    }
}
clear
svmat double E
egen double post = rowmean(E4 E5 E6 E7 E8)
foreach v of varlist E1 E2 E4-E8 post {
    summarize `v'
    jnum cluster_boot_`v' r(sd)
}

* --- csdid, saverif + csdid_stats: aggte_from_influence -----------------------------
import delimited using src/statspai/datasets/data/castle_2013.csv, clear asdouble
gen double gvar = cond(missing(effyear), 0, effyear)
quietly cd "`fix'/_ado_side_s1"
csdid l_homicide, ivar(sid) time(year) gvar(gvar) long2 saverif(rif) replace
use rif, clear
quietly cd "`top'"
sort sid
jvar rif_unit sid
jvar rif_gvar gvar
unab g : _g*
jstr rif_cells `g'
mkmat _g*, matrix(R)
jmat rif R
foreach a in simple group calendar event {
    csdid_stats `a'
    jstr rif_`a'_names `: colnames r(b)'
    jmat rif_`a' r(table)
}
csdid_stats event, window(-3 4)
jstr rif_window_names `: colnames r(b)'
jmat rif_window r(table)

* --- reghdfe: continuous_did(method = "twfe") ----------------------------------------
foreach p in contdose contdose_unbal {
    import delimited using "`fix'/did_synth_didvar_`p'.csv", clear asdouble
    gen byte post = time >= 4
    foreach x in "" x {
        foreach c in "" id region {
            local v = cond("`c'" == "", "", "vce(cluster `c')")
            reghdfe y c.dose#1.post `x', absorb(id time) `v' tolerance(1e-12)
            matrix T = r(table)
            jmat twfe_`p'_`x'_`c' T[1..6,1]
            jnum twfe_`p'_`x'_`c'_n e(N)
        }
    }
}

* --- stddiff: did_balance ------------------------------------------------------------------
import delimited using "`fix'/did_balance_panel.csv", clear asdouble
quietly summarize g if g > 0
local g0 = r(min)
gen byte tr = g > 0
xtset i t
gen double dx = x - L.x
gen double dz = z - L.z
stddiff x z if t == `g0' - 1, by(tr)
jmat balance_levels r(stddiff)
stddiff dx dz if t == `g0', by(tr)
jmat balance_changes r(stddiff)
foreach v in x z dx dz {
    forvalues k = 0/1 {
        local t = cond(substr("`v'", 1, 1) == "d", `g0', `g0' - 1)
        summarize `v' [aw = w] if t == `t' & tr == `k'
        scalar m`k' = r(mean)
        scalar v`k' = r(Var)
        * aweight variance: divisor (n - 1) / n times the weight total
        jnum balance_`v'_m`k' m`k'
        jnum balance_`v'_v`k' v`k'
        jnum balance_`v'_n`k' r(N)
    }
}
jclose
