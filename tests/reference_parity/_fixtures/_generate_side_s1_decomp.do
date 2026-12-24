* Second-side references in Stata for the decomposition and inequality family:
*   sp.inequality_index    ineqdeco, inequal7 (SSC)
*   sp.subgroup_decompose  ineqdeco, bygroup(): Atkinson and GE(-1) parts
*   sp.diversity_index     divcat (SSC)
*   sp.das_gupta, sp.kitagawa_decompose   rdecompose (SSC)
*   sp.ffl_decompose       oaxaca_rif, rwlogit() and rifhdreg (rif, SSC)
* Run from the repository root (see _side_s1_common.do).
run "tests/reference_parity/_fixtures/_side_s1_common.do"
foreach c in ineqdeco inequal7 divcat rdecompose rifhdreg {
    capture which `c'
    if _rc {
        if "`c'" == "rifhdreg" ssc install rif
        else ssc install `c'
    }
}
jopen "$SIDE_FIX/side_s1_decomp_Stata.json"

* ---- inequality indices, unweighted and weighted ---------------------------
import delimited using "$SIDE_FIX/decomp_stata.csv", clear asdouble
gen byte cell = 1 + female + 2*married
foreach w in none tenure {
    local wt = cond("`w'" == "none", "", "[aw=tenure]")
    quietly ineqdeco wage `wt', bygroup(cell)
    foreach s in gem1 ge0 ge1 ge2 gini ahalf a1 a2 ///
        within_gem1 within_ge0 within_ge1 within_ge2 ///
        between_gem1 between_ge0 between_ge1 between_ge2 ///
        within_ahalf within_a1 within_a2 between_ahalf between_a1 between_a2 {
        jnum ineqdeco_`w'_`s' r(`s')
    }
    quietly inequal7 wage `wt'
    foreach s in ge_1 mld theil ge2 gini cov {
        jnum inequal7_`w'_`s' real("`r(`s')'")
    }
}

* ---- diversity of a categorical variable -----------------------------------
import delimited using "$SIDE_FIX/nonpar1_species.csv", clear
capture confirm string variable site
if _rc == 0 encode site, gen(s_)
else gen s_ = site
capture confirm string variable species
if _rc == 0 encode species, gen(k_)
else gen k_ = species
keep if count > 0
levelsof s_, local(L)
foreach g of local L {
    quietly divcat k_ [fw=count] if s_ == `g'
    jnum divcat_GV_`g' r(GV)
    jnum divcat_H_`g' r(H)
    jnum divcat_NH_`g' r(NH)
    quietly divcat k_ [fw=count] if s_ == `g', base(10)
    jnum divcat_H10_`g' r(H)
}

* ---- Das Gupta ---------------------------------------------------------------
import delimited using "$SIDE_FIX/decomp_dg6_5.csv", clear asdouble
quietly rdecompose a b c d, group(pop) sum(agegroup)
jmat dg6_5_b e(b)
jnum dg6_5_rate1 e(rate1)
jnum dg6_5_rate2 e(rate2)
import delimited using "$SIDE_FIX/decomp_dg2_1.csv", clear asdouble
quietly rdecompose avg_earnings earner_prop, group(pop)
jmat dg2_1_b e(b)
jstr dg2_1_base "`e(basegroup_value)'"
import delimited using "$SIDE_FIX/decomp_dg5_1.csv", clear asdouble
quietly rdecompose size rate, group(pop) sum(age_group) transform(size)
jmat kitagawa_b e(b)
jnum kitagawa_rate1 e(rate1)
jnum kitagawa_rate2 e(rate2)

* ---- reweighted RIF decomposition ------------------------------------------
import delimited using "$SIDE_FIX/decomp_cps.csv", clear asdouble
local x education experience tenure
foreach s in var gini q50 q10 {
    local rif = cond("`s'" == "q50", "q(50)", cond("`s'" == "q10", "q(10)", "`s'"))
    forvalues g = 0/1 {
        quietly oaxaca_rif log_wage `x', by(female) rif(`rif') rwlogit(`x') wgt(`g') nose
        jmat ffl_`s'_wgt`g' e(b)
    }
}
* The three RIF regressions behind it, each with its own bandwidth, under the
* odds weights that give group 1 the covariates of group 0 (wgt(0)) and back.
quietly logit female `x', tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-14)
predict double p_, pr
gen double w0 = cond(female == 1, (1 - p_)/p_, .)
gen double w1 = cond(female == 0, p_/(1 - p_), .)
foreach q in 10 50 90 {
    forvalues g = 0/1 {
        quietly rifhdreg log_wage `x' if female == `g', rif(q(`q'))
        jmat rif_q`q'_g`g' e(b)
        local o = 1 - `g'
        quietly rifhdreg log_wage `x' if female == `o' [aw=w`g'], rif(q(`q'))
        jmat rif_q`q'_c`g' e(b)
    }
}
foreach v of local x {
    forvalues g = 0/1 {
        quietly summarize `v' if female == `g'
        jnum mean_`v'_g`g' r(mean)
        local o = 1 - `g'
        quietly summarize `v' if female == `o' [aw=w`g']
        jnum mean_`v'_c`g' r(mean)
    }
}
jclose
