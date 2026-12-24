* Second-side references in Stata for propensity-score and mediation tools:
*   sp.l1_imbalance          imb (cem)
*   sp.mediate_sensitivity   medsens (mediation, SSC)
*   sp.balance_diagnostics, sp.ps_balance  covbal (SSC), tebalance summarize
*   sp.cbps                  psweight cbps / cbpsoid (SSC)
*   sp.overlap_weights       logit, regress [pw]
*   sp.stabilized_weights    logit, regress, predict
*   sp.trimming              the Crump et al. cutoff solved in Mata
*   sp.q_learning            regress by stage
* Run from the repository root (see _side_s1_common.do).
run "tests/reference_parity/_fixtures/_side_s1_common.do"
foreach c in imb medsens covbal psweight {
    capture which `c'
    if _rc ssc install `=cond("`c'" == "imb", "cem", cond("`c'" == "medsens", "mediation", "`c'"))'
}
jopen "$SIDE_FIX/side_s1_match_Stata.json"
local tight "tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-14)"

* ---- balance -----------------------------------------------------------------
import delimited using "$SIDE_FIX/matching_balance_data.csv", clear asdouble
local x x1 x2 x3 b
quietly imb `x', treatment(t) breaks(sturges)
jnum imb_L1 r(L1)
jmat imb_imbal r(imbal)
quietly imb x1 x2, treatment(t) breaks(sturges)
jnum imb_L1_x1x2 r(L1)
quietly logit t `x', `tight'
predict double ps, pr
jvar ps ps
gen double ate = cond(t, 1/ps, 1/(1 - ps))
gen double att = cond(t, 1, ps/(1 - ps))
gen double ato = cond(t, 1 - ps, ps)
quietly covbal t `x'
jmat covbal_raw r(table)
foreach w in ate att ato {
    quietly covbal t `x', wt(`w')
    jmat covbal_`w' r(table)
}
foreach s in ate atet {
    quietly teffects ipw (dose) (t `x', logit), `s' iterate(50)
    quietly tebalance summarize
    jmat tebalance_`s' r(table)
}

* ---- Crump et al. (2009) cutoff ------------------------------------------------
quietly probit t `x', `tight'
predict double pp, pr
jvar ps_probit pp
mata:
// alpha solves 1/(a(1-a)) = 2 E[g | g <= 1/(a(1-a))], g = 1/(e(1-e)); the
// sample equation is a step function of the cutoff: keep g[1..k] while
// g[k] <= 2 * mean(g[1..k])
real scalar crump(string scalar v)
{
    real colvector p, g, c
    real scalar k
    p = st_data(., v)
    g = sort(1 :/ (p :* (1 :- p)), 1)
    c = 2 * runningsum(g) :/ (1::rows(g))
    // smallest root: first k with g[k + 1] > c[k]
    for (k = 1; k < rows(g); k++) if (g[k + 1] > c[k]) break
    if (k == rows(g)) return(0)
    return(.5 - sqrt(.25 - 1 / c[k]))
}
st_numscalar("a_l", crump("ps"))
st_numscalar("a_p", crump("pp"))
end
jnum crump_logit scalar(a_l)
jnum crump_probit scalar(a_p)
gen byte kl = inrange(ps, scalar(a_l), 1 - scalar(a_l))
gen byte kp = inrange(pp, scalar(a_p), 1 - scalar(a_p))
gen byte kf = inrange(ps, .1, .9)
jvar keep_logit kl
jvar keep_probit kp
jvar keep_fixed kf

* ---- sensitivity of the ACME ------------------------------------------------
import delimited using "$SIDE_FIX/misc_sens_med.csv", clear asdouble
quietly medsens (regress m t x1 x2) (regress y t m x1 x2), eps(1e-20) mediate(m) treat(t) graph
jnum medsens_errcr r(errcr)
jnum medsens_r2s r(r2s_thresh)
jnum medsens_r2t r(r2t_thresh)
keep if !missing(_med_rho)
sort _med_rho
jvar medsens_rho _med_rho
jvar medsens_acme _med_delta0
jvar medsens_lo _med_lodelta0
jvar medsens_hi _med_updelta0

* ---- CBPS --------------------------------------------------------------------
import delimited using "$SIDE_FIX/matching_lalonde.csv", clear asdouble
local c age educ married nodegree re74 re75 black hispan
* The criterion does not depend on the units of the covariates, but the
* optimiser stops on a flat region with earnings in dollars: standardise.
local z
foreach v of local c {
    egen double z_`v' = std(`v')
    local z `z' z_`v'
}
foreach m in cbps cbpsoid {
    foreach s in ate atet {
        quietly psweight `m' treat `z', `s' tolerance(1e-13) ltolerance(1e-14)
        jvar psweight_`m'_`s'_ps _pscore
        quietly regress re78 treat [aw=_weight]
        jnum psweight_`m'_`s'_tau _b[treat]
    }
}

* ---- overlap weights ------------------------------------------------------------
import delimited using "$SIDE_FIX/overlap_weights_data.csv", clear asdouble
quietly logit d x1 x2, `tight'
predict double ps, pr
gen double ATO = cond(d, 1 - ps, ps)
gen double ATE = cond(d, 1/ps, 1/(1 - ps))
gen double ATT = cond(d, 1, ps/(1 - ps))
gen double ATC = cond(d, (1 - ps)/ps, 1)
gen double ATM = min(ps, 1 - ps)/cond(d, ps, 1 - ps)
gen double ATEN = -(ps*ln(ps) + (1 - ps)*ln(1 - ps))/cond(d, ps, 1 - ps)
foreach w in ATO ATE ATT ATC ATM ATEN {
    quietly regress y d [pw=`w']
    jnum ow_`w' _b[d]
}

* ---- Q-learning -----------------------------------------------------------------
import delimited using "$SIDE_FIX/dtr_backward.csv", clear asdouble
quietly regress y c.(b0 x1 a1 x2)##i.a2
jmat q2_b e(b)
gen double c2 = _b[1.a2] + _b[1.a2#c.b0]*b0 + _b[1.a2#c.x1]*x1 + _b[1.a2#c.a1]*a1 + _b[1.a2#c.x2]*x2
predict double f2
gen double v2 = f2 - a2*c2 + max(c2, 0)
quietly regress v2 c.(b0 x1)##i.a1
jmat q1_b e(b)
gen double c1 = _b[1.a1] + _b[1.a1#c.b0]*b0 + _b[1.a1#c.x1]*x1
predict double f1
gen double v1 = f1 - a1*c1 + max(c1, 0)
quietly summarize v1
jnum q_value r(mean)
gen byte o1 = c1 > 0
gen byte o2 = c2 > 0
jvar q_opt1 o1
jvar q_opt2 o2
foreach k in 1 2 {
    gen double s`k' = c`k'^2
    quietly summarize s`k'
    jnum q_advnorm`k' sqrt(r(sum))
}

* ---- stabilized weights -------------------------------------------------------
import delimited using "$SIDE_FIX/teffects_long.csv", clear asdouble
sort id t
by id: gen double alag = cond(_n == 1, 0, a[_n-1])
by id: gen double aclag = cond(_n == 1, 0, ac[_n-1])
quietly logit a alag v, `tight'
predict double pn, pr
quietly logit a alag v l, `tight'
predict double pd, pr
gen double sw = cond(a, pn/pd, (1 - pn)/(1 - pd))
by id: replace sw = sw*sw[_n-1] if _n > 1
jvar sw_binary sw
quietly regress ac aclag v
predict double mn
scalar sn = e(rmse)
quietly regress ac aclag v l
predict double md
gen double sc = normalden(ac, mn, scalar(sn))/normalden(ac, md, e(rmse))
by id: replace sc = sc*sc[_n-1] if _n > 1
jvar sw_gaussian sc
jclose
