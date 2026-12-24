* Second-side references in Stata for sp.mc_panel (fect, method(mc)),
* sp.forest_group_effects (did_imputation) and sp.dml_did (ddml, and the
* cross-fitted scores written out with regress and logit).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s1_did2.do
do tests/reference_parity/_fixtures/_side_s1_common.do
foreach c in fect did_imputation ddml {
    capture which `c'
    if _rc ssc install `c'
}
local fix "$SIDE_FIX"
jopen "`fix'/side_s1_did2_Stata.json"
jstr _stata "`c(stata_version)'"

* --- fect, method(mc) with the penalty on fect's scale: theta / (N T) ---------
foreach theta in 8 20 {
    import delimited using "`fix'/did_synth_mc_panel.csv", clear asdouble
    fect y, treat(d) unit(unit) time(time) method(mc) force(two-way) ///
        lambda(`=`theta' / (40 * 25)') tol(1e-12) maxiterations(100000)
    ereturn list
    matrix B = e(ATT)
    jmat mc_`theta'_att B
    matrix A = e(ATTs)
    jmat mc_`theta'_atts A
}

* --- did_imputation: group averages ------------------------------------------------
import delimited using "`fix'/fe_forest_ops.csv", clear asdouble
gen Ei = cohort if cohort > 0
gen double w_hi = d == 1 & grp == "hi"
gen double w_lo = d == 1 & grp == "lo"
gen double w_all = d == 1
foreach c in none z {
    local o = cond("`c'" == "z", "controls(z)", "")
    did_imputation y unit time Ei, wtr(w_hi w_lo w_all) `o' tol(1e-12) maxit(100000)
    matrix T = r(table)
    matrix b = e(b)
    matrix V = vecdiag(e(V))
    jmat group_`c'_b b
    jmat group_`c'_v V
}

* --- ddml, interactive model, ATT, on the first difference ------------------------------
import delimited using "`fix'/dml_did_doubleml.csv", clear asdouble
gen f = fold + 1
ddml init interactive, foldvar(f)
ddml E[Y|X,D]: regress dy x1 x2 x3 x4
ddml E[D|X]: logit d x1 x2 x3 x4, tolerance(1e-14) nrtolerance(1e-14)
ddml crossfit
ddml estimate, atet
matrix T = r(table)
jnum ddml_b _b[d]
jnum ddml_se _se[d]
jnum ddml_n e(N)

* --- the scores of sp.dml_did, cross-fitted with regress and logit ------------------------
quietly {
    gen double m = .
    foreach v in g0 g1 c11 c10 c01 c00 {
        gen double `v' = .
    }
    tempvar h
    forvalues k = 1/5 {
        logit d x1 x2 x3 x4 if f != `k', tolerance(1e-14) nrtolerance(1e-14)
        predict double `h', pr
        replace m = min(max(`h', 0.01), 0.99) if f == `k'
        drop `h'
        forvalues j = 0/1 {
            regress dy x1 x2 x3 x4 if d == `j' & f != `k'
            predict double `h'
            replace g`j' = `h' if f == `k'
            drop `h'
            forvalues s = 0/1 {
                regress y x1 x2 x3 x4 if d == `j' & t == `s' & f != `k'
                predict double `h'
                replace c`j'`s' = `h' if f == `k'
                drop `h'
            }
        }
    }
    gen double odds = m / (1 - m)
}
* otherwise the scalar p is read as the variable psi_a
set varabbrev off
program score
    * theta and the standard error from psi_a, psi_b
    args key
    quietly {
        summarize psi_a
        scalar J = r(mean)
        summarize psi_b
        scalar th = -r(mean) / J
        gen double psi2 = ((psi_a * th + psi_b) / J)^2
        summarize psi2
        scalar se = sqrt(r(mean) / r(N))
        drop psi_a psi_b psi2
    }
    jnum `key'_b th
    jnum `key'_se se
end
quietly summarize d
scalar p = r(mean)
quietly summarize t
scalar l = r(mean)
* two-period panel
gen double o = (1 - d) * odds
quietly summarize o
gen double psi_a = -d / p
gen double psi_b = (d / p - o / r(mean)) * (dy - g0)
score panel_observational_norm
gen double psi_a = -d / p
gen double psi_b = (d - m) / (p * (1 - m)) * (dy - g0)
score panel_observational_raw
gen double psi_a = -1
gen double psi_b = (d / p - 1) * g0 + (1 - d / p) * g1 + (d - p) / (p * (1 - p)) * (dy - g0)
score panel_experimental_norm
* repeated cross-sections
foreach s in observational experimental {
    foreach q in norm raw {
        local r = cond("`s'" == "observational", "odds", "1")
        gen double w11 = d * t
        gen double w10 = -d * (1 - t)
        gen double w01 = -(1 - d) * t * `r'
        gen double w00 = (1 - d) * (1 - t) * `r'
        if "`q'" == "norm" {
            foreach v in w11 w10 w01 w00 {
                quietly summarize `v'
                quietly replace `v' = `v' / abs(r(mean))
            }
        }
        else {
            local c = cond("`s'" == "observational", "p", "(1 - p)")
            quietly replace w11 = w11 / (p * l)
            quietly replace w10 = w10 / (p * (1 - l))
            quietly replace w01 = w01 / (`c' * l)
            quietly replace w00 = w00 / (`c' * (1 - l))
        }
        gen double a = cond("`s'" == "observational", d / p, 1)
        gen double psi_a = -a
        gen double psi_b = a * (c11 - c10 - c01 + c00) + w11 * (y - c11) ///
            + w10 * (y - c10) + w01 * (y - c01) + w00 * (y - c00)
        drop a w11 w10 w01 w00
        score rcs_`s'_`q'
    }
}
jclose
