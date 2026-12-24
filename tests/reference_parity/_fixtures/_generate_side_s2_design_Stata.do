* Stata numbers for weighting, balance, experiment, weak-IV and shift-share
* functions whose other reference is R. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_design_Stata.do
* Packages: pstest (psmatch2), psweight, ebalance, chitest (tab_chi), evalue,
* weakiv, ivreg2, reg_ss (SSC). Writes side_s2_design_Stata.csv.
version 18
set processors 1
set more off
set type double
global fx "tests/reference_parity/_fixtures"
run "$fx/_side_s2_put.do"
global S2H s2h
file open s2h using "$fx/side_s2_design_Stata.csv", write replace
file write s2h "key,value" _n
global T "tolerance(1e-10) nrtolerance(1e-13)"

* put every value of a variable
program define putv
    args key v
    forvalues i = 1/`=_N' {
        put `key'[`i'] `v'[`i']
    }
end

* ---- propensity_score, ps_weights, weightit -----------------------------
import delimited using "$fx/weightit_cobalt_data.csv", clear asdouble
quietly logit bin x1 x2 x3, $T
predict double e, pr
quietly probit bin x1 x2 x3, $T
predict double eprobit, pr
quietly summarize bin
scalar pt = r(mean)
gen double ate = bin / e + (1 - bin) / (1 - e)
gen double att = bin + (1 - bin) * e / (1 - e)
gen double atu = bin * (1 - e) / e + (1 - bin)
gen double atm = min(e, 1 - e) * ate
gen double ato = bin * (1 - e) + (1 - bin) * e
gen double sate = bin * pt / e + (1 - bin) * (1 - pt) / (1 - e)
foreach v in e eprobit ate att atu atm ato sate {
    putv ps.`v' `v'
}
* the potential-outcome means of teffects ipw are weighted means with ate
quietly teffects ipw (dose) (bin x1 x2 x3), pomeans
matrix _M = e(b)
putm te.pom _M
quietly tebalance summarize
matrix _M = r(table)
putm tebal.ate _M
quietly teffects ipw (dose) (bin x1 x2 x3), atet
quietly tebalance summarize
matrix _M = r(table)
putm tebal.att _M
foreach s in ate atet ateu {
    capture drop _pscore _treated _weight_mtch _weight
    if "`s'" != "ateu" {   // not available for the CBPS moments
        quietly psweight cbps bin x1 x2 x3, `s' tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-13)
        putv cbps.`s' _weight
    }
    capture drop _pscore _treated _weight_mtch _weight
    quietly psweight ipw bin x1 x2 x3, `s' tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-13)
    putv ipw.`s' _weight
}
quietly ebalance bin x1 x2 x3, gen(eb) tolerance(1e-12) maxiter(200)
putv ebal.att eb
* pstest: standardised differences and variance ratios, raw and weighted
foreach v in x1 x2 x3 {
    foreach w in raw att {
        if "`w'" == "raw" quietly pstest `v', raw treated(bin)
        else quietly pstest `v', treated(bin) mweight(att)
        put pstest.`w'.`v'.bias r(meanbias)
    }
    quietly ksmirnov `v', by(bin)
    put ks.`v' r(D)
    foreach g in 0 1 {
        quietly summarize `v' if bin == `g'
        put bal.`v'.`g'.m r(mean)
        put bal.`v'.`g'.v r(Var)
        quietly summarize `v' [aw=att] if bin == `g'
        put bal.`v'.`g'.wm r(mean)
        put bal.`v'.`g'.wv r(Var)
    }
}

* ---- overlap_weighted_did ------------------------------------------------
import delimited using "$fx/overlap_did_panel.csv", clear asdouble
reshape wide y, i(id) j(post)
gen double dy = y1 - y0
foreach m in x1_x2 x1 {
    local X = subinstr("`m'", "_", " ", 1)
    quietly logit treat `X', $T
    matrix b0 = e(b)
    matrix coleq b0 = p
    capture drop p w
    predict double p, pr
    gen double w = cond(treat, 1 - p, p)
    quietly regress dy treat [pw=w]
    put owdid.`m'.b _b[treat]
    * stacked logit score and weighted means: the sandwich that knows the
    * score is estimated
    matrix b1 = (_b[_cons] + _b[treat], _b[_cons])
    matrix colnames b1 = m1:_cons m0:_cons
    matrix b0 = b0, b1
    quietly gmm (s: treat - invlogit({p: `X' _cons})) ///
        (t: treat * (1 - invlogit({p:})) * (dy - {m1})) ///
        (c: (1 - treat) * invlogit({p:}) * (dy - {m0})), ///
        instruments(s: `X') instruments(t: ) instruments(c: ) ///
        onestep winitial(identity) vce(robust) conv_maxiter(200)
    quietly lincom _b[/m1] - _b[/m0]
    putr owdid.`m'.gmm estimate se p lb ub
}

* ---- srm_test ------------------------------------------------------------
program define srm
    args key obs share
    clear
    local k : word count `obs'
    quietly set obs `k'
    gen double o = .
    gen double s = .
    forvalues i = 1/`k' {
        quietly replace o = `: word `i' of `obs'' in `i'
        quietly replace s = `: word `i' of `share'' in `i'
    }
    quietly summarize o
    scalar n = r(sum)
    quietly summarize s
    gen double ex = n * s / r(sum)
    quietly chitest o ex
    putr srm.`key' chi2 p df
end
srm two_equal "5000 5300" "1 1"
srm two_unequal "8123 1877" "0.8 0.2"
srm three_ratio "5210 2480 2310" "2 1 1"
srm four_design "412 395 801 392" "1 1 2 1"

* ---- evalue_rr -----------------------------------------------------------
program define ev
    gettoken key rest : 0
    quietly evalue rr `rest'
    return list
    foreach s in eval_est eval_ci {
        put ev.`key'.`s' r(`s')
    }
end
ev a 2.5, lcl(1.8) ucl(3.2)
ev b 0.6, lcl(0.4) ucl(0.9)
ev c 1.5, lcl(0.8) ucl(2.4)
ev d 10.73, lcl(8.02) ucl(14.36)

* ---- conditional_lr_ci ---------------------------------------------------
import delimited using "$fx/weakiv_data.csv", clear asdouble
program define clrp
    args b out
    quietly weakiv ivreg2 y w (d = z1 z2), small null(`=`b'') noci
    scalar `out' = e(clr_p)
end
quietly ivregress 2sls y w (d = z1 z2)
scalar b0 = _b[d]
scalar s0 = _se[d]
clrp b0 pp
ereturn list
foreach side in -1 1 {
    * bisection of p(b) = 0.05 between the estimate and far outside
    scalar lo = b0
    scalar hi = b0 + `side' * 8 * s0
    forvalues k = 1/45 {
        scalar mid = (lo + hi) / 2
        clrp mid pp
        if pp > 0.05 scalar lo = mid
        else scalar hi = mid
    }
    put clr.end`side' (lo + hi) / 2
}

* ---- mad_sd, cate_summary, cluster_cate ----------------------------------
import delimited using "$fx/cate_tools_data.csv", clear asdouble
egen double md = mad(tau)
put mad.raw md[1]
quietly summarize tau, detail
putr cate mean sd min max p50 N
quietly count if tau > 0
put cate.pos r(N) / _N
preserve
sort tau
foreach q in 25 75 {   // type 7: linear between the two order statistics
    local h = 1 + (_N - 1) * `q' / 100
    put cate.q`q' tau[floor(`h')] + (`h' - floor(`h')) * (tau[floor(`h') + 1] - tau[floor(`h')])
}
restore
cluster kmeans c1 c2, k(3) start(krandom(7)) gen(cl)
forvalues g = 1/3 {
    quietly summarize c1 if cl == `g'
    put km.`g'.centre r(mean)
    quietly ttest yc if cl == `g', by(d) unequal
    put km.`g'.b r(mu_2) - r(mu_1)
    put km.`g'.se r(se)
    put km.`g'.n r(N_1) + r(N_2)
    put km.`g'.lo r(mu_2) - r(mu_1) - invttail(r(df_t), .025) * r(se)
    put km.`g'.hi r(mu_2) - r(mu_1) + invttail(r(df_t), .025) * r(se)
}

* ---- cuped ---------------------------------------------------------------
import delimited using "$fx/dec20_design1_cuped.csv", clear asdouble
program define cup
    args key y d X
    quietly regress `y' `X'
    capture drop adj
    quietly gen double adj = `y'
    foreach x of local X {
        put cup.`key'.theta.`x' _b[`x']
        quietly summarize `x'
        quietly replace adj = adj - (`x' - r(mean)) * _b[`x']
    }
    if "`key'" != "cluster" {
        quietly ttest adj, by(`d') unequal
        put cup.`key'.b r(mu_2) - r(mu_1)
        put cup.`key'.se r(se)
        put cup.`key'.df r(df_t)
        put cup.`key'.p r(p)
        put cup.`key'.lo r(mu_2) - r(mu_1) - invttail(r(df_t), .025) * r(se)
        put cup.`key'.hi r(mu_2) - r(mu_1) + invttail(r(df_t), .025) * r(se)
    }
    else {
        quietly regress adj `d', vce(hc2 cl, dfadjust)
        matrix _M = r(table)
        matrix _M = _M[1..6, 1]
        putm cup.`key'.t _M
    }
end
cup one y d "pre1"
cup two y d "pre1 pre2"
cup cluster yc dc "pre1 pre2"
foreach x in pre1 pre2 {
    quietly summarize `x'
    gen double c`x' = `x' - r(mean)
}
quietly regress y i.d##c.(cpre1 cpre2), vce(hc2)
matrix _M = r(table)
matrix _M = _M[1..6, "1.d"]
putm cup.lin _M

* ---- marginal_policy_effect ----------------------------------------------
import delimited using "$fx/dec20_graph2_mdp.csv", clear asdouble
capture gen t = _n
tsset t
gen double G = y + F1.y + F2.y + F3.y
drop if missing(G)
scalar L = 3 + floor(4 * (_N / 100)^(2 / 9))
quietly logit a x, $T
predict double el, pr
quietly regress G x if a == 0
predict double res, residuals
foreach m in known logit {
    local e = cond("`m'" == "known", "p", "el")
    capture drop psi
    gen double psi = a * res - (1 - a) * `e' / (1 - `e') * res
    quietly newey psi, lag(`=L')
    put mpe.`m'.b _b[_cons]
    * newey multiplies the long-run variance by n / (n - 1)
    put mpe.`m'.se _se[_cons]
    put mpe.`m'.n _N
    quietly summarize a
    put mpe.`m'.per _b[_cons] / r(mean)
}

* ---- pci_mtp -------------------------------------------------------------
import delimited using "$fx/dec20_graph2_pci.csv", clear asdouble
quietly ivregress 2sls yc dc x1 x2 (w1 w2 = z1 z2)
put pci.two.b _b[dc]
quietly ivregress 2sls yc dc x1 x2 (w1 = z1)
put pci.one.b _b[dc]
quietly ivregress 2sls yc dc x1 x2 (w1 = z1 z2)
put pci.over.b _b[dc]

* ---- distributional_te ---------------------------------------------------
import delimited using "$fx/dq_iv.csv", clear asdouble
quietly logit d x1 x2, $T
predict double e, pr
replace e = min(max(e, .01), .99)
gen double r = e / (1 - e)
quietly summarize y if d == 1
scalar ymin = r(min) - 0.01 * (r(max) - r(min))
scalar ymax = r(max) + 0.01 * (r(max) - r(min))
forvalues j = 1/100 {
    scalar g = ymin + (ymax - ymin) * (`j' - 1) / 99
    put dte.grid[`j'] g
    capture drop ind
    quietly gen byte ind = y <= g
    quietly summarize ind if d == 1
    put dte.f1[`j'] r(mean)
    quietly summarize ind if d == 0
    put dte.raw[`j'] r(mean)
    quietly summarize ind [aw=r] if d == 0
    put dte.ipw[`j'] r(mean)
}

* ---- shift_share_political, shift_share_political_panel ------------------
import delimited using "$fx/synth_rest_ss_shares.csv", clear asdouble
tempfile sh
save `sh'
import delimited using "$fx/synth_rest_ss_shocks.csv", clear asdouble
forvalues k = 1/6 {
    forvalues t = 1/`=_N' {
        scalar g`k'_`=time[`t']' = k`k'[`t']
    }
}
program define ssload   // the panel with its shares and predicted shock
    args f sh
    import delimited using "$fx/`f'.csv", clear asdouble
    merge m:1 unit using `sh', keep(match) nogenerate
    gen double z = 0
    quietly levelsof time, local(ts)
    foreach t of local ts {
        forvalues k = 1/6 {
            quietly replace z = z + k`k' * scalar(g`k'_`t') if time == `t'
        }
    }
    sort unit time
end
ssload synth_rest_ss_panel `sh'
keep if inlist(time, 1, 5)
foreach v in y x {
    by unit: gen double d`v' = `v'[2] - `v'[1]
}
keep if time == 5
gen double dz = 0
forvalues k = 1/6 {
    replace dz = dz + k`k' * (g`k'_5 - g`k'_1)
}
quietly ivregress 2sls dy (dx = dz), vce(robust) small
put ss.b _b[dx]
put ss.se _se[dx]
* AKM: reg_ss is the reduced form; the 2SLS standard error divides the
* reduced form of y - b x by the first stage
gen double u = dy - _b[dx] * dx
quietly reg_ss u, shiftshare_var(dz) share_varlist(k1-k6)
put ss.akm.rf e(se)
quietly regress dx dz
put ss.akm.fs _b[dz]
quietly regress c1 k1-k6
put ss.bal.F e(F)
put ss.bal.p Ftail(e(df_m), e(df_r), e(F))
put ss.bal.r2 e(r2)
foreach f in pan unb {
    ssload `=cond("`f'" == "pan", "synth_rest_ss_panel", "synth_rest_ss_panel_unbal")' `sh'
    foreach fe in tw unit time {
        local D = cond("`fe'" == "tw", "i.unit i.time", "i.`fe'")
        foreach c in unit time "unit time" {
            if "`fe'" == "tw" | "`c'" == "unit" {
                quietly ivreg2 y `D' (x = z), cluster(`c')
                local n = subinstr("`c'", " ", "_", .)
                put ssp.`f'.`fe'.`n'.b _b[x]
                put ssp.`f'.`fe'.`n'.se _se[x]
            }
        }
    }
}
file close s2h
