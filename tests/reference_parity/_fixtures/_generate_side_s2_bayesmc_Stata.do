* Second side (Stata) of Bayesian samplers whose other reference is R,
* 2026-12-24, line s2. Official bayesmh with the same likelihood and priors as
* the committed StatsPAI runs, twenty seeds 1000 + 100000 k. One case and a
* range of k per job (a range that starts at 1 opens the file anew):
*   stata-mp -b do .../_generate_side_s2_bayesmc_Stata.do iv 1 20
* Writes side_s2_bayesmc_<case>_Stata.csv: seed, name, posterior mean, sd.
*
* Half-normal(s) on a standard deviation is gamma(1/2, 2 s^2) on the
* variance; two correlated errors are the regression of one on the other, or
* mvnormal() with an inverse Wishart prior, as the model is documented.
args case from to
clear all
set processors 1
set type double
set varabbrev off
version 18
global FX tests/reference_parity/_fixtures
local how = cond(`from' == 1, "replace", "append")
file open s2h using $FX/side_s2_bayesmc_`case'_Stata.csv, write `how'
if `from' == 1 file write s2h "seed,name,mean,sd" _n
* keep_ seed "names": the rows of bayesstats summary of $ASK
capture program drop keep_
program define keep_
    args seed names
    quietly bayesstats summary $ASK
    matrix M = r(summary)
    local i = 0
    foreach nm of local names {
        local ++i
        file write s2h "`seed',`nm'," %21.17g (M[`i',1]) "," %21.17g (M[`i',2]) _n
    }
end
local opt mcmcsize(10000) burnin(2500)

* ---- linear IV, control-function form: iv, hte ---------------------------
if inlist("`case'", "iv", "hte") {
    import delimited using $FX/bayescomp_endogenous.csv, clear asdouble
    local v (d - {pi0} - {piz1}*z1 - {pix}*x - {piz2}*z2)
    local z2 {piz2}
    local h
    local lateb {late}
    local s_l = 10^2
    local m_l = 0
    local s_f = 1
    local s_c = 5^2
    local s_n = 2*5^2
    * order of the priors in the R generator: late0, s_late, s_hte, s_first, s_coef, s_noise
    if "`case'" == "iv" {
        local s_f = 5^2
        local s_c = 10^2
    }
    if "`case'" == "hte" {
        quietly summarize m
        gen double md = (m - r(mean))*d
        local h {hte}
        local hx + {hte}*md
        local hprior prior({hte}, normal(0, .01))
        local m_l = .5
        local s_l = .3^2
        local s_f = .8^2
        local s_c = .8^2
        local s_n = 2*.4^2
        replace y = yh
    }
    * Starting from zero coefficients, 3 of 20 chains of iv stayed for the whole
    * run at pi_z = 0 (sigma_v 1.44 against 1.00 on 160 rows, some 58 log units
    * below the mode), so every chain starts at the control-function fit. Ten
    * thousand consecutive draws left hte too noisy for the 5 percent margin
    * (upper bound 6.7 percent), so every fourth of 40,000 is kept.
    quietly regress d z1 z2 x
    local start {pi0} `=_b[_cons]' {piz1} `=_b[z1]' {piz2} `=_b[z2]' {pix} `=_b[x]'
    quietly predict double cf, residuals
    quietly regress y d x cf `=cond("`h'" != "", "md", "")'
    local start `start' {alpha} `=_b[_cons]' {late} `=_b[d]' {bx} `=_b[x]' {rho} `=_b[cf]'
    if "`h'" != "" local start `start' {hte} `=_b[md]'
    global ASK {pi0} {piz1} {pix} (sqrt({vv})) {alpha} {bx} {rho} (sqrt({ve})) {late} `z2' `h'
    local names pi_intercept pi_z1 pi_x sigma_v alpha beta_x rho sigma_eps late
    if "`z2'" != "" local names `names' pi_z2
    if "`h'" != "" local names `names' slope_m
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        local mean_d = subinstr(subinstr("`v'", "(d - ", "(", 1), " - ", " + ", .)
        quietly bayesmh (d = `mean_d', likelihood(normal({vv}))) ///
            (y = ({alpha} + {late}*d `hx' + {bx}*x + {rho}*`v'), likelihood(normal({ve}))), ///
            prior({pi0} {piz1} {pix} `z2', normal(0, `s_f')) ///
            prior({alpha} {bx} {rho}, normal(0, `s_c')) ///
            prior({late}, normal(`m_l', `s_l')) `hprior' ///
            prior({vv} {ve}, gamma(.5, `s_n')) ///
            block({pi0} {piz1} {pix} `z2') block({alpha} {late} {bx} {rho} `h') ///
            block({vv}) block({ve}) initial({vv} 1 {ve} 1 `start') `opt' thinning(4) rseed(`seed')
        keep_ `seed' "`names'"
    }
}
* ---- difference in differences without unit and time effects ---------------
if "`case'" == "did" {
    import delimited using $FX/bayescomp_panel.csv, clear asdouble
    gen double tp = treat*post
    global ASK {y:_cons} {y:treat} {y:post} {y:x} (sqrt({v})) {y:tp}
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh y treat post x tp, likelihood(normal({v})) ///
            prior({y:_cons} {y:treat} {y:post} {y:x}, normal(0, .64)) ///
            prior({y:tp}, normal(.2, .09)) prior({v}, gamma(.5, .5)) ///
            block({y:}) block({v}) `opt' thinning(3) rseed(`seed')
        keep_ `seed' "intercept treat post x sigma att"
    }
}
* ---- fuzzy RD, local linear, |x| <= 0.8 --------------------------------------
if "`case'" == "fuzzy" {
    import delimited using $FX/bayescomp_fuzzy.csv, clear asdouble
    keep if abs(x) <= .8
    gen double z = x >= 0
    gen double zx = z*x
    global ASK {ay} {iy} {ad} {lam} (sqrt({vy})) (sqrt({vd})) {y1} {d1} {y2} {d2} ({iy}/{id}) {id}
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh (d = ({ad} + {id}*z + {d1}*x + {d2}*zx), likelihood(normal({vd}))) ///
            (y = ({ay} + {iy}*z + {y1}*x + {y2}*zx + {lam}*(d - {ad} - {id}*z - {d1}*x - {d2}*zx)), likelihood(normal({vy}))), ///
            prior({ay} {iy} {ad} {id} {lam} {y1} {y2} {d1} {d2}, normal(0, 100)) ///
            prior({vy} {vd}, gamma(.5, 50)) ///
            block({ad} {id} {d1} {d2}) block({ay} {iy} {y1} {y2} {lam}) block({vy}) block({vd}) ///
            initial({vy} 1 {vd} 1) `opt' thinning(2) rseed(`seed')
        keep_ `seed' "a_Y itt_Y a_D lambda sigma_Y sigma_D poly_Y1 poly_D1 poly_Y2 poly_D2 late itt_D"
    }
}
* ---- marginal treatment effects: plug-in propensity, quadratic curve --------
if "`case'" == "mte" {
    import delimited using $FX/bayescomp_selection.csv, clear asdouble
    quietly logit d z x, tolerance(1e-12) nrtolerance(1e-14)
    quietly predict double p
    quietly summarize p
    local pb = r(mean)
    local grid .05 .1 .3 .5 .7 .9 .95
    local h .05 .2 .2 .2 .2 .05
    forvalues j = 0/2 {
        gen double w`j' = p^(`j' + 1)/(`j' + 1)
        quietly summarize w`j'
        local t`j' = r(mean)/`pb'
        local c`j' = (1/(`j' + 1) - r(mean))/(1 - `pb')
        local a`j' = 0
        forvalues i = 1/6 {
            local a`j' = `a`j'' + `: word `i' of `h''*((`: word `i' of `grid'')^`j' + (`: word `=`i' + 1' of `grid'')^`j')/2/.9
        }
    }
    local b0 {y:w0}
    local b1 {y:w1}
    local b2 {y:w2}
    global ASK {y:_cons} {y:x} (sqrt({v})) `b0' `b1' `b2' ///
        (`b0'*(`a0')+`b1'*(`a1')+`b2'*(`a2')) (`b0'*(`t0')+`b1'*(`t1')+`b2'*(`t2')) ///
        (`b0'*(`c0')+`b1'*(`c1')+`b2'*(`c2')) (`b0'+`b1'*.1+`b2'*.01) ///
        (`b0'+`b1'*.5+`b2'*.25) (`b0'+`b1'*.9+`b2'*.81)
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh y x w0 w1 w2, likelihood(normal({v})) ///
            prior({y:x} {y:_cons}, normal(0, 100)) prior({y:w0 w1 w2}, normal(0, 25)) ///
            prior({v}, gamma(.5, 50)) block({y:}) block({v}) `opt' thinning(3) rseed(`seed')
        keep_ `seed' "alpha beta_x sigma_eps b0 b1 b2 ate att atu mte(0.1) mte(0.5) mte(0.9)"
    }
}
* ---- SUR and linear IV with an inverse Wishart prior ------------------------
if inlist("`case'", "sur", "ivreg") {
    import delimited using $FX/bayes_choice_iv.csv, clear asdouble
    if "`case'" == "sur" {
        matrix R = 5*I(2)
        local eq (y = ({b0} + {bw}*w + {bz}*z1)) (d = ({g0} + {gw}*w + {gz}*z2))
        local df 5
        local by {b0} {bw} {bz}
        local bd {g0} {gw} {gz}
        global ASK {b0} {bw} {bz} {g0} {gw} {gz} {S_1_1} {S_2_2} {S_2_1} ({S_2_1}/sqrt({S_1_1}*{S_2_2}))
        local names y:Intercept y:w y:z1 d:Intercept d:w d:z2 var(y) var(d) cov(y;d) corr(y;d)
    }
    else {
        matrix R = I(2)
        local eq (y = ({b0} + {bw}*w + {bd}*d)) (d = ({g0} + {gw}*w + {gz1}*z1 + {gz2}*z2))
        local df 3
        local by {b0} {bw} {bd}
        local bd {g0} {gw} {gz1} {gz2}
        global ASK {b0} {bw} {bd} ({S_2_1}/sqrt({S_1_1}*{S_2_2})) {S_1_1} {S_2_2} {g0} {gw} {gz1} {gz2}
        local names Intercept w d rho sigma2_y sigma2_d fs:Intercept fs:w fs:z1 fs:z2
    }
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh `eq', likelihood(mvnormal({S, matrix})) ///
            prior(`by' `bd', normal(0, 100)) prior({S, matrix}, iwishart(2, `df', R)) ///
            block(`by') block(`bd') block({S, matrix}, gibbs) `opt' rseed(`seed')
        keep_ `seed' "`names'"
    }
}
* ---- multivariate probit with the unidentified scale and bayesm's prior -----
* beta ~ N(0, 100 I), Sigma ~ IW(5, 5 I), written for the logs of the variances
* and the inverse hyperbolic tangent of the correlation
if "`case'" == "mvp" {
    import delimited using $FX/bayes2_seedmc2_data.csv, clear asdouble
    gen byte q1 = 2*y1 - 1
    gen byte q2 = 2*y2 - 1
    global ASK ({a1}/exp({l1}/2)) ({b1}/exp({l1}/2)) ({a2}/exp({l2}/2)) ({b2}/exp({l2}/2)) (tanh({t}))
    * -4 ln|S| - 2.5 tr(S^-1), |S| = exp(l1 + l2)(1 - r^2), and the Jacobian
    * exp(1.5 (l1 + l2)) (1 - r^2). bayesmh adds logdensity() once for every
    * parameter of the prior() (two standard normals written jointly come out
    * with sd .71), hence the division by three.
    local r2 (1 - tanh({t})^2)
    local iw -2.5*({l1} + {l2}) - 3*ln(`r2') - 2.5*(exp(-{l1}) + exp(-{l2}))/`r2'
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh y1, likelihood(llf(ln(binormal(q1*({a1}+{b1}*x)/exp({l1}/2), q2*({a2}+{b2}*x)/exp({l2}/2), q1*q2*tanh({t}))))) noconstant ///
            prior({a1} {b1} {a2} {b2}, normal(0, 100)) prior({l1} {l2} {t}, logdensity((`iw')/3)) ///
            initial({a1} 0 {b1} 0 {a2} 0 {b2} 0 {l1} 0 {l2} 0 {t} 0) ///
            block({a1} {b1} {l1}) block({a2} {b2} {l2}) block({t}) `opt' thinning(3) rseed(`seed')
        keep_ `seed' "y1:Intercept y1:x y2:Intercept y2:x corr(y1;y2)"
    }
}
* ---- two measurement methods, thirty subjects ------------------------------
if "`case'" == "methods" {
    import delimited using $FX/bayes3_methods.csv, clear asdouble
    matrix R = I(2)
    global ASK {a} {b} {mt} (sqrt({s2v})) (sqrt({s2w})) (sqrt({S_1_1})) (sqrt({S_2_2})) ({S_2_1}/sqrt({S_1_1}*{S_2_2}))
    forvalues k = `from'/`to' {
        local seed = 1000 + 100000*`k'
        quietly bayesmh (old = ({V[id]})) (new = ({a} + {b}*{V[id]} + {W[id]})), likelihood(mvnormal({S, matrix})) ///
            prior({V[id]}, normal({mt}, {s2v})) prior({W[id]}, normal(0, {s2w})) ///
            prior({a}, normal(0, 100)) prior({b}, normal(0, 4)) prior({mt}, normal(0, 100)) ///
            prior({s2v} {s2w}, igamma(2, 1)) prior({S, matrix}, iwishart(2, 4, R)) ///
            block({a} {b}) block({mt}) block({s2v}) block({s2w}) block({S, matrix}, gibbs) ///
            initial({a} 0 {b} 1 {mt} 5 {s2v} 1 {s2w} 1) `opt' thinning(2) rseed(`seed')
        keep_ `seed' "intercept slope mean_true sd_true sd_subject sd_reference sd_method rho"
    }
}
file close s2h
