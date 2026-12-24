* Stata 18 reference numbers for the two-sample Mendelian randomization
* functions (package mrrobust, T. Palmer, installed with
*   net install mrrobust, from("https://raw.githubusercontent.com/remlapmot/mrrobust/master/"))
* and for pooled estimates (official meta).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s4_evidence_Stata.do
version 18
set processors 1
clear all
set type double
local fx "tests/reference_parity/_fixtures"
do "`fx'/_side_s4_put.do"
global S4H s4h
file open $S4H using "`fx'/side_s4_evidence_Stata.csv", write replace text
file write $S4H "key,value" _n
import delimited "`fx'/mr_ldl.csv", clear asdouble
generate double w = 1/byse^2
which mregger
capture program drop putbv
program define putbv
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    putm `key'.b `b'
    forvalues i = 1/`=colsof(`b')' {
        put `key'.se[`i'] sqrt(`V'[`i', `i'])
    }
end
mregger by bx [aw=w], ivw fe
putbv ivw_fe
mregger by bx [aw=w], ivw heterogi
putbv ivw
foreach c in Q df pval I2 {
    put ivw.`c' e(`c')
}
put ivw.phi e(phi)
mregger by bx [aw=w], heterogi gxse(bxse)
putbv egger
put egger.phi e(phi)
foreach c in Q df pval I2 I2GX {
    put egger.`c' e(`c')
}
mregger by bx [aw=w], tdist
matrix T = r(table)
matrix T = T["pvalue".."ul", 1...]
putm egger_t.p_lo_hi T
mregger by bx [aw=w], ivw
matrix T = r(table)
matrix T = T["pvalue".."ul", 1...]
putm ivw.p_lo_hi T
foreach m in "" "weighted" "penweighted" {
    mrmedian by byse bx bxse, `m' seed(1)
    putbv median_`m'
    }
foreach m in "" "weighted" "nome" "weighted nome" {
    local k = subinstr("`m'", " ", "_", .)
    quietly mrmodal by byse bx bxse, `m' seed(1)
    putbv mode_`k'
}
mrmvivw by bx hdl tg [aw=w]
putbv mvivw
put mvivw.phi e(phi)
matrix T = r(table)
matrix T = T["pvalue".."ul", 1...]
putm mvivw.p_lo_hi T
quietly count
forvalues i = 1/`=r(N)' {
    quietly mregger by bx [aw=w] if _n != `i', ivw
    putbv loo`i'
}
* ------------------------------------------------------------- pooled effects
capture program drop pool
program define pool
    args key
    put `key'.theta r(theta)
    put `key'.se r(se)
    put `key'.lo r(ci_lb)
    put `key'.hi r(ci_ub)
    put `key'.z r(z)
    put `key'.p r(p)
    put `key'.Q r(Q)
    put `key'.pQ r(p_Q)
    capture put `key'.tau2 r(tau2)
    capture put `key'.I2 r(I2)
    capture put `key'.H2 r(H2)
end
import delimited "`fx'/gaps_meta.csv", clear asdouble
meta set yi sei
meta summarize, fixed
pool fixed
meta summarize, random(dlaird)
pool dl
meta summarize, random(dlaird) se(khartung)
pool dl_kh
meta summarize, random(reml) tolerance(1e-12) nrtolerance(1e-12)
pool reml
meta summarize, random(mle) tolerance(1e-12) nrtolerance(1e-12)
pool ml
foreach e in linear run quadratic {
    foreach m in fixed random(dlaird) {
        meta trimfill, estimator(`e') `m'
        local k = "`e'_" + substr("`m'", 1, 5)
        put tf.`k'.k0 r(K_imputed)
        matrix I = r(imputed)
        matrix T = r(table)
        put tf.`k'.theta T[2, 2]
        put tf.`k'.lo T[2, 3]
        put tf.`k'.hi T[2, 4]
        putm tf.`k'.imputed I
    }
}
* two studies: synthesise_evidence
clear
input double(b s)
0.35 0.12
0.22 0.05
end
meta set b s
meta summarize, fixed
pool two
file close $S4H
