* Stata numbers for five functions whose other reference is R: rmst,
* balke_pearl, dea, dea_boot, gformula_mc. Run from the repository root:
*   arch -x86_64 stata-mp -b do .../_generate_side_s2_misc_Stata.do
* (Rosetta: the teradial plugin ships for Intel Macs only.)
* Packages: strmst2 and gformula (SSC), bpbounds (st0232),
* teradial / teradialbc (st0444). Writes side_s2_misc_Stata.csv.
version 18
clear all
set processors 1
set linesize 255
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
file open s2h using "`fx'/side_s2_misc_Stata.csv", write replace text
file write s2h "key,value" _n

* ---- rmst ----------------------------------------------------------------
import delimited using "`fx'/survival_weighted_data.csv", clear asdouble
quietly stset time, failure(event)
foreach tau in 4 8 {
    quietly strmst2 a, tau(`tau')
    matrix A1 = r(rmstarm1)
    matrix A0 = r(rmstarm0)
    matrix C = r(unadjustedresult1)
    putm rmst.`tau'.arm1 A1
    putm rmst.`tau'.arm0 A0
    putm rmst.`tau'.contrast C
}

* ---- balke_pearl ---------------------------------------------------------
* The immediate form takes all eight counts. bpbounds with [fw=n] counts an
* empty cell as one observation (case vitamin_a: upper bound .00557, not
* .00539), so it is recorded separately.
import delimited using "`fx'/nonpar1_bp_cells.csv", clear
quietly levelsof case, local(cases)
foreach c of local cases {
    preserve
    quietly keep if case == "`c'"
    sort z d y
    local cells ""
    forvalues i = 1/8 {
        local cells "`cells' `=n[`i']'"
    }
    quietly bpboundsi `cells'
    local names : r(scalars)
    foreach s of local names {
        put bp.`c'.`s' r(`s')
    }
    quietly bpbounds y (d = z) [fw=n]
    put bp.`c'.fw_lower r(bplb)
    put bp.`c'.fw_upper r(bpub)
    restore
}

* ---- dea, dea_boot -------------------------------------------------------
import delimited using "`fx'/dea_units.csv", clear asdouble
foreach rts in crs nirs vrs {
    foreach base in input output {
        quietly teradial y1 y2 = x1 x2, rts(`rts') base(`base') noprint
        matrix T = e(te)
        putm dea.`rts'.`base' T
    }
}
* the smoothed bootstrap aborts Stata under rts(vrs) on these data
* (glpk "invalid scale factor"), so the comparison is under rts(crs)
foreach base in input output {
    set seed 20261224
    quietly teradialbc y1 y2 = x1 x2, rts(crs) base(`base') reps(3000) nodots
    foreach m in tebc biasboot varboot telow teupp realreps {
        matrix T = e(`m')
        putm deab.`base'.`m' T
    }
}

* ---- gformula_mc ---------------------------------------------------------
* controlled direct effect of A0 with A1 held at m, L1 affected by A0:
* E[Y(1,m)] - E[Y(0,m)], the contrast of two static regimes
import delimited using "`fx'/teffects_wide.csv", clear asdouble case(preserve)
rename (L0 A0 L1 A1 Y) (l0 x l1 m y)
quietly regress l1 l0 x
matrix B = e(b)
putm gf.cl B
quietly regress y l0 x l1 m
matrix B = e(b)
putm gf.cy B
* the two arms share their random numbers, so every seed gives the limit
forvalues k = 0/2 {
    foreach m in 0 1 {
        quietly gformula y l1 l0 x m, mediation outcome(y) ///
            commands(l1: regress, m: logit, y: regress) ///
            equations(l1: l0 x, m: l0 x l1, y: l0 x l1 m) ///
            exposure(x) mediator(m) control(`m') obe base_confs(l0) ///
            post_confs(l1) simulations(1000) samples(2) ///
            seed(`=1 + `k'') minsim
        put gf.cde`m'[`k'] r(cde)
    }
}
file close s2h
