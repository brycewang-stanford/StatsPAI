* ---------------------------------------------------------------------------
* Stata side of discos, cgs_continuous_did, dyadic_regression, bunching and
* conformal_regression. From the repository root:
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_dayone_causal.do
*
* SSC: conformalpred. GitHub: disco (Davidvandijcke/DiSCos_stata), contdid,
* dyadclust (cfbalcazar/dyadclust), polbunch. DAYONE_PLUS: a PLUS folder with
* the SSC packages; DAYONE_GH: the folder that holds the clones (both unset if
* everything is installed).
* ---------------------------------------------------------------------------
clear all
local plus : env DAYONE_PLUS
if "`plus'" != "" sysdir set PLUS "`plus'"
local gh : env DAYONE_GH
if "`gh'" != "" {
    adopath ++ "`gh'/disco/src"
    adopath ++ "`gh'/dyadclust/dyadclust"
    adopath ++ "`gh'/contdid"
    adopath ++ "`gh'/polbunch"
}
mata: mata mlib index
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
set linesize 250
putopen dayone_causal_Stata.csv

* ---- dyadclust
foreach s in und dir {
    import delimited using "$SIDE_FIX/dayone_dyad_`s'.csv", clear asdouble
    dyadclust: reg y x1 x2, ego(i) alter(j)
    putbse dyad_`s'
}

* ---- contdid
import delimited using "$SIDE_FIX/dayone_cont.csv", clear asdouble
contdid y, unit(id) time(t) dose(d) degree(3) nknots(0) npoints(5) reps(50)
matrix A = r(attd)
matrix C = r(acrt)
putmat attd A
putmat acrt C

* ---- conformalpred: the bounds and the split it drew
import delimited using "$SIDE_FIX/dayone_conf.csv", clear asdouble
conformalpred, command(regress y x1 x2) alpha(0.1) seed(11) split(0.5)
put conf.Q r(Q)
put conf.ntrain r(n_train)
generate byte tr = e(sample)
putvar conf.train tr
putvar conf.lower cp_lower
putvar conf.upper cp_upper

* ---- polbunch, one polynomial for both sides
import delimited using "$SIDE_FIX/dayone_bunch.csv", clear asdouble
generate double bin = floor((z - 50) / 0.5) * 0.5 + 50.25
contract bin, freq(n)
generate double nn = n
quietly count
forvalues i = 1/`r(N)' {
    put bunch.n.`i' nn[`i']
}
polbunch nn bin, cutoff(50) polynomial(5) window(3 3) estimator(1) nodrop nozero test(none)
matrix B = e(b)
put bunch.h0 _b[h0:_cons]
put bunch.B _b[bunching:number_bunchers]
put bunch.b _b[bunching:excess_mass]
put bunch.xscale e(xscale)
polbunch nn bin, cutoff(50) polynomial(5) window(3 3) estimator(1) notransform nodrop nozero test(none)
matrix B = e(b)
putmat bunch.poly B

* ---- disco. Its library is compiled by Stata 19; Stata 18 runs the source
if "`gh'" != "" {
    do "`gh'/disco/src/disco_utils.mata"
    capture do "`gh'/disco/src/quadprog.mata"
}
import delimited using "$SIDE_FIX/dayone_disco.csv", clear asdouble
foreach s in "" "nosimplex" {
    local k = cond("`s'" == "", "s", "n")
    disco y id time, idtarget(1) t0(5) m(200) g(50) `s' permutation
    ereturn list
    matrix W = e(weights)
    matrix D = e(quantile_diff)
    putmat disco_`k'.w W
    putmat disco_`k'.qd D
    put disco_`k'.p e(pval)
}
ereturn list
file close fh
