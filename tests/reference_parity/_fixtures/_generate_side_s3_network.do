* ---------------------------------------------------------------------------
* Stata side of the network functions (first compared with R igraph / sna /
* ergm).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_network.do
*
* from the repository root. Needs nwcommands 3.62.0 and nwergm 1.22.3
* (Grund). They are not on SSC; the environment variable SIDE_NW names a
* folder that holds the two repositories github.com/thomas-u-grund/nwcommands
* and .../nwergm, unpacked side by side, each with the .mlib and .plugin files of
* its lib folder copied to the top (unset if both are installed). centpow is on SSC.
* Reads the committed network_*.csv.
* ---------------------------------------------------------------------------
local src : env SIDE_NW
if "`src'" != "" {
    adopath ++ "`src'/nwcommands"
    adopath ++ "`src'/nwergm"
    mata: mata mlib index
}
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_network_Stata.csv

capture program drop loadnet
program define loadnet
    args name file dir hdr
    import delimited using "$SIDE_FIX/`file'.csv", clear asdouble varnames(`hdr')
    mata: st_matrix("A", st_data(., .))
    mata: A = st_data(., .)
    clear
    nwset, mat(A) name(`name') `dir'
end

nwset, nwclear
loadnet karate network_karate_igraph undirected 1
loadnet direc network_directed directed nonames
loadnet disc network_disconnected undirected nonames

* ---- centrality
* the data keep one row per node of the largest network: write the first n
capture program drop putnode
program define putnode
    args net key v
    quietly nwsummarize `net', silent
    forvalues i = 1/`r(nodes)' {
        put `net'.`key'.`i' `v'[`i']
    }
end
capture program drop cent
program define cent
    args net dir
    clear
    if "`dir'" == "directed" {
        nwdegree `net', generate(outd ind) replace
        putnode `net' outdeg outd
        putnode `net' indeg ind
    }
    else {
        nwdegree `net', generate(deg) replace
        putnode `net' deg deg
        nwdegree `net', generate(degs) standardize replace
        putnode `net' degs degs
    }
    nwbetween `net', generate(bt) replace
    putnode `net' bt bt
    nwbetween `net', generate(bts) standardize replace
    putnode `net' bts bts
    nwcloseness `net', generate(cl fa ne) replace
    putnode `net' cl cl
    putnode `net' fa fa
    * a directed network is read as undirected, as igraph and sp.clustering do
    local sym = cond("`dir'" == "directed", "symmetrize", "")
    nwclustering `net', generate(cc) replace `sym'
    put `net'.cc_avg r(cluster_avg)
    put `net'.cc_global r(cluster_global)
    putnode `net' cc cc
end
cent karate undirected
cent direc directed
cent disc undirected
clear
nwevcent karate, generate(ev)
putnode karate ev ev
nwevcent direc, generate(ev1)
putnode direc evin ev1
nwkatz karate, generate(kz) walks alpha(0.1)
putnode karate katz kz
nwkatz karate, generate(bp) bonpow alpha(0.1)
putnode karate bonpow bp
nwkatz karate, generate(bn) bonpow alpha(-0.1)
putnode karate bonpow_neg bn

* ---- the network as a whole
nwsummarize karate, detail
put karate.density r(density)
put karate.transitivity r(transitivity)
nwgeodesic karate
put karate.diameter r(diameter)
put karate.avgpath r(avgpath)

* ---- regression on dyads
foreach m in Y X1 X2 Yb {
    loadnet q`m' network_qap_`m' directed nonames
}
clear
nwqap qY qX1 qX2, type(regress) permutations(2)
putbse qap.lm
nwqap qYb qX1 qX2, type(logit) permutations(2)
putbse qap.logit
* the same dyads with the official commands, for the t and z statistics
clear
foreach m in Y X1 X2 Yb {
    import delimited using "$SIDE_FIX/network_qap_`m'.csv", clear asdouble varnames(nonames)
    gen i = _n
    reshape long v, i(i) j(j)
    rename v `m'
    tempfile f`m'
    save `f`m''
}
foreach m in Y X1 X2 {
    merge 1:1 i j using `f`m'', nogen assert(match)
}
drop if i == j
regress Y X1 X2
putbse dyad.lm
logit Yb X1 X2, tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)
putbse dyad.logit

* ---- exponential random graph model by maximum pseudolikelihood
import delimited using "$SIDE_FIX/network_karate_attrs.csv", clear asdouble
nwergm karate, edges triangle nodematch(grp) nodecov(x) absdist(x) method(mple)
putbse ergm.und
nwergm direc, edges mutual method(mple)
putbse ergm.dir

* ---- centpow reads a matrix without names and writes its own data set
import delimited using "$SIDE_FIX/network_karate_igraph.csv", clear asdouble varnames(1)
tempfile m out
export delimited using "`m'", novarnames replace
centpow "`m'", beta(0.1) saveas("`out'")
use "`out'", clear
putvar centpow.degree degree
putvar centpow.betacent betacent
centpow "`m'", normalize beta(0.1) saveas("`out'")
use "`out'", clear
putvar centpow.betacent_n nbetacent
file close fh
