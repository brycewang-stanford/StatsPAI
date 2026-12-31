* ---------------------------------------------------------------------------
* Stata side of the network functions that the ledger called "no reference":
* pagerank, hits, network_components, network_modularity, reciprocity,
* assortativity, community_detection. nwcommands 3.66.0 (Grund) has all of
* them. From the repository root:
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_dayone_net.do
*
* SIDE_NW: folder that holds github.com/thomas-u-grund/nwcommands, with the
* files of its lib folder copied to the top (unset if it is installed).
* ---------------------------------------------------------------------------
clear all
local src : env SIDE_NW
if "`src'" != "" {
    adopath ++ "`src'/nwcommands"
    mata: mata mlib index
}
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen dayone_net_Stata.csv

capture program drop loadnet
program define loadnet
    args name file dir hdr
    import delimited using "$SIDE_FIX/`file'.csv", clear asdouble varnames(`hdr')
    mata: A = st_data(., .)
    clear
    nwset, mat(A) name(`name') `dir'
end
capture program drop putnode
program define putnode
    args net key v
    quietly nwsummarize `net', silent
    forvalues i = 1/`r(nodes)' {
        put `net'.`key'.`i' `v'[`i']
    }
end

nwset, nwclear
loadnet karate network_karate_igraph undirected 1
loadnet direc network_directed directed nonames
loadnet disc network_disconnected undirected nonames
loadnet wdir dayone_net_wdir directed 1

foreach net in karate direc disc wdir {
    clear
    local dir = inlist("`net'", "direc", "wdir")
    nwpagerank `net', generate(pr) tol(1e-15) maxiter(5000) silent
    putnode `net' pr pr
    nwpagerank `net', generate(pr7) damping(0.7) tol(1e-15) maxiter(5000) silent
    putnode `net' pr7 pr7
    nwpagerank `net', generate(prb) binary tol(1e-15) maxiter(5000) silent
    putnode `net' prb prb
    nwhits `net', generate(h) silent
    putnode `net' hub h_hub
    putnode `net' aut h_aut
    nwhits `net', generate(hb) binary silent
    putnode `net' hubb hb_hub
    putnode `net' autb hb_aut
    nwcomponents `net', generate(cw) weak silent
    put `net'.ncomp_weak r(components)
    putnode `net' cweak cw
    nwcomponents `net', generate(cs) silent
    put `net'.ncomp_strong r(components)
    putnode `net' cstrong cs
    nwassortativity `net', binary silent
    return list
    put `net'.assort r(assortativity)
    nwdyads `net'
    return list
    put `net'.recip r(reciprocity)
}

* modularity of a given partition, two resolutions
clear
import delimited using "$SIDE_FIX/network_karate_attrs.csv", clear asdouble
nwmodularity karate, group(grp) silent
return list
put karate.modul r(modularity)
nwmodularity karate, group(grp) resolution(0.6) silent
put karate.modul6 r(modularity)

* communities: the best partition of each algorithm
foreach a in louvain leiden {
    nwcommunity karate, generate(c_`a') algorithm(`a') seed(1) silent
    return list
    put karate.`a'.Q r(modularity)
    putnode karate `a' c_`a'
}
nwcommunity karate, generate(c_lp) algorithm(labelprop) seed(1) silent
put karate.labelprop.Q r(modularity)
putnode karate labelprop c_lp
file close fh

* ---- the two example networks that nwcommands ships, as lists of ties
if "`src'" != "" local dir "`src'/nwcommands/data/"
foreach net in florentine zachary {
    if "`dir'" != "" nwuse "`dir'`net'.nwdta", nwclear
    else nwwebuse `net', nwclear
    local v = cond("`net'" == "florentine", "flomarriage", "zachary_bin")
    nwtoedge `v'
    keep if `v' > 0 & !missing(`v')
    generate str12 net = "`net'"
    rename (_ego _alter) (ego alter)
    keep net ego alter
    tempfile `net'
    save ``net''
}
append using `florentine'
sort net ego alter
export delimited using "$SIDE_FIX/dayone_net_ties_Stata.csv", replace
