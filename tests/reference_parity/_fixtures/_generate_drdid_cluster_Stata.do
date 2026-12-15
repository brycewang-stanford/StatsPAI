* Stata 18 reference for sp.drdid(cluster=): drdid (SSC), run from this folder.
set processors 2
set more off
tempname h
postfile `h' str4 design str8 estimator byte clustered double(att se) ///
    using drdid_cluster_tmp, replace
import delimited drdid_rc_cluster.csv, clear case(preserve)
foreach m in drimp dripw reg stdipw ipw {
    forvalues c = 0/1 {
        local o = cond(`c', "cluster(cl)", "")
        drdid y x1 x2, time(t) tr(d) `m' `o'
        matrix b = e(b)
        matrix V = e(V)
        post `h' ("rc") ("`m'") (`c') (b[1,1]) (sqrt(V[1,1]))
    }
}
import delimited drdid_panel_cluster.csv, clear case(preserve)
foreach m in drimp dripw reg stdipw ipw {
    forvalues c = 0/1 {
        local o = cond(`c', "cluster(cl)", "")
        drdid y x, ivar(id) time(post) tr(d) `m' `o'
        matrix b = e(b)
        matrix V = e(V)
        post `h' ("pa") ("`m'") (`c') (b[1,1]) (sqrt(V[1,1]))
    }
}
postclose `h'
use drdid_cluster_tmp, clear
format att se %20.16g
export delimited drdid_cluster_Stata.csv, replace datafmt
erase drdid_cluster_tmp.dta
which drdid
