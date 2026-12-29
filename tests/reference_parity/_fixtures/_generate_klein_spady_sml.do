* Stata side of sp.single_index(method="kleinspady"): the command -sml- of
* De Luca (2008), Stata Journal package st0144 (net sj 8-2 st0144).
* The bandwidth is held at 0.5, so both programs maximise the same function.
*   stata-mp -b do _generate_klein_spady_sml.do        (in this folder)
version 18
import delimited using klein_spady_search.csv, clear asdouble case(preserve)
levelsof sample, local(S)
file open o using klein_spady_sml_Stata.csv, write replace
file write o "sample,b,c,ll,converged" _n
foreach s of local S {
    sml p b c if sample == `s', offset(a) bwidth(0.5) tolerance(1e-10) ///
        ltolerance(1e-14) nrtolerance(1e-10) iterate(200)
    file write o "`s'," (strtrim(string(_b[b],"%20.0g"))) "," ///
        (strtrim(string(_b[c],"%20.0g"))) "," ///
        (strtrim(string(e(ll),"%20.0g"))) "," (e(converged)) _n
}
file close o
