* Stata 18 MP, did_multiplegt_stat from SSC (version 1, 2024-01-29), run as a
* black box: stata-mp -b do _generate_dcdh_stat_dr_Stata.do
set processors 2
set type double
import delimited using dcdh_stat_dr.csv, clear asdouble
tempname fh
file open `fh' using dcdh_stat_dr_Stata.csv, write replace text
file write `fh' "spec,stat,row,estimate,se,switchers,stayers" _n
foreach s in base order2 order1234 up down noextra {
    local o ""
    if "`s'" == "order2" local o "order(2)"
    if "`s'" == "order1234" local o "order(1 2 3 2)"
    if "`s'" == "up" local o "switchers(up)"
    if "`s'" == "down" local o "switchers(down)"
    if "`s'" == "noextra" local o "noextrapolation"
    quietly did_multiplegt_stat y g t d, estimator(as was) placebo(1) ///
        disaggregate graph_off `o'
    foreach m in AS WAS Placebo_1_AS Placebo_1_WAS {
        matrix M = e(`m')
        forvalues i = 1/`=rowsof(M)' {
            file write `fh' "`s',`m',`i'," %21.15g (M[`i',1]) "," ///
                %21.15g (M[`i',2]) "," (M[`i',5]) "," (M[`i',6]) _n
        }
    }
}
file close `fh'
