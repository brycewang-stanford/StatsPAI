* Davidson-MacKinnon exogeneity tests after xtivreg, fe: SSC dmexogxt as a
* black box, on panel_ec_data.csv (all rows, and the unbalanced keep == 1).
* Run in this folder: stata -b do _generate_dmexogxt_stata.do
* Writes dmexogxt_stata.txt: sample, tested variables, statistic, df, df_r, p
version 18
set processors 2
import delimited using panel_ec_data.csv, clear asdouble
xtset id t
generate double lx3 = L.x3
capture file close out
file open out using dmexogxt_stata.txt, write replace
foreach s in all keep {
    if "`s'" == "keep" keep if keep == 1
    quietly xtivreg y1 x1 x2 (y2 y = x3 x4 w lx3), fe
    foreach v in "y2 y" "y2" "y" {
        quietly dmexogxt `v'
        local names = subinstr("`v'", " ", "+", .)
        local dfr = r(df_r)
        file write out "`s' `names' " %21.16e (r(dmexog)) " " (r(df)) " `dfr' " %21.16e (r(p)) _n
    }
}
file close out
