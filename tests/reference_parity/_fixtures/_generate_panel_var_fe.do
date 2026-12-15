* Panel VAR by fixed-effects OLS: Stata 18 xtreg, fe equation by equation on
* panel_ec_data.csv (all rows, and holes == 1 with gaps inside units).
* Run in this folder: stata -b do _generate_panel_var_fe.do
* Writes panel_var_fe_stata.txt: sample lags vce equation name b se df_r N
version 18
set processors 2
import delimited using panel_ec_data.csv, clear asdouble
xtset id t
capture file close out
file open out using panel_var_fe_stata.txt, write replace
foreach s in all holes {
    if "`s'" == "holes" keep if holes == 1
    forvalues p = 1/2 {
        foreach v in conventional robust {
            foreach y in y1 y2 {
                quietly xtreg `y' L(1/`p').(y1 y2), fe vce(`v')
                forvalues j = 1/`p' {
                    foreach x in y1 y2 {
                        file write out "`s' `p' `v' `y' L`j'.`x' " ///
                            %21.16e (_b[L`j'.`x']) " " %21.16e (_se[L`j'.`x']) ///
                            " " (e(df_r)) " " (e(N)) _n
                    }
                }
            }
        }
    }
}
file close out
