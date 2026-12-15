* Keane-Runkle estimates from SSC xtkr (Stata 18), used as a black box, on
* panel_ec_data.csv. Run in this folder: stata -b do _generate_xtkr_stata.do
* Writes xtkr_stata.txt: one line per coefficient (spec, name, b, se).
version 18
set processors 2
* xtkr makes its working variables with generate, float by default: 1e-8 of
* the coefficients
set type double
import delimited using panel_ec_data.csv, clear asdouble
xtset id t
capture file close out
file open out using xtkr_stata.txt, write replace
program define show
    args spec
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local i = 0
    foreach nm of local names {
        local ++i
        file write out "`spec' `nm' " %21.16e (`b'[1,`i']) " " %21.16e (sqrt(`V'[`i',`i'])) _n
    }
end
quietly {
xtkr y1 x1 x2 (y2 = x3 x4 w)
show static
xtkr y1 x1 x2 (y2 = x3 x4 w), nocons
show nocons
xtkr y1 x1 x2 (y2 = x3 x4 w), tdum
show tdum
xtkr y x1 x2 (l.y = d.l.y d.l(0/1).x1)
show levels
xtkr d.y d.x1 (d.l.y = l2.y l(1/2).x1)
show differences
}
file close out
