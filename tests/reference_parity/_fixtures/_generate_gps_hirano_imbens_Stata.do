* Stata 18 with gpscore / doseresponse (Bia and Mattei, st0150_4), run as black
* boxes on gps_hirano_imbens_data.csv. gpscore returns no results for the
* balance tests, so they are cut out of the log by the shell command below:
*   stata-mp -b do _generate_gps_hirano_imbens_Stata.do
*   grep -E "^Q=|Interval No|^ +x[123] +-?\." \
*     _generate_gps_hirano_imbens_Stata.log > gps_hirano_imbens_balance.txt
version 18
set processors 2
set more off
import delimited using gps_hirano_imbens_data.csv, clear asdouble case(preserve)
generate cut = cond(t <= 1.5, 1, cond(t <= 3, 2, 3))
tempfile d
save `d'
forvalues q = 2/5 {
 di "Q=`q'"
 use `d', clear
 gpscore x1 x2 x3, t(t) gpscore(r) predict(h) sigma(s) cutpoints(cut) index(p50) nq_gps(`q') t_transf(ln) detail
}
di "Q=mean"
use `d', clear
gpscore x1 x2 x3, t(t) gpscore(r) predict(h) sigma(s) cutpoints(cut) index(mean) nq_gps(3) t_transf(ln) detail
use `d', clear
local j 0
foreach tr in ln lnskew0 bcskew0 boxcox {
 quietly gpscore x1 x2 x3, t(t) gpscore(r_`tr') predict(h_`tr') sigma(s_`tr') cutpoints(cut) index(p50) nq_gps(4) t_transf(`tr')
}
keep r_* s_*
format * %21.16g
export delimited using gps_hirano_imbens_scores.csv, replace datafmt
matrix tp = (.5 \ 1 \ 2 \ 3 \ 5 \ 8)
capture program drop go
program define go
 args tag y rest
 quietly doseresponse x1 x2 x3, outcome(`y') t(t) gpscore(r) predict(h) sigma(s) cutpoints(cut) index(p50) nq_gps(4) flag(0) dose_response(dr) tpoints(tp) delta(1) analysis(no) filename(gpsout_`tag') `rest'
 use gpsout_`tag', clear
 generate spec = "`tag'"
 save gpsout_`tag', replace
end
use `d', clear
go quad y "t_transf(ln) reg_type_t(quadratic) reg_type_gps(quadratic)"
use `d', clear
go linear y "reg_type_t(linear) reg_type_gps(linear)"
use `d', clear
go nointer y "t_transf(ln) reg_type_t(cubic) reg_type_gps(linear) interaction(0)"
use `d', clear
go logit yb "t_transf(ln) reg_type_t(quadratic) reg_type_gps(linear) cmd(logit)"
use gpsout_quad, clear
append using gpsout_linear gpsout_nointer gpsout_logit
format treatment* dr* diff* %21.16g
export delimited using gps_hirano_imbens_curves.csv, replace datafmt
foreach s in quad linear nointer logit {
 erase gpsout_`s'.dta
}
