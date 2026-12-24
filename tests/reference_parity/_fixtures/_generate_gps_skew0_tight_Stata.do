* Stata 18: the two zero-skewness transforms of gpscore (Bia and Mattei,
* st0150_4) with lnskew0 / bcskew0 run to convergence. gpscore calls them at
* their default zero(0.001), which stops once |skewness| < 0.001. Here each is
* run twice, by default and with zero(1e-11); the transformed treatment is then
* passed to gpscore without t_transf(), so everything after the transform is
* the ado's own code.
*   stata-mp -b do _generate_gps_skew0_tight_Stata.do   (from this folder)
version 18
set more off
set processors 2
tempname fh
file open `fh' using gps_skew0_tight_Stata.json, write text replace
file write `fh' "{" _n
import delimited using gps_hirano_imbens_data.csv, clear asdouble case(preserve)
foreach z in 0.001 1e-11 {
 local tag = cond("`z'" == "1e-11", "tight", "default")
 lnskew0 double ln_`tag' = t, zero(`z')
 file write `fh' `"  "lnskew0_`tag'": "' %24.16e (r(gamma)) "," _n
 bcskew0 double bc_`tag' = t, zero(`z')
 file write `fh' `"  "bcskew0_`tag'": "' %24.16e (r(lambda)) "," _n
}
file write `fh' `"  "stata_version": "' %4.1f (c(stata_version)) _n "}" _n
file close `fh'
foreach v in ln_default ln_tight bc_default bc_tight {
 * cutpoints() are values of the treatment; they do not enter the scores
 capture drop cut
 quietly summarize `v', detail
 generate double cut = cond(`v' <= r(p25), r(p25), cond(`v' <= r(p50), r(p50), r(max)))
 quietly gpscore x1 x2 x3, t(`v') gpscore(r_`v') predict(h_`v') sigma(s_`v') cutpoints(cut) index(p50) nq_gps(4)
}
keep r_* s_*
recast double *
format * %21.16g
export delimited using gps_skew0_tight_scores.csv, replace datafmt
