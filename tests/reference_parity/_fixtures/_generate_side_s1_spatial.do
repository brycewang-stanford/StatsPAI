* Stata references for the spatial functions already compared with R
* (spdep / spatialreg / GWmodel). Data: the files those tests use.
*
* Stata 18: spregress, estat moran, estat impact, spmatrix, regress, reghdfe.
* sg162 (STB-60, Pisati): spatwmat, spatgsa, spatlsa, spatdiag, spatcorr.
* sg95 (STB-46, Pearce): gwr. SSC: spwmatrix (Jeanty), reghdfe.
do "tests/reference_parity/_fixtures/_side_s1_common.do"
capture which gwr
if _rc net install sg95, from("http://www.stata.com/stb/stb46")
capture which spwmatrix
if _rc ssc install spwmatrix
capture which spatwmat
if _rc net install sg162, from("http://www.stata.com/stb/stb60")
local tol "tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-10)"
tempfile A

jopen "$SIDE_FIX/side_s1_spatial_Stata.json"
jstr stata "`c(stata_version)'"

* ---- the 10 x 10 rook lattice --------------------------------------------
import delimited using "$SIDE_FIX/spdep_data.csv", clear asdouble
gen long id = _n
gen cx = grid_col
gen cy = grid_row
mata:
gr = st_data(., "grid_row"); gc = st_data(., "grid_col"); n = rows(gr)
A = J(n, n, 0)
for (i=1; i<=n; i++) for (j=1; j<=n; j++) A[i,j] = (abs(gr[i]-gr[j]) + abs(gc[i]-gc[j])) == 1
st_matrix("A", A)
v = st_data(., "id")
end
preserve
clear
svmat double A
save `A'
restore
spatwmat using `A', name(WB)
spatwmat using `A', name(WR) standardize
* spatwmat standardises in single precision; put the exact values in place
mata: st_replacematrix("WR", A :/ rowsum(A))
spatgsa y, weights(WR) moran geary twotail
jmat gsa_moran r(Moran)
jmat gsa_geary r(Geary)
spatgsa pos, weights(WB) go twotail
jmat gsa_go r(GetisOrd)
spatlsa y, weights(WR) moran twotail
jmat lsa_moran r(Moran)
spatlsa pos, weights(WB) go1 go2 twotail
tempname G2
matrix `G2' = r(GetisOrd2)
jmat lsa_g1 r(GetisOrd1)
jmat lsa_g2 `G2'
regress y x1 x2
spatdiag, weights(WR)
jmat spatdiag r(stats)
spatcorr y, bands(0 1 2) xcoord(cx) ycoord(cy) twotail
return list
jmat corr_lattice_I r(Moran)
spatcorr y, bands(0 1 2) xcoord(cx) ycoord(cy) twotail geary
jmat corr_lattice_C r(Geary)

spset id, coord(cx cy)
spmatrix spfrommata W = A v, normalize(row)
quietly regress y x1 x2
estat moran, errorlag(W)
jnum estat_moran_chi2 r(chi2)
jnum estat_moran_p r(p)
spregress y x1 x2, ml dvarlag(W) `tol'
jnum sar_conv e(converged)
jnum sar_ll e(ll)
jmat sar_b e(b)
estat impact
jmat impact_direct r(b_direct)
jmat impact_indirect r(b_indirect)
jmat impact_total r(b_total)
* Breusch-Pagan on the filtered residuals (I - rho W) y - X b
matrix b = e(b)
spgenerate double Wy = W*y
gen e2 = (y - b[1,4]*Wy - b[1,1]*x1 - b[1,2]*x2 - b[1,3])^2
regress e2 x1 x2
jnum bp_lag e(N)*e(r2)
jnum bp_lag_raw 0.5*e(mss)/(b[1,5]^2)
drop e2 Wy
spregress y x1 x2, ml errorlag(W) `tol'
jnum sem_conv e(converged)
jnum sem_ll e(ll)
jmat sem_b e(b)
jmat sem_V e(V)
matrix b = e(b)
gen u = y - b[1,1]*x1 - b[1,2]*x2 - b[1,3]
spgenerate double Wu = W*u
gen e2 = (u - b[1,4]*Wu)^2
regress e2 x1 x2
jnum bp_error e(N)*e(r2)
jnum bp_error_raw 0.5*e(mss)/(b[1,5]^2)
spgenerate double Wx1 = W*x1
spgenerate double Wx2 = W*x2
* and on the filtered regressors, spatialreg's default
gen fx1 = x1 - b[1,4]*Wx1
gen fx2 = x2 - b[1,4]*Wx2
regress e2 fx1 fx2
jnum bp_error_filtered e(N)*e(r2)
regress y x1 x2 Wx1 Wx2
jmat slx_b e(b)
jmat slx_V e(V)
jnum slx_df e(df_r)

* ---- a transect: distance bands (k-1, k] are the contiguity orders --------
import delimited using "$SIDE_FIX/spdep_data.csv", clear asdouble
keep in 1/40
gen cx = _n
gen cy = 0
spatcorr y, bands(0(1)5) xcoord(cx) ycoord(cy) twotail
jmat corr_line_I r(Moran)
spatcorr y, bands(0(1)5) xcoord(cx) ycoord(cy) twotail geary
jmat corr_line_C r(Geary)

* ---- points ----------------------------------------------------------------
import delimited using "$SIDE_FIX/spdep_points.csv", clear asdouble
spwmatrix gecon cy cx, wname(K4) knn(4) cart
jmat knn4 K4
spatwmat, name(DB) xcoord(cx) ycoord(cy) band(0 0.25) binary
jmat band_binary DB
gen long id = _n
spset id, coord(cx cy)
spmatrix create idistance ID, vtruncate(4) normalize(none)
spmatrix matafromsp ID v = ID
mata: st_matrix("ID", ID)
jmat band_inverse ID

* ---- GeoDa files -----------------------------------------------------------
clear
set obs 30
gen long id = _n
spwmatrix import using "$SIDE_FIX/dec20_spatial_lat.gal", wname(G)
jmat gal G
import delimited using "$SIDE_FIX/spdep_points.csv", clear asdouble
capture erase "$SIDE_FIX/side_s1_inverse.gwt"
spwmatrix gecon cy cx, wname(GW) wtype(inv) cart dband(0 0.2) xport("$SIDE_FIX/side_s1_inverse", gwt) replace
jmat gwt GW
* the command writes a blank before the extension
capture copy "$SIDE_FIX/side_s1_inverse .gwt" "$SIDE_FIX/side_s1_inverse.gwt", replace
capture erase "$SIDE_FIX/side_s1_inverse .gwt"

* ---- contiguity from polygons ----------------------------------------------
tempfile shp
import delimited using "$SIDE_FIX/side_s1_columbus_shp.csv", clear asdouble case(preserve)
save "side_s1_col_shp.dta", replace
import delimited using "$SIDE_FIX/spatial_survey_columbus.csv", clear asdouble case(preserve)
drop wkt
gen long _ID = POLYID
rename (X Y) (cx cy)
save "side_s1_col.dta", replace
spset _ID, coord(cx cy)
spset, modify shpfile(side_s1_col_shp)
spmatrix create contiguity Q, first normalize(none)
spmatrix matafromsp Q v = Q
mata: st_matrix("Q", Q)
jmat queen Q
spmatrix create contiguity RK, rook normalize(none)
spmatrix matafromsp RK v = RK
mata: st_matrix("RK", RK)
jmat rook RK
clear
capture erase side_s1_col.dta
capture erase side_s1_col_shp.dta

* ---- two-way fixed effects with the spatial lag of the treatment ------------
import delimited using "$SIDE_FIX/dec20_spatial_did_W.csv", clear
mkmat _all, matrix(Wd)
import delimited using "$SIDE_FIX/dec20_spatial_did.csv", clear asdouble
sort time unit
mata:
Wd = st_matrix("Wd"); Wd = Wd :/ rowsum(Wd)
d = st_data(., "d"); m = rows(Wd); wd = J(rows(d), 1, .)
for (t=0; t<rows(d)/m; t++) wd[|t*m+1 \ (t+1)*m|] = Wd * d[|t*m+1 \ (t+1)*m|]
idx = st_addvar("double", "wd"); st_store(., idx, wd)
end
foreach spec in cluster robust region {
    if "`spec'" == "cluster" reghdfe y d wd, absorb(unit time) vce(cluster unit) tolerance(1e-14)
    if "`spec'" == "robust"  reghdfe y d wd, absorb(unit time) vce(robust) tolerance(1e-14)
    if "`spec'" == "region"  reghdfe y d wd x, absorb(unit time) vce(cluster region) tolerance(1e-14)
    jmat did_`spec'_b e(b)
    jmat did_`spec'_V e(V)
    jnum did_`spec'_dfr e(df_r)
    jnum did_`spec'_dfa e(df_a)
    jnum did_`spec'_dfm e(df_m)
}

* ---- kernels: K(d / h) / h from kdensity at one point -----------------------
clear
set obs 2
gen d = .
gen at = 0
local i 0
foreach q in 0.1 0.45 0.8 0.95 {
    foreach k in gaussian biweight triangle {
        replace d = `q' * 2
        capture drop kx kf
        kdensity d, kernel(`k') bwidth(2) at(at) generate(kx kf) nograph
        jnum k_`k'_`i' 2 * kf[1]
    }
    local ++i
}

* ---- geographically weighted regression --------------------------------------
import delimited using "$SIDE_FIX/spatial_survey_georgia.csv", clear asdouble case(preserve)
replace X = X/1000
replace Y = Y/1000
tempfile g1 g2
* gwr weights with exp(-(d/bw)^2); reps() is its Monte Carlo test, not used
gwr PctBach PctRural PctPov, east(X) north(Y) bandwidth(100) saving(`g1') double replace reps(2)
preserve
use `g1', clear
foreach v in east north PctRural PctPov cons {
    jvar gwr100_`v' `v'
}
restore
* gwr's own search stops early: record where, then minimise the same
* leave-one-out score, built from -regress-, by golden section
gwr PctBach PctRural PctPov, east(X) north(Y) saving(`g2') double replace reps(2)
jnum gwr_search_bw $S_2
capture program drop loocv
program loocv, rclass
    args bw
    tempvar w
    tempname s
    scalar `s' = 0
    quietly gen double `w' = .
    forvalues i = 1/`=_N' {
        quietly replace `w' = exp(-((X - X[`i'])^2 + (Y - Y[`i'])^2) / (`bw')^2)
        quietly regress PctBach PctRural PctPov [iw = `w'] if _n != `i'
        scalar `s' = `s' + (PctBach[`i'] - _b[_cons] - _b[PctRural]*PctRural[`i'] - _b[PctPov]*PctPov[`i'])^2
    }
    return scalar cv = `s'
end
loocv $S_2
jnum gwr_search_cv r(cv)
loocv 162.11681
di sqrt(r(cv)/_N)
jnum gwr_cv_162 r(cv)
tempname lo hi m1 m2 f1 f2 gr
scalar `gr' = (sqrt(5) - 1)/2
scalar `lo' = 90
scalar `hi' = 200
scalar `m1' = `hi' - `gr'*(`hi' - `lo')
scalar `m2' = `lo' + `gr'*(`hi' - `lo')
loocv `m1'
scalar `f1' = r(cv)
loocv `m2'
scalar `f2' = r(cv)
forvalues it = 1/36 {
    if `f1' < `f2' {
        scalar `hi' = `m2'
        scalar `m2' = `m1'
        scalar `f2' = `f1'
        scalar `m1' = `hi' - `gr'*(`hi' - `lo')
        loocv `m1'
        scalar `f1' = r(cv)
    }
    else {
        scalar `lo' = `m1'
        scalar `m1' = `m2'
        scalar `f1' = `f2'
        scalar `m2' = `lo' + `gr'*(`hi' - `lo')
        loocv `m2'
        scalar `f2' = r(cv)
    }
}
jnum gwr_opt_bw (`lo' + `hi')/2
jnum gwr_opt_cv min(`f1', `f2')
jclose
