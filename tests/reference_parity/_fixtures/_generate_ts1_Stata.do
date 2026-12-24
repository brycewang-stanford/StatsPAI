* Reference values from Stata 18 for tests/reference_parity/test_ts1_*_parity.py.
* Inputs ts1_fd.csv, ts1_states.csv and dynamic_modelling.csv, output ts1_Stata.csv
* (item, pos, value). Run in this folder after _generate_ts1_data.py:
*     stata-mp -b do _generate_ts1_Stata.do
* gphudak and ardl are SSC packages and bds is the Stata Journal package
* st0636 (Baum, Hurn and Lindsay); they are installed into a private ado
* directory outside the repository and run as black boxes.
version 18
clear all
set processors 2
set type double
set more off
capture mkdir "~/.statspai-ado-pc-ts1"
adopath ++ "~/.statspai-ado-pc-ts1"
net set ado "~/.statspai-ado-pc-ts1"
capture which gphudak
if _rc ssc install gphudak
capture which ardl
if _rc ssc install ardl
capture which bds
if _rc net install st0636, from(http://www.stata-journal.com/software/sj21-2)

tempname h
global H `h'
file open $H using ts1_Stata.csv, write replace text
file write $H "item,pos,value" _n
capture program drop put
program put
    args item M
    local n = colsof(`M')
    forvalues j = 1/`n' {
        file write $H "`item',`j'," %24.17g (el(`M',1,`j')) _n
    }
end
capture program drop keep_est
program keep_est
    args item
    tempname b V s L
    matrix `b' = e(b)
    matrix `V' = e(V)
    mata: st_matrix("`s'", sqrt(diagonal(st_matrix("`V'")))')
    put `item'_b `b'
    put `item'_se `s'
    if e(ll) < . {
        matrix `L' = e(ll)
        put `item'_ll `L'
    }
end
matrix v = c(stata_version)
put version v

* ---- ARFIMA by exact maximum likelihood ----------------------------------
import delimited ts1_fd.csv, clear asdouble
tsset t
* e(V) of arfima comes from differences of numerical scores: it moves in the
* sixth digit with the stopping rule. The _senum rows difference the log
* likelihood arfima itself returns instead.
run _numhess.do
capture program drop arfima_case
program arfima_case
    args item cmd step
    `cmd' tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-10)
    keep_est `item'
    numhess, cmd(`cmd') step(`step')
    tempname S
    matrix `S' = r(se)
    put `item'_senum `S'
end
arfima_case arfima_y_ar1 "arfima y, ar(1)" .02
* (a pure MA model is refused by from(): "the MA polynomial has a unit root")
arfima z, ma(1) tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-10)
keep_est arfima_z_ma1
arfima_case arfima_z_nocons "arfima z, noconstant" .02
arfima_case arfima_z "arfima z," .02
arfima_case arfima_y_t_ar1 "arfima y t, ar(1)" .02
arfima_case arfima_y_arma11 "arfima y, ar(1) ma(1)" .02

* ---- GPH log-periodogram regression (SSC gphudak) -------------------------
foreach v in y z {
    gphudak `v', powers(0.5)
    matrix G = (r(d), r(se), r(ase), r(t), r(p), r(nord))
    put gphudak_`v'_05 G
}
gphudak y, powers(0.8)
matrix G = (r(d), r(se), r(ase), r(t), r(p), r(nord))
put gphudak_y_08 G

* ---- AR / ADL regressions -------------------------------------------------
import delimited dynamic_modelling.csv, clear asdouble
tsset t
gen dg = D.gdp
rename ret r
regress dg L(1/3).dg
keep_est reg_ar3
regress dg L(1/3).dg, vce(robust)
keep_est reg_ar3_hc1
regress dg L(1/2).dg L(1/2).x L.r
keep_est reg_adl_212
regress dg L(1/2).dg L(1/2).x L.r, vce(robust)
keep_est reg_adl_212_hc1
newey dg L(1/2).dg L(1/2).x L.r, lag(4)
keep_est newey_adl_212
regress dg L(1/2).dg L(0/1).x L(0/2).r
keep_est reg_adl_contemp
matrix S = (e(rmse), e(r2), e(r2_a), e(rss), e(N))
put reg_adl_contemp_fit S
* SSC ardl: ARDL(2, 1, 2), levels form
ardl dg x r, lags(2 1 2)
keep_est ardl_212
* its error-correction form carries the long-run coefficients
ardl dg x r, lags(2 1 2) ec
keep_est ardl_212_ec

* ---- BDS test (st0636), default epsilons, dimensions 2..4 ------------------
import delimited dynamic_modelling.csv, clear asdouble
tsset t
bds ret, m(4)
matrix B = r(bds_stat)
foreach j of numlist 1/6 {
    matrix C = B[1..., `j']'
    local nm : word `j' of eps m stat stderr p count
    put bds_`nm' C
}
matrix C = r(N)
put bds_N C

* ---- multinomial logit: the ACM of order (0, 0) ---------------------------
import delimited ts1_states.csv, clear asdouble
mlogit s x, baseoutcome(0) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
keep_est mlogit

file close $H
