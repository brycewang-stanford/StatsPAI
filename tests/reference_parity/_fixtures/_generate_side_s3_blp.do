* ---------------------------------------------------------------------------
* Stata side of sp.blp without random coefficients: the logit and one-level
* nested logit of Berry (1994) as ivregress on the inverted shares.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_blp.do
*
* from the repository root. The random-coefficient model has no Stata side: the
* blp command (SJ st0408) draws its own nodes and cannot be given ours.
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
import delimited "$SIDE_FIX/berry_logit_data.csv", clear asdouble
* instruments: count, sums of x1 and x2 over the firm's other products, rivals'
sort market_id firm product_id
foreach v in one x1 x2 {
    if "`v'" == "one" gen double one = 1
    bysort market_id firm: egen double f_`v' = total(`v')
    bysort market_id: egen double m_`v' = total(`v')
    gen double own_`v' = f_`v' - `v'
    gen double riv_`v' = m_`v' - f_`v'
}
bysort market_id: egen double inside = total(share)
bysort market_id nest: egen double group = total(share)
bysort market_id nest: gen double count = _N - 1
gen double y = ln(share) - ln(1 - inside)
gen double within = ln(share / group)
local z own_one own_x1 own_x2 riv_one riv_x1 riv_x2 w
putopen side_s3_blp_Stata.csv
ivregress 2sls y x1 x2 (price = `z'), vce(robust)
putbse logit1
ivregress gmm y x1 x2 (price = `z'), wmatrix(robust) vce(robust)
putbse logit2
estat overid
put logitJ r(HansenJ)
ivregress 2sls y x1 x2 (price within = `z' count), vce(robust)
putbse nested1
ivregress gmm y x1 x2 (price within = `z' count), wmatrix(robust) vce(robust)
putbse nested2
estat overid
put nestedJ r(HansenJ)
put nestedJp r(p_HansenJ)
file close fh
