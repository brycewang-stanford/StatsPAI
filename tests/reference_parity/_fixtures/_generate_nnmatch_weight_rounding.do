* SSC nnmatch 1.3.1 on weights that reach the number of matches exactly in
* decimals but not in binary. Stata 18 MP; run in this directory.
set processors 2
import delimited using nnmatch_weight_rounding_data.csv, clear asdouble
file open out using nnmatch_weight_rounding_Stata.csv, write replace
file write out "m,robust,estimate,se" _n
foreach spec in "1 0" "2 0" "1 2" "2 1" {
    tokenize `spec'
    nnmatch y d x1 x2 [pw=w], tc(att) m(`1') robust(`2')
    file write out "`1',`2'," %21.15g (_b[SATT]) "," %21.15g (_se[SATT]) _n
}
file close out
