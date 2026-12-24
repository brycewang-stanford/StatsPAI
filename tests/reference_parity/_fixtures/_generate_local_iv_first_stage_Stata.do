* The first stages mtefe runs on local_iv_mte.csv: probit / logit at Stata's
* default convergence tolerance, which stop about 1e-7 short in the propensity
* score, for tests/reference_parity/test_local_iv_parity.py.
* Run in this folder: stata-mp -b do _generate_local_iv_first_stage_Stata.do
version 18
set processors 2
import delimited using local_iv_mte.csv, clear asdouble
file open out using local_iv_first_stage_Stata.csv, write replace text
file write out "model,name,value" _n
foreach m in probit logit {
    quietly `m' d x w z
    foreach v in x w z _cons {
        file write out "`m',`v'," %24.17g (_b[`v']) _n
    }
}
file close out
