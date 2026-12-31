* Frozen reference: xtreg, fe with a Unix timestamp regressor (Stata 18).
* Run from the repository root. Clustered standard errors on the raw timestamp
* are off in Stata itself, hence the second fit on stamp - 1.7e9.
version 18
import delimited "tests/reference_parity/_fixtures/fixed_effects_far_regressor_data.csv", clear asdouble
xtset unit wave
file open f using "tests/reference_parity/_fixtures/fixed_effects_far_regressor_Stata.csv", write replace
file write f "case,term,coef,se" _n
foreach origin in raw centred {
    quietly generate double s_`origin' = stamp - cond("`origin'" == "raw", 0, 1.7e9)
    foreach v in conventional cluster {
        local opt = cond("`v'" == "cluster", "vce(cluster unit)", "")
        quietly xtreg y s_`origin' x, fe `opt'
        foreach t in s_`origin' x _cons {
            file write f "`origin' `v',`t'," %21.16g (_b[`t']) "," %21.16g (_se[`t']) _n
        }
    }
}
file close f
