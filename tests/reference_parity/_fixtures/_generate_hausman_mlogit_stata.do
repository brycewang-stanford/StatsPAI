* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_hausman_mlogit_stata.py
*
* Requires: Stata 18 (official commands only).
* Run:      stata -b do _generate_hausman_mlogit_stata.do   (from this directory)
*
* What this fixture pins
* ----------------------
* The Hausman test of the independence of irrelevant alternatives after
* `mlogit` (Hardin & Hilbe 4e, section 15.1.6): the model refitted without
* alternative 2 against the full model, over all equations.
*   hausman partial full, alleqs constant   (constants included)
*   hausman partial full, alleqs            (slopes only)
* The constants of a multi-equation fit are `[1]_cons`, `[3]_cons`, ...;
* StatsPAI 1.48.0 looked for a term named exactly `_cons`, so
* `constant=True` refused and `constant=False` kept the constants.
*
* Data is generated and exported HERE so both sides read the same bytes.
* ---------------------------------------------------------------------------
version 18
clear all
set type double
set seed 2
set obs 800

gen double x1 = rnormal()
gen double x2 = rnormal()
* utilities of alternatives 1-3 relative to the base alternative 4
gen double v1 = 0.3 + 0.8*x1 - 0.4*x2
gen double v2 = -0.2 + 0.2*x1 + 0.6*x2
gen double v3 = 0.1 - 0.5*x1 + 0.3*x2
gen double den = 1 + exp(v1) + exp(v2) + exp(v3)
gen double u = runiform()
gen byte y = 4
replace y = 1 if u < exp(v1)/den
replace y = 2 if u >= exp(v1)/den & u < (exp(v1) + exp(v2))/den
replace y = 3 if u >= (exp(v1) + exp(v2))/den & u < (exp(v1) + exp(v2) + exp(v3))/den

format x1 x2 %21.16e
export delimited y x1 x2 using "hausman_mlogit_data.csv", replace

quietly mlogit y x1 x2, baseoutcome(4)
estimates store full
quietly mlogit y x1 x2 if y != 2, baseoutcome(4)
estimates store partial

quietly hausman partial full, alleqs constant
local chi2_c = r(chi2)
local df_c = r(df)
quietly hausman partial full, alleqs
local chi2 = r(chi2)
local df = r(df)

capture file close fh
file open fh using "hausman_mlogit_stata.json", write replace text
file write fh "{" _n
file write fh `"  "alleqs_constant": {"chi2": "' %21.16e (`chi2_c') `", "df": "' (`df_c') "}," _n
file write fh `"  "alleqs": {"chi2": "' %21.16e (`chi2') `", "df": "' (`df') "}" _n
file write fh "}" _n
file close fh
