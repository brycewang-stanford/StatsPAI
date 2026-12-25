* Stata 18 MP: estat ovtest, rhs when a regressor is the square of another one,
* the critical values of dfuller, and nl at a kink of the sum of squares. Run in
* this folder.
version 18
clear all
import delimited using convention_options_data.csv, asdouble clear
tempname out
file open `out' using convention_options_Stata.csv, write replace text
file write `out' "key,value" _n
program define put
	args h key value
	file write `h' "`key'," (string(`value', "%21.17g")) _n
end
foreach m in quad plain {
	local rhs = cond("`m'" == "quad", "x1 x1sq x2 d", "x1 x2 d")
	foreach wt in none aw pw {
		local weight = cond("`wt'" == "none", "", "[`wt'=w]")
		quietly regress y `rhs' `weight'
		quietly estat ovtest, rhs
		foreach s in F df df_r p {
			put `out' ovtest_`m'_`wt'_`s' r(`s')
		}
	}
}
* A change of slope at c. The least-squares c, .377639, is the lat of one row,
* where the sum of squares has a kink; nl starts there and stays.
scalar cs = .377639
generate double u1 = min(lat - cs, 0)
generate double u2 = max(lat - cs, 0)
quietly regress y u1 u2
matrix B = e(b)
foreach v in ols robust {
	local opt = cond("`v'" == "robust", "vce(robust)", "")
	quietly nl (y = {b1}*(lat - {c})*(lat < {c}) + {b2}*(lat - {c})*(lat > {c}) + {b0}), ///
		initial(b1 `=B[1,1]' b2 `=B[1,2]' b0 `=B[1,3]' c `=cs') `opt'
	put `out' nl_`v'_rss e(rss)
	foreach p in b1 b2 b0 c {
		put `out' nl_`v'_b_`p' _b[/`p']
		put `out' nl_`v'_se_`p' _se[/`p']
	}
}
expand 6
sort t
replace t = _n
set seed 20261225
replace walk = sum(rnormal())
tsset t
foreach n in 20 26 27 51 80 101 180 251 400 501 502 1440 {
	foreach o in n c ct {
		local opt = cond("`o'" == "n", "noconstant", cond("`o'" == "ct", "trend", ""))
		quietly dfuller walk if t <= `n', `opt'
		foreach s in 1 5 10 {
			put `out' dfuller_`o'_`r(N)'_`s' r(cv_`s')
		}
	}
}
file close `out'
