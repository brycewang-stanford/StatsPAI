* Limited-outcome, count, mixed and panel-binary commands in Stata 18, for
* their translations in sp.stata. Run from this directory:
*   stata -b do _generate_stata_more_commands.do
version 18
clear all
set maxiter 300
import delimited using noconst_data.csv, clear asdouble
gen tt = _n
gen tr = y + 0.8 * sin(tt) > 0.9
gen tr2 = x2 + 0.4 * y + 1.5 * cos(tt) > 0.5
gen cnt = floor(exp(0.3 * x1 + 0.6 * sin(3 * tt)) * 2 + 0.4 * abs(cos(7 * tt)))
replace cnt = 0 if mod(tt, 6) == 0
gen nb = floor(-ln(mod(tt * 0.618034, 1)) * exp(0.2 * x1 + 0.3 * x2 + 1))
replace nb = 0 if mod(tt * 0.414214, 1) < invlogit(0.8 * x2 - 1.5)
gen ord = 1 + (y > 0.6) + (y > 2)
gen frac = invlogit(0.4 * x1 - 0.3 * x2 + 0.5 * sin(5 * tt))
gen grp = ceil(tt / 12)
gen sup = ceil(grp / 4)
gen yy = y + 1.2 * cos(2 * sup) + 0.9 * sin(grp) + 1.1 * cos(5 * grp) * x1
gen bb = yy + 1.4 * sin(11 * tt) > 1
gen cc = floor(exp(0.3 * x1 + 0.6 * sin(grp) + 0.5 * cos(5 * tt)))
gen ng = floor(-ln(mod(tt * 0.618034, 1)) * exp(0.2 * x1 + 0.8 * sin(grp) + 1))
gen oo = 1 + (yy + sin(11 * tt) > 0.4) + (yy + sin(11 * tt) > 2)
gen sel = x1 + 1.5 * sin(tt) > -0.5
gen trs = tr if sel
export delimited using stata_more_commands_data.csv, replace datafmt
file open refs using stata_more_commands_Stata.csv, write replace text
file write refs "command;term;b;se;n" _n
program ref
    gettoken line tight : 0, parse("@")
    local line = trim("`line'")
    local tight = trim(subinstr("`tight'", "@", "", 1))
    capture noisily `line' `tight'
    if _rc {
        file write refs "`line';FAILED;;;" (_rc) _n
        exit
    }
    matrix B = e(b)
    matrix V = e(V)
    local terms : colfullnames B
    local j = 0
    foreach c of local terms {
        local ++j
        local b = trim(string(B[1, `j'], "%21.17g"))
        local s = trim(string(sqrt(V[`j', `j']), "%21.17g"))
        file write refs "`line';`c';`b';`s';" (e(N)) _n
    }
end
local t "nrtolerance(1e-12) tolerance(1e-10)"
ref intreg lo hi x1 x2 @ , `t'
ref intreg lo hi i.g c.x1##c.x2, vce(robust) @ `t'
ref intreg lo hi x1, het(x2) vce(cluster id) @ `t'
ref intreg lo hi i.g x1, noconstant @ `t'
ref rreg yy x1 i.g
ref rreg yy x1 x2 if g != 2
ref tpoisson cnt x1 i.g if cnt > 0 @ , `t'
ref tpoisson cnt x1 x2 if cnt > 0, ll(0) vce(robust) @ `t'
ref tpoisson cnt x1 if cnt > 1, ll(1) vce(cluster id) @ `t'
ref zip cnt x1 i.g, inflate(x2) @ `t'
ref zip cnt x1 x2, inflate(_cons) vce(robust) @ `t'
ref zip cnt x1, inflate(x1 x2) vce(cluster id) irr @ `t'
ref zinb nb x1 x2, inflate(x2) @ `t'
ref zinb nb x1 i.g, inflate(_cons) vce(robust) @ `t'
ref biprobit tr tr2 x1 x2 @ , `t'
ref biprobit (tr = x1 i.g) (tr2 = x2), vce(robust) @ `t'
ref clogit bb x1 x2, group(grp) @ `t'
ref clogit bb x1 i.g, group(grp) vce(robust) or @ `t'
ref hetprobit tr x1 x2, het(x2) @ `t'
ref hetprobit tr x1, het(i.g) vce(robust) @ `t'
ref fracreg logit frac x1 i.g @ , `t'
ref fracreg probit frac x1 x2, vce(cluster id) @ `t'
ref betareg frac x1 i.g @ , `t'
ref betareg frac x1, scale(x2) vce(robust) @ `t'
ref heckprobit trs x1 i.g, select(sel = x1 x2) @ `t'
ref heckprobit trs x1, select(sel = x1 x2) vce(robust) @ `t'
ref heckprob trs x1, select(sel = x1 x2) @ `t'
ref treatreg yy x1, treat(tr = x1 x2) @ `t'
ref treatreg yy x1, treat(tr = x1 x2) twostep
* the two-step estimate of rho is outside [-1, 1]
ref treatreg yy x1, treat(bb = x1 x2) twostep
ref treatreg y x1, treat(tr2 = x1 x2) twostep
ref treatreg yy, treat(tr2 = x1) twostep
ref mixed yy x1 i.g || grp: @ , `t'
ref mixed yy x1 x2 || grp:, reml @ `t'
ref mixed yy x1 || grp: x1 @ , `t'
ref mixed yy x1 || grp: x1, covariance(unstructured) reml @ `t'
ref mixed yy x1 || sup: || grp: @ , `t'
ref mixed yy x1 x2 || grp:, vce(robust) @ `t'
ref mixed yy x1 || grp: x1, noconstant @ `t'
ref melogit bb x1 i.g || grp: @ , `t'
ref melogit bb x1 || grp:, intpoints(12) or @ `t'
ref melogit bb x1 || grp:, intmethod(laplace)
ref melogit bb x1 || grp: x1, intmethod(laplace)
ref melogit bb x1 || grp:, intmethod(laplace) vce(robust)
ref meprobit bb x1 x2 || grp: @ , `t'
ref mepoisson cc x1 x2 || grp: @ , `t'
ref mepoisson cc x1 || grp:, intpoints(15) irr @ `t'
ref menbreg ng x1 || grp: @ , `t'
ref meologit oo x1 x2 || grp: @ , `t'
ref meoprobit oo x1 || grp: @ , `t'
xtset grp
ref xtlogit bb x1 x2, fe @ `t'
ref xtlogit bb x1 i.g, re @ `t'
ref xtlogit bb x1 @ , `t'
ref xtlogit bb x1, re intpoints(20) @ `t'
ref xtprobit bb x1 x2 @ , `t'
ref xtprobit bb x1, re intpoints(20) @ `t'
ref xtpoisson cc x1 x2, fe @ `t'
ref xtpoisson cc x1 x2, fe vce(robust) @ `t'
ref xtpoisson cc x1 x2, re @ `t'
ref xtpoisson cc x1 x2, re normal @ `t'
ref xttobit yc x1 x2, ll(0) @ `t'
file close refs
