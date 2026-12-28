* Factor variables in Stata 18, for sp.stata: i.g omits its base without a
* constant too, ibn.g next to a constant loses its last level, a missing u
* leaves the sample of 1.u, and products in commands whose tool takes a list
* of columns. Run from this directory:
*   stata -b do _generate_stata_factor.do
version 18
clear all
set maxiter 500
import delimited using noconst_data.csv, clear asdouble
gen u = g if mod(_n, 9) != 0
gen z1 = x1^2 + yc / 3
gen tr = y > x2
gen tt = _n
gen sel = x1 + 1.5 * sin(tt) > -0.5
gen ys = y + sin(tt) if sel
file open refs using stata_factor_Stata.csv, write replace text
file write refs "command|term|b|se|n" _n
program ref
    gettoken line tight : 0, parse("@")
    local line = trim("`line'")
    local tight = trim(subinstr("`tight'", "@", "", 1))
    `line' `tight'
    matrix B = e(b)
    matrix V = e(V)
    local terms : colfullnames B
    local j = 0
    foreach c of local terms {
        local ++j
        local b = trim(string(B[1, `j'], "%21.17g"))
        local s = trim(string(sqrt(V[`j', `j']), "%21.17g"))
        file write refs "`line'|`c'|`b'|`s'|" (e(N)) _n
    }
end
ref regress y i.g x1, nocons
ref regress y ib2.g x1, nocons vce(robust)
ref regress y ibn.g x1, nocons
ref regress y i.g c.x1#i.g, nocons
ref regress y i.g ibn.g#c.x1, nocons
ref regress y i.g##c.x1, nocons
ref regress y i.u x1 [aw=t], nocons
ref regress y i.g x1 if x2 > 0 & g != 1, nocons
ref regress y ibn.g x1
ref regress y ibn.g#c.x1 i.g
ref regress y 1.u x1
ref regress y 2.u#c.x1 x2, vce(robust)
ref logit event ibn.g x1 @ , nrtolerance(1e-12)
ref logit event i.g x1, nocons @ nrtolerance(1e-12)
ref logit event 1.u x1 @ , nrtolerance(1e-12)
ref probit event i.g x1, nocons @ nrtolerance(1e-12)
ref cloglog event i.g x1, nocons @ nrtolerance(1e-12)
ref poisson event i.g x1, nocons vce(robust) @ nrtolerance(1e-12)
ref nbreg id i.g x1, nocons @ nrtolerance(1e-12)
ref glm event i.g x1, family(binomial) nocons @ nrtolerance(1e-12)
ref ivregress 2sls y i.g (x1 = z1 x2), nocons
ref ivregress liml y i.g (x1 = z1 x2), nocons vce(robust)
tsset tt
ref newey y i.g x1, lag(1) nocons
xtset id
ref xtreg y i.g x1, pa nocons @ tolerance(1e-12)
ref tobit yc i.g x1, ll(0) nocons @ nrtolerance(1e-14)
ref tobit yc c.x1##c.x2 i.g, ll(0) @ nrtolerance(1e-14)
ref truncreg y c.x1##c.x2 i.g, ll(0) @ nrtolerance(1e-14)
ref heckman ys c.x1##c.x2 i.g, select(sel = x1 z1) @ nrtolerance(1e-14)
ref heckman ys x1, select(sel = c.x1##c.x2 i.g z1) @ nrtolerance(1e-14)
ref teffects ipw (y) (tr c.x1##c.x2 i.g)
ref teffects aipw (y c.x1##c.x2 i.g) (tr c.x1##c.x2 i.g)
stset t, failure(event)
ref streg i.g x1, distribution(weibull) nocons nohr @ nrtolerance(1e-14)
ref streg c.x1##c.x2 i.g, distribution(weibull) nohr @ nrtolerance(1e-14)
file close refs
