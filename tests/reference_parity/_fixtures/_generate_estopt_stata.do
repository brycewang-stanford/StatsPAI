* Reference values for options added to existing estimators:
*   spearman ... pvalue(), alpha (pairwise), mlexp vce(opg), oaxaca group
*   means (Jann's oaxaca, SSC), suest over different samples, predict after
*   tobit and intreg.
*   stata-mp -b do _generate_estopt_stata.do
* Reads estopt_*.csv (synthetic); writes estopt_stata.csv (case;term;b;se).
version 18
set processors 2
capture file close fh
file open fh using estopt_stata.csv, write replace
file write fh "case;term;b;se" _n
capture program drop put
program put
  args case term b se
  file write fh "`case';`term';" (string(`b',"%24.16g")) ";" (string(`se',"%24.16g")) _n
end

sysuse auto, clear
spearman price mpg
put "spearman auto" "rho" r(rho) r(p)
put "spearman auto" "tails" r(p_l) r(p_u)
import delimited using estopt_groups.csv, clear asdouble
spearman y x2
put "spearman groups" "rho" r(rho) r(p)
put "spearman groups" "tails" r(p_l) r(p_u)
spearman y x2 in 1/9
put "spearman nine" "rho" r(rho) r(p)

import delimited using estopt_alpha.csv, clear asdouble
alpha i1-i4, asis item
put "alpha" "alpha" r(alpha) r(cov)
alpha i1-i4, asis std item
put "alpha std" "alpha" r(alpha) r(rho)
alpha i1-i4, asis casewise item
put "alpha casewise" "alpha" r(alpha) r(cov)
alpha i1-i4, asis min(3) item
put "alpha min3" "alpha" r(alpha) r(cov)

import delimited using estopt_nls.csv, clear asdouble
mlexp (lnnormalden(y, {a=2}+{b=3}*x^{c=.5}, exp({ls=0}))), vce(opg) nrtolerance(1e-11)
foreach v in a b c {
  put "nls opg" "`v'" _b[/`v'] _se[/`v']
}

import delimited using estopt_groups.csv, clear asdouble
foreach f in "fixed" "" {
  oaxaca y x1 x2, by(g) vce(robust) `f'
  foreach v in group_1 group_2 difference {
    put "oaxaca `f'" "`v'" [overall]_b[`v'] [overall]_se[`v']
  }
}
foreach c in "robust" "cluster cl" {
  foreach s in "g==1" "h==1" {
    quietly regress y x1 x2 if g==0
    estimates store m
    quietly regress y x1 x2 if `s'
    estimates store w
    quietly suest m w, vce(`c')
    foreach e in m w {
      foreach v in x1 x2 _cons {
        put "suest `c' `s'" "`e':`v'" [`e'_mean]_b[`v'] [`e'_mean]_se[`v']
      }
    }
    quietly test [m_mean]x1=[w_mean]x1
    put "suest `c' `s'" "chi2" r(chi2) r(p)
  }
}

import delimited using estopt_censored.csv, clear asdouble
local N=_N
set obs `=`N'+3'
quietly {
  replace x1=0 in `=`N'+1'
  replace x2=1 in `=`N'+1'
  replace g=0 in `=`N'+1'
  replace x1=1.5 in `=`N'+2'
  replace x2=.2 in `=`N'+2'
  replace g=1 in `=`N'+2'
  replace x1=-2 in `=`N'+3'
  replace x2=1.9 in `=`N'+3'
  replace g=2 in `=`N'+3'
}
capture program drop predput
program predput
  args case what N
  capture drop p
  capture drop s
  predictnl double p=predict(`what'), se(s)
  forvalues i=1/3 {
    put "`case' `what'" "`i'" p[`N'+`i'] s[`N'+`i']
  }
end
tobit y x1 x2 i.g, ll(0) ul(2.5) nrtolerance(1e-12) tolerance(1e-12)
foreach w in "xb" "ystar(0,2.5)" "e(0,2.5)" "pr(0,2.5)" "e(1,.)" "pr(.,1)" {
  predput "tobit" "`w'" `N'
}
predict double sf, stdf
forvalues i=1/3 {
  put "tobit stdf" "`i'" sf[`N'+`i'] .
}
intreg lo hi x1 x2, het(x2) nrtolerance(1e-12) tolerance(1e-12)
foreach w in "xb" "ystar(0,2)" "e(0,1)" "pr(0,1)" {
  predput "intreg" "`w'" `N'
}
file close fh
